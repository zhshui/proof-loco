"""Collect synchronized dual-expert labels from Isaac Lab rollouts."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from experts import BlindExpert, VisualExpert, term_major
from route_tracker import StraightRouteTracker
from scenes import DepthObservation, Scene


class ExpertPair:
    """Use each checkpoint's observations, then compare target angles by joint name."""

    def __init__(
        self, blind: BlindExpert | None, visual: list[VisualExpert], go2: dict, manifest: dict,
        num_robots: int | None = None,
    ):
        self.blind = blind
        self.visual = visual
        self.num_robots = len(visual) if num_robots is None else num_robots
        self.go2 = go2
        robot = manifest["robot"]
        joints = robot["actionJointNames"]
        self.blind_order = np.array([joints.index(name) for name in go2["policy_joint_names"]])
        self.visual_order = np.argsort(self.blind_order)
        self.visual_default = np.array(robot["defaultQpos"], dtype=np.float32)
        self.blind_default = np.array(go2["default_angles"], dtype=np.float32)
        self.visual_scale = np.array(robot["actionScale"], dtype=np.float32)
        self.blind_scale = go2["action_scale"]
        if manifest["policy"]["actionToJointIndices"] != list(range(12)):
            raise ValueError("Expected demo actions in their declared joint order")
        self.reset()

    def reset(self) -> None:
        self.visual_history = np.zeros((self.num_robots, 10, 45), dtype=np.float32)
        self.blind_history = np.zeros_like(self.visual_history)
        self.last_visual_action = np.zeros((self.num_robots, 12), dtype=np.float32)
        self.last_blind_action = np.zeros_like(self.last_visual_action)
        self.first = True
        for expert in self.visual:
            expert.reset()

    def observations(self, state: dict[str, np.ndarray], command: np.ndarray) -> np.ndarray:
        omega, gravity = state["omega"], state["gravity"]
        position, velocity = state["joints"], state["joint_velocity"]
        vis = np.concatenate(
            (omega, gravity, command, position - self.visual_default, velocity,
             np.clip(self.last_visual_action, -10, 10)), axis=-1
        )
        blind = np.concatenate(
            (omega * self.go2["ang_vel_scale"], gravity, command * self.go2["command_scale"],
             (position[:, self.blind_order] - self.blind_default) * self.go2["dof_pos_scale"],
             velocity[:, self.blind_order] * self.go2["dof_vel_scale"], self.last_blind_action), axis=-1
        )
        self.blind_history[:, :-1] = self.blind_history[:, 1:]
        self.blind_history[:, -1] = blind
        if self.first:
            self.visual_history[:] = vis[:, None]
            self.first = False
        else:
            self.visual_history[:, :-1] = self.visual_history[:, 1:]
            self.visual_history[:, -1] = vis
        return self.visual_history

    def blind_actions(self) -> np.ndarray:
        if self.blind is None:
            raise RuntimeError("Frozen experts were not loaded for this deployment replay")
        blind_history = np.stack([term_major(history) for history in self.blind_history])
        raw_blind = self.blind.action(
            torch.from_numpy(blind_history), torch.from_numpy(self.blind_history[:, -1])
        ).numpy()
        if not np.isfinite(raw_blind).all():
            raise RuntimeError("The blind expert produced a non-finite action")
        clip = self.go2["action_clip"]
        blind_goal = self.blind_default + np.clip(raw_blind, -clip, clip) * self.blind_scale
        return blind_goal[:, self.visual_order]

    def visual_actions(self, depth: np.ndarray) -> np.ndarray:
        raw_visual = np.stack([
            expert.action(image, history)
            for expert, image, history in zip(self.visual, depth, self.visual_history, strict=True)
        ])
        visual_goal = np.clip(self.visual_default + raw_visual * self.visual_scale, -10, 10)
        if not np.isfinite(raw_visual).all():
            raise RuntimeError("The visual expert produced a non-finite action")
        return visual_goal

    def record_execution(self, target: np.ndarray) -> None:
        self.last_visual_action[:] = (target - self.visual_default) / self.visual_scale
        self.last_blind_action[:] = (target[:, self.blind_order] - self.blind_default) / self.blind_scale


class RouteProgress:
    """Require both crests, four-foot clearance and an in-bounds finish."""

    def __init__(self, course):
        self.sections = course.segments
        self.crests = [max((b for b in section.boxes if b.collision), key=lambda b: b.size[2], default=None)
                       for section in self.sections]
        self.visited = [crest is None for crest in self.crests]
        self.cleared = [False] * len(self.sections)
        self.lateral_exit = False

    def observe(self, before_x, position, feet):
        x, y, z = position
        self.lateral_exit |= bool(abs(y) > 1.3)
        for i, section in enumerate(self.sections):
            if before_x < section.end:
                crest = self.crests[i]
                if crest:
                    cx, cy, cz = crest.center
                    length, width, height = crest.size
                    self.visited[i] |= bool(abs(x - cx) <= length / 2 and abs(y - cy) <= width / 2
                                            and z >= cz + height / 2 + .17)
                break
        last_foot = feet[:, 0].min()
        for i, section in enumerate(self.sections):
            if x < section.end:
                break
            self.cleared[i] |= bool(self.visited[i] and last_foot > section.end - .40)
        return not self.lateral_exit and all(self.cleared) and x >= self.sections[-1].end


def rollout(
    env, courses: list[Scene], camera_cfg: dict, pair: ExpertPair, *,
    mode: str, steps: int, speed: float, student: Callable | None = None, collect: bool = False,
):
    """Run one controller per route. Student collection records both experts on visited states."""
    env.reset()
    pair.reset()
    count = len(courses)
    cameras = [DepthObservation(course, camera_cfg) for course in courses]
    tracker = StraightRouteTracker(speed)
    progress = [RouteProgress(course) for course in courses]
    active = np.ones(count, dtype=bool)
    failed = np.zeros(count, dtype=bool)
    passed = np.zeros(count, dtype=bool)
    position = np.zeros((count, 3))
    tracking = np.zeros(count)
    lateral_sum = np.zeros(count)
    peak_lateral = np.zeros(count)
    ticks = np.zeros(count, dtype=int)
    previous_target = np.tile(pair.visual_default, (count, 1))
    samples = [[] for _ in courses]
    physical_steps = 0
    impacts = np.zeros(count, dtype=int)
    peaks = np.zeros(count)
    contact_last_seen = {}

    def capture(state):
        for camera, xyz, quat in zip(cameras, state["position"], state["quaternion"], strict=True):
            camera.capture(xyz, quat)

    def camera_substep():
        nonlocal physical_steps
        physical_steps += 1
        for i, _, link, force in env.stair_contacts.impacts():
            if not active[i]:
                continue
            peaks[i] = max(peaks[i], force)
            # Merge consecutive contacts on a link separated by less than 30 ms.
            key = (i, link)
            if physical_steps - contact_last_seen.get(key, -6) >= 6:
                impacts[i] += 1
            contact_last_seen[key] = physical_steps
        if physical_steps % 10 == 0:
            capture(env.state())

    capture(env.state())
    for step in range(steps):
        if not active.any():
            break
        state = env.state()
        depth = np.stack([camera.history() for camera in cameras])
        command = tracker.command(state["position"], state["quaternion"])
        proprio = pair.observations(state, command)
        if collect or mode == "visual":
            visual = pair.visual_actions(depth)
        if collect or mode == "blind":
            blind = pair.blind_actions()
        if mode == "student":
            target = student(depth, proprio)
        elif mode == "visual":
            target = visual
        elif mode == "blind":
            target = blind
        else:
            raise ValueError(f"Unknown controller {mode}")
        if not np.isfinite(target).all():
            raise RuntimeError(f"{mode} emitted a non-finite target at policy step {step}")
        target = np.where(active[:, None], target, previous_target)
        if collect:
            for i in np.flatnonzero(active):
                samples[i].append({"depth": depth[i], "proprio": proprio[i].copy(),
                                   "visual_action": visual[i], "blind_action": blind[i]})
        pair.record_execution(target)
        ticks[active] += 1
        env.step(target, camera_substep)
        result = env.state()
        tracking[active] += np.linalg.norm(result["velocity"][:, :2] - command[:, :2], axis=-1)[active]
        position[active] = result["position"][active]
        lateral = np.abs(position[:, 1])
        lateral_sum[active] += lateral[active]
        peak_lateral = np.maximum(peak_lateral, lateral)
        tilt = np.rad2deg(np.arccos(np.clip(-result["gravity"][:, 2], -1, 1)))
        failed |= active & ((position[:, 2] < 0.17) | (tilt > 65))
        for i in np.flatnonzero(active & ~failed):
            passed[i] = progress[i].observe(state["position"][i, 0], position[i], result["feet"][i])
        active &= ~(failed | passed)
        previous_target = target

    metrics = []
    for i, course in enumerate(courses):
        row = {
            "geometry_seed": course.geometry_seed, "command_speed_mps": speed,
            "course_length_m": course.course_end, "steps": int(ticks[i]),
            "segments": [dict(terrain=s.name, start_m=s.start, end_m=s.end) for s in course.segments],
            "final_xyz_m": position[i].tolist(), "success": bool(passed[i]), "fell": bool(failed[i]),
            "lateral_exit": progress[i].lateral_exit, "speed_mae_mps": float(tracking[i] / ticks[i]),
            "mean_abs_cross_track_m": float(lateral_sum[i] / ticks[i]),
            "max_abs_cross_track_m": float(peak_lateral[i]),
            "impact_events": int(impacts[i]), "max_impact_force_n": float(peaks[i]),
        }
        if env.spawn_perturbations is not None:
            offset, yaw = env.spawn_perturbations[i]
            row.update(initial_lateral_offset_m=float(offset), initial_yaw_offset_deg=float(np.rad2deg(yaw)))
        metrics.append(row)
    return metrics, samples
