"""Collect synchronized dual-expert labels from Isaac Lab rollouts."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from experts import BlindExpert, VisualExpert, term_major
from route_tracker import StraightRouteTracker
from scenes import DepthObservation, GRASS_STAIR_SCENES, Scene, VIRTUAL_STAIR_SCENES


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
        self.manifest = manifest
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

    def blind_actions(self) -> tuple[np.ndarray, np.ndarray]:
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
        return blind_goal[:, self.visual_order], raw_blind

    def visual_actions(self, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw_visual = np.stack([
            expert.action(image, history)
            for expert, image, history in zip(self.visual, depth, self.visual_history, strict=True)
        ])
        visual_goal = np.clip(self.visual_default + raw_visual * self.visual_scale, -10, 10)
        if not np.isfinite(raw_visual).all():
            raise RuntimeError("The visual expert produced a non-finite action")
        return visual_goal, raw_visual

    def actions(self, depth: np.ndarray) -> tuple[np.ndarray, ...]:
        blind_goal, raw_blind = self.blind_actions()
        visual_goal, raw_visual = self.visual_actions(depth)
        return visual_goal, blind_goal, raw_visual, raw_blind

    def record_execution(self, target: np.ndarray) -> None:
        self.last_visual_action[:] = (target - self.visual_default) / self.visual_scale
        self.last_blind_action[:] = (target[:, self.blind_order] - self.blind_default) / self.blind_scale


def route_expert(scene: Scene) -> tuple[int, str]:
    if scene.segments:
        return 0, "section_supervision"
    if not scene.degraded:
        return 0, "reliable_depth"
    if scene.physical_obstacle and not scene.blind_feasible:
        return -1, "obstacle_requires_reliable_depth"
    return 1, scene.corruption


class MixedProgress:
    """Score each obstacle independently and label steps for expert supervision."""

    def __init__(self, course):
        self.sections = course.segments
        self.crests = []
        for section in self.sections:
            solid = [box for box in section.boxes if box.collision]
            self.crests.append(max(solid, key=lambda box: box.size[2]) if solid else None)
        self.results = [dict(terrain=section.name, start_m=section.start, end_m=section.end,
                             entered=False, passed=False, reached_crest=False,
                             high_foot_events=0, max_foot_height_m=0., steps=0, lateral_exit=False)
                        for section in self.sections]

    def section_index(self, x):
        return next((i for i, section in enumerate(self.sections) if x < section.end), len(self.sections) - 1)

    def expert_id(self, x):
        return int(self.crests[self.section_index(x)] is None)

    def observe(self, before_x, state, feet, high, fell):
        index = self.section_index(before_x)
        section = self.sections[index]
        crest = self.crests[index]
        progress = self.results[index]
        x, y, z = state
        progress["entered"] = True
        progress["steps"] += 1
        progress["max_foot_height_m"] = max(progress["max_foot_height_m"], float(feet[:, 2].max()))
        progress["high_foot_events"] += int(high)
        progress["lateral_exit"] |= bool(abs(y) > 1.3)
        if fell:
            return
        if crest is not None:
            cx, cy, cz = crest.center
            length, width, height = crest.size
            progress["reached_crest"] |= bool(abs(x - cx) <= length / 2 and abs(y - cy) <= width / 2
                                              and z >= cz + height / 2 + .17)
        # Each section ends 40 cm beyond its last box. All feet must clear that box.
        last_foot = feet[:, 0].min()
        for previous, required_crest, record in zip(self.sections, self.crests, self.results, strict=True):
            if x < previous.end:
                break
            record["passed"] |= bool(last_foot > previous.end - .40
                                     and (required_crest is None or record["reached_crest"]))

    def passed(self):
        return all(section["passed"] and not section["lateral_exit"] for section in self.results)


def conflict(visual, blind, previous_visual, previous_blind, scale):
    difference = visual - blind
    norm = np.linalg.norm(difference, axis=-1)
    normalized = np.sqrt(np.mean(np.square(difference / scale), axis=-1))
    dv, db = visual - previous_visual, blind - previous_blind
    denom = np.linalg.norm(dv, axis=-1) * np.linalg.norm(db, axis=-1)
    cosine = np.divide(np.sum(dv * db, axis=-1), denom, out=np.zeros_like(denom), where=denom > 1e-8)
    direction = np.where(denom > 1e-8, 1 - np.clip(cosine, -1, 1), 0)
    return norm, normalized, direction


def rollout(
    env, courses: list[Scene], camera_cfg: dict, pair: ExpertPair, *,
    mode: str, steps: int, speed: float, seed: int, student: Callable | None = None,
    expert_probability: float = 0.0, collect: bool = False, visible_reliability: bool = False,
    collect_demonstrator: bool = False, route_velocity: bool = False,
):
    """Run synchronized experts on the states visited by the selected controller."""
    rng = np.random.default_rng(seed)
    env.reset()
    pair.reset()
    count = len(courses)
    cameras = [DepthObservation(course, camera_cfg, seed + i) for i, course in enumerate(courses)]
    command = np.tile(np.array([speed, 0.0, 0.0], dtype=np.float32), (count, 1))
    tracker = StraightRouteTracker(speed) if route_velocity else None
    routes = [route_expert(course) for course in courses]
    expert_id = np.array([entry[0] for entry in routes])
    mixed = {i: MixedProgress(course) for i, course in enumerate(courses) if course.segments}
    contact_meter = env.stair_contacts
    contact_sections = {}
    contact_last_seen = {}
    tick_impact = np.zeros(count, dtype=np.float32)
    if contact_meter:
        for i, progress in mixed.items():
            for index, section in enumerate(progress.sections):
                offset = sum(len(previous.boxes) for previous in progress.sections[:index])
                record = progress.results[index]
                record.update(impact_events=0, max_impact_force_n=0., impacts_by_link={})
                for box in range(offset, offset + len(section.boxes)):
                    contact_sections[i, box] = record
    reliability = np.array([not course.degraded for course in courses], dtype=np.float32)
    infer_experts = mode == "routed" or collect or expert_probability > 0
    use_recovery = mode == "student" and getattr(student, "has_recovery", False)
    if route_velocity and use_recovery:
        raise ValueError("Route velocity requires a direct joint-output policy")
    nominal_observations = None
    if collect_demonstrator:
        nominal_observations = ExpertPair(None, [], pair.go2, pair.manifest, count)
    if infer_experts and np.any(expert_id < 0):
        raise ValueError("This course requires a conservative expert before it can be collected")
    active = np.ones(count, dtype=bool)
    failed = np.zeros(count, dtype=bool)
    passed = np.zeros(count, dtype=bool)
    position = np.zeros((count, 3))
    max_base_height = np.zeros(count)
    peak_tilt = np.zeros(count)
    tracking = np.zeros(count)
    lateral_sum = np.zeros(count)
    peak_lateral = np.zeros(count)
    regularity = np.zeros(count)
    scores = np.zeros(count)
    correct = np.zeros(count)
    fallbacks = np.zeros(count)
    clean_observations = np.zeros(count, dtype=int)
    clean_fallbacks = np.zeros(count, dtype=int)
    degraded_fallbacks = np.zeros(count, dtype=int)
    recovery_attempts = np.zeros(count, dtype=int)
    ticks = np.zeros(count, dtype=int)
    max_foot = np.zeros(count)
    crest_seen = np.zeros(count, dtype=bool)
    cleared_stairs = np.zeros(count, dtype=bool)
    high_steps = np.zeros(count, dtype=int)
    was_high = np.zeros(count, dtype=bool)
    previous_visual = np.tile(pair.visual_default, (count, 1))
    previous_blind = previous_visual.copy()
    previous_target = previous_visual.copy()
    physical_steps = 0
    samples = [[] for _ in courses]
    conflict_sum = np.zeros(count)
    reaching_obstacle = np.array([course.course_end for course in courses])
    finish_at_goal = np.array([course.spawn is not None or bool(course.segments) for course in courses])
    solid_boxes = {
        i: tuple(box for box in course.boxes if box.collision)
        for i, course in enumerate(courses) if course.physical_obstacle and not course.segments
    }
    stair_indices = [i for i, boxes in solid_boxes.items() if boxes]
    crests = {}
    for i in stair_indices:
        if courses[i].goal_surface_height is None:
            highest = max(box.center[2] + box.size[2] / 2 for box in solid_boxes[i])
            crests[i] = tuple(
                box for box in solid_boxes[i]
                if np.isclose(box.center[2] + box.size[2] / 2, highest)
            )
    last_edges = {
        i: max(box.center[0] + box.size[0] / 2 for box in solid_boxes[i]) for i in stair_indices
    }
    crossed_boxes = {
        i: np.zeros(len(solid_boxes[i]), dtype=bool)
        for i in stair_indices if courses[i].name == "obstacle_10"
    }

    def capture(state):
        for camera, xyz, quat in zip(cameras, state["position"], state["quaternion"], strict=True):
            camera.capture(xyz, quat)

    def camera_substep():
        nonlocal physical_steps
        physical_steps += 1
        if contact_meter:
            for i, box, link, force in contact_meter.impacts():
                if not active[i]:
                    continue
                record = contact_sections[i, box]
                record["max_impact_force_n"] = max(record["max_impact_force_n"], force)
                key = (i, record["terrain"], link)
                if physical_steps - contact_last_seen.get(key, -6) >= 6:
                    record["impact_events"] += 1
                    links = record["impacts_by_link"]
                    links[link] = links.get(link, 0) + 1
                contact_last_seen[key] = physical_steps
                tick_impact[i] = max(tick_impact[i], force)
        if physical_steps % 10 == 0:
            capture(env.state())

    capture(env.state())
    for step in range(steps):
        if not active.any():
            break
        state = env.state()
        for i, progress in mixed.items():
            expert_id[i] = progress.expert_id(state["position"][i, 0])
        depth = np.stack([camera.history() for camera in cameras])
        if visible_reliability:
            reliability = np.array([camera.reliable() for camera in cameras], dtype=np.float32)
        policy_command = tracker.command(state["position"], state["quaternion"]) if tracker else command
        if use_recovery:
            policy_command, retried = student.reference_command(command, state)
            recovery_attempts += active & retried
        proprio = pair.observations(state, policy_command)
        sample_proprio = (
            nominal_observations.observations(state, command) if nominal_observations is not None else proprio
        )
        if infer_experts:
            visual, blind, raw_visual, raw_blind = pair.actions(depth)
            chosen = np.where(expert_id[:, None] == 0, visual, blind)
            distance, score, direction = conflict(
                visual, blind, previous_visual, previous_blind, pair.blind_scale
            )
            conflict_sum[active] += score[active]
            previous_visual, previous_blind = visual, blind
        if mode == "student":
            target, prediction = student(depth, proprio)
            if expert_probability:
                use_expert = rng.random(count) < expert_probability
                target = np.where(use_expert[:, None], chosen, target)
            scores[active] += prediction[active]
            correct[active] += ((prediction >= 0.5) == reliability)[active]
            fallbacks[active] += (prediction < 0.5)[active]
            clean_observations += active & (reliability == 1)
            clean_fallbacks += active & (reliability == 1) & (prediction < 0.5)
            degraded_fallbacks += active & (reliability == 0) & (prediction < 0.5)
        elif mode == "visual":
            target = visual if infer_experts else pair.visual_actions(depth)[0]
        elif mode == "blind":
            target = blind if infer_experts else pair.blind_actions()[0]
        else:
            target = chosen
        if not np.isfinite(target).all():
            raise RuntimeError(f"{mode} emitted a non-finite target at policy step {step}")
        target = np.where(active[:, None], target, previous_target)
        difference = np.abs(target - previous_target).mean(axis=-1)
        regularity[active] += difference[active]
        pair.record_execution(target)
        if nominal_observations is not None:
            nominal_observations.record_execution(target)
        ticks[active] += 1
        tick_impact.fill(0.)
        env.step(target, camera_substep)
        result = env.state()
        tracking_command = policy_command if tracker else command
        tracking[active] += np.linalg.norm(result["velocity"][:, :2] - tracking_command[:, :2], axis=-1)[active]
        lateral = np.abs(result["position"][:, 1])
        lateral_sum[active] += lateral[active]
        peak_lateral[active] = np.maximum(peak_lateral[active], lateral[active])
        tilt = np.rad2deg(np.arccos(np.clip(-result["gravity"][:, 2], -1, 1)))
        peak_tilt[active] = np.maximum(peak_tilt, tilt)[active]
        position[active] = result["position"][active]
        max_base_height[active] = np.maximum(max_base_height, position[:, 2])[active]
        # Count transitions above 12 cm on physically flat courses.
        feet = result["feet"][..., 2].max(axis=-1)
        max_foot[active] = np.maximum(max_foot, feet)[active]
        high = feet > 0.12
        high_event = high & ~was_high
        high_steps[active] += high_event[active]
        was_high = high
        fell = (result["position"][:, 2] < 0.17) | (tilt > 65)
        for i, progress in mixed.items():
            if active[i]:
                progress.observe(state["position"][i, 0], position[i], result["feet"][i], high_event[i], fell[i])
                cleared_stairs[i] = progress.passed()
        for i in stair_indices:
            if not active[i] or fell[i]:
                continue
            x, y, z = result["position"][i]
            goal_height = courses[i].goal_surface_height
            if i in crossed_boxes:
                for j, box in enumerate(solid_boxes[i]):
                    crossed_boxes[i][j] |= (
                        abs(x - box.center[0]) <= box.size[0] / 2
                        and abs(y - box.center[1]) <= box.size[1] / 2
                        and z >= box.center[2] + box.size[2] / 2 + 0.17
                    )
                on_crest = bool(crossed_boxes[i].all())
                clear = result["feet"][i, :, 0].min() > last_edges[i]
            elif goal_height is None:
                on_crest = any(
                    abs(x - box.center[0]) <= box.size[0] / 2 and abs(y - box.center[1]) <= box.size[1] / 2
                    and z >= box.center[2] + box.size[2] / 2 + 0.17
                    for box in crests[i]
                )
                clear = result["feet"][i, :, 0].min() > last_edges[i]
            else:
                on_crest = x >= reaching_obstacle[i] and z >= goal_height + 0.17 and abs(y) <= 1.0
                clear = result["feet"][i, :, 2].min() >= courses[i].goal_foot_height
            crest_seen[i] |= on_crest
            cleared_stairs[i] |= crest_seen[i] and clear
        passed |= active & ~fell & (position[:, 0] >= reaching_obstacle)
        if collect:
            for i in np.flatnonzero(active):
                samples[i].append({
                    "depth": depth[i], "proprio": sample_proprio[i].copy(),
                    "visual_action": visual[i], "blind_action": blind[i],
                    "visual_raw_action": raw_visual[i], "blind_raw_action": raw_blind[i],
                    "expert_action": (target[i] if collect_demonstrator else chosen[i]), "expert_id": expert_id[i],
                    "action_label_source": "demonstrator" if collect_demonstrator else "routed_expert",
                    "visual_reliability": reliability[i],
                    "physical_obstacle": expert_id[i] == 0 if i in mixed else courses[i].physical_obstacle,
                    "action_l2": distance[i], "action_conflict": score[i], "direction_conflict": direction[i],
                    "joint_difference": visual[i] - blind[i], "gravity": state["gravity"][i],
                    "foot_height": state["feet"][i, :, 2],
                    "corruption_type": courses[i].corruption, "route_reason": routes[i][1],
                    "position_after_step": result["position"][i], "fell": fell[i],
                })
                if contact_meter:
                    samples[i][-1]["impact_force_n"] = tick_impact[i]
        failed |= active & fell
        active &= ~(fell | (finish_at_goal & passed & cleared_stairs))
        previous_target = target
    metrics = [
        {
            "scene": course.name, "seed": seed, "geometry_seed": course.geometry_seed,
            "fake_step_height_m": course.boxes[0].size[2] if course.name in VIRTUAL_STAIR_SCENES else None,
            "expert_id": int(expert_id[i]),
            "route": routes[i][1], "steps": int(ticks[i]), "final_x_m": float(position[i, 0]),
            "final_xyz_m": position[i].tolist(), "max_base_height_m": float(max_base_height[i]),
            "distance_m": float(position[i, 0] - (course.spawn[0] if course.spawn is not None else 0)),
            "success": bool(passed[i] and not failed[i]
                            and (i not in stair_indices and i not in mixed or cleared_stairs[i])),
            "fell": bool(failed[i]),
            "crest_reached": bool(crest_seen[i]) if i in stair_indices else None,
            "all_feet_past_stairs": bool(cleared_stairs[i]) if i in crests else None,
            "all_feet_at_goal_height": (
                bool(cleared_stairs[i]) if course.goal_surface_height is not None else None
            ),
            "obstacles_crossed": int(crossed_boxes[i].sum()) if i in crossed_boxes else None,
            "max_tilt_deg": float(peak_tilt[i]), "speed_mae_mps": float(tracking[i] / ticks[i]),
            "action_change_rad": float(regularity[i] / ticks[i]), "max_foot_height_m": float(max_foot[i]),
            "high_foot_events": int(high_steps[i]),
            "mean_conflict": float(conflict_sum[i] / ticks[i]) if infer_experts else None,
            "reliability_mean": float(scores[i] / ticks[i]) if mode == "student" else None,
            "reliability_accuracy": float(correct[i] / ticks[i]) if mode == "student" else None,
            "predicted_fallback_rate": float(fallbacks[i] / ticks[i]) if mode == "student" else None,
            "false_fallback_rate": (
                float(clean_fallbacks[i] / clean_observations[i]) if clean_observations[i] else None
            ),
            "degraded_observation_steps": int(ticks[i] - clean_observations[i]) if mode == "student" else None,
            "degraded_fallback_steps": int(degraded_fallbacks[i]) if mode == "student" else None,
            "recovery_attempts": int(recovery_attempts[i]),
        }
        for i, course in enumerate(courses)
    ]
    for i, (course, episode) in enumerate(zip(courses, samples, strict=True)):
        if i in mixed:
            metrics[i]["segments"] = mixed[i].results
            metrics[i]["course_length_m"] = course.course_end
            metrics[i]["mean_abs_cross_track_m"] = float(lateral_sum[i] / ticks[i])
            metrics[i]["max_abs_cross_track_m"] = float(peak_lateral[i])
            metrics[i]["command_profile"] = "route_velocity" if route_velocity else "fixed_forward"
            if env.spawn_perturbations is not None:
                offset, yaw = env.spawn_perturbations[i]
                metrics[i]["initial_lateral_offset_m"] = float(offset)
                metrics[i]["initial_yaw_offset_deg"] = float(np.rad2deg(yaw))
            if contact_meter:
                metrics[i]["impact_events"] = sum(s["impact_events"] for s in mixed[i].results)
        if course.name in GRASS_STAIR_SCENES:
            # The first five boxes are stair treads in both paired courses.
            riser = course.boxes[0].size[2]
            taller_grass = [box.size[2] for box in course.boxes[5:]]
            metrics[i]["grass_stair_geometry"] = {
                "riser_m": riser,
                "crest_m": max(box.size[2] for box in course.boxes[:5]),
                "grass_min_m": min(taller_grass),
                "grass_max_m": max(taller_grass),
            }
        for sample in episode:
            sample["episode_success"] = metrics[i]["success"]
    return metrics, samples
