"""Collect, evaluate or play a whole mixed route in Isaac Lab."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from experts import BLIND_CHECKPOINT, GO2_ROOT, GO2_USD, BlindExpert, VisualExpert, demo_manifest, load_go2
from isaac_scene import IsaacGo2, simulation_cfg
from rollout import ExpertPair, rollout
from scenes import make_mixed_scene
from student import StudentRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go2-root", type=Path, default=GO2_ROOT)
    parser.add_argument("--go2-usd", type=Path, default=GO2_USD if GO2_USD.exists() else None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--visualizer", choices=("newton_gl", "newton_rtx"))
    parser.add_argument("--loop-route", action="store_true")
    parser.add_argument("--controller", choices=("blind", "visual", "student"), default="student")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("logs/dual_expert/play"))
    parser.add_argument("--seed", type=int, default=106021)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1450)
    parser.add_argument("--speed", type=float, default=0.75)
    parser.add_argument("--student-checkpoint", type=Path)
    parser.add_argument("--mixed-virtual", choices=("rock", "stairs"), default="rock")
    parser.add_argument("--spawn-offset-m", type=float, default=0.)
    parser.add_argument("--spawn-yaw-deg", type=float, default=0.)
    args = parser.parse_args()
    if min(args.replicas, args.steps) < 1 or not 0.0 < args.speed <= 1.0:
        parser.error("Replica and step counts must be positive and speed within (0, 1]")
    if not all(np.isfinite(value) and value >= 0 for value in (args.spawn_offset_m, args.spawn_yaw_deg)):
        parser.error("Spawn perturbation magnitudes must be finite and nonnegative")
    if args.loop_route and (args.collect or not args.visualizer):
        parser.error("--loop-route requires a visualizer and cannot be combined with --collect")
    if args.controller == "student" and not args.student_checkpoint:
        parser.error("Student replay requires --student-checkpoint")
    return args


def dump(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_dataset(path: Path, episodes: list[list[dict]]) -> None:
    arrays = {
        key: np.stack([item[key] for episode in episodes for item in episode])
        for key in episodes[0][0]
    }
    arrays["episode_lengths"] = np.array([len(episode) for episode in episodes])
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.go2_usd:
        os.environ["GO2_USD_PATH"] = str(args.go2_usd.resolve())
    go2 = load_go2(args.go2_root)
    from isaaclab.app import launch_simulation

    torch.set_num_threads(2)
    args.output.mkdir(exist_ok=True, parents=True)
    manifest = demo_manifest()
    courses = [make_mixed_scene(args.seed + i, virtual_layout=args.mixed_virtual) for i in range(args.replicas)]
    blind = BlindExpert(BLIND_CHECKPOINT) if args.collect or args.controller == "blind" else None
    visual = [VisualExpert() for _ in courses] if args.collect or args.controller == "visual" else []
    pair = ExpertPair(blind, visual, go2, manifest, len(courses))
    runner = StudentRunner(args.student_checkpoint) if args.controller == "student" else None
    cfg = simulation_cfg(args.device, visuals=args.visualizer is not None)
    # Match simulation randomness even when one controller initialized network parameters.
    torch.manual_seed(args.seed)
    with launch_simulation(cfg, {"visualizer": [args.visualizer] if args.visualizer else [],
                                 "device": args.device}):
        spacing = max(course.course_end for course in courses) + 10.
        spawn_perturbations = None
        if args.spawn_offset_m or args.spawn_yaw_deg:
            magnitudes = np.array([args.spawn_offset_m, np.deg2rad(args.spawn_yaw_deg)])
            spawn_perturbations = [np.random.default_rng([course.geometry_seed, 317]).uniform(-1, 1, 2) * magnitudes
                                   for course in courses]
        env = IsaacGo2(cfg, courses, manifest["robot"]["actionJointNames"], env_spacing=spacing,
                      spawn_perturbations=spawn_perturbations,
                      visuals_enabled=args.visualizer is not None)
        if args.visualizer:
            for visualizer in env.sim.visualizers:
                visualizer.set_camera_view((12.0, -3.5, 2.2), (12.0, 0.0, 0.55))

        while True:
            if runner is not None:
                runner.hidden = None
            metrics, episodes = rollout(env, courses, manifest["camera"], pair, mode=args.controller,
                                        steps=args.steps, speed=args.speed, student=runner, collect=args.collect)
            if args.collect:
                save_dataset(args.output / "trajectories.npz", episodes)
            dump(args.output / "rollout.json", metrics)
            print(json.dumps(metrics, allow_nan=False), flush=True)
            if not args.loop_route or not env.sim.is_running():
                break


if __name__ == "__main__":
    main()
