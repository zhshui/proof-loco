"""Run Go2 expert baselines and train the dual-expert DAgger student in Isaac Lab.

    python scripts/dual_expert/run_dagger.py --go2-root ../go2_rl_lab --mode baselines
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experts import BlindExpert, PROOF_DEMO_REF, VisualExpert, demo_manifest
from isaac_scene import IsaacGo2, simulation_cfg
from rollout import ExpertPair, rollout
from scenes import (
    EVAL_SCENES, GRASS_STAIR_SCENES, ROBOGAUGE_SCENES, TRAIN_SCENES, VIRTUAL_STAIR_SCENES,
    load_robogauge_scene, make_scene,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go2-root", type=Path, required=True)
    parser.add_argument("--go2-usd", type=Path, help="Override the Go2 RL Lab USD asset")
    parser.add_argument("--blind-checkpoint", type=Path)
    parser.add_argument("--visual-ref", default=PROOF_DEMO_REF)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--visualizer", choices=("newton_gl", "newton_rtx"),
                        help="Enable a live Newton visualizer for an interactive replay")
    parser.add_argument("--capture-image", type=Path,
                        help="Save one rendered frame after the replay")
    parser.add_argument("--loop-route", action="store_true",
                        help="Restart the route after completion until the visualizer is closed")
    parser.add_argument("--mode", choices=("baselines", "train", "evaluate", "export", "compare", "expert", "collect"),
                        default="baselines")
    parser.add_argument("--expert", choices=("blind", "visual"))
    parser.add_argument("--collection-controller", choices=("routed", "blind", "visual", "student"),
                        default="routed")
    parser.add_argument("--collect-demonstrator", action="store_true",
                        help="Save executed demonstration actions with nominal-command observations")
    parser.add_argument("--output", type=Path, default=Path("logs/dual_expert"))
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--steps", type=int, default=330)
    parser.add_argument("--speed", type=float, default=0.65)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--experiment", choices=("mixed_bc", "routed_bc", "dagger", "dagger_reliability"))
    parser.add_argument("--blind-initialization", action="store_true")
    parser.add_argument("--visual-correction-limit", type=float, default=0.06)
    parser.add_argument("--student-checkpoint", type=Path)
    parser.add_argument("--student-only", action="store_true")
    parser.add_argument("--visible-reliability", action="store_true")
    parser.add_argument("--measure-impacts", action="store_true")
    parser.add_argument("--route-velocity", action="store_true",
                        help="Follow the mixed-course centerline using planar velocity commands")
    parser.add_argument("--mixed-virtual", choices=("rock", "stairs"), default="rock",
                        help="Use a single virtual rock (default) or the historical five-tread obstacle")
    parser.add_argument("--spawn-offset-m", type=float, default=0.,
                        help="Sample the initial lateral offset uniformly within this magnitude")
    parser.add_argument("--spawn-yaw-deg", type=float, default=0.,
                        help="Sample the initial yaw uniformly within this magnitude")
    parser.add_argument("--scenes", nargs="+", choices=(*EVAL_SCENES, *ROBOGAUGE_SCENES, *GRASS_STAIR_SCENES, "mixed"))
    parser.add_argument("--fake-step-heights", type=float, nargs="+", metavar="METERS",
                        help="Test each supplied virtual stair riser height in every replica")
    parser.add_argument("--robogauge-root", type=Path)
    args = parser.parse_args()
    if min(args.replicas, args.steps, args.rounds, args.epochs) < 1 or not 0.0 < args.speed <= 1.0:
        parser.error("Replica, step, round and epoch counts must be positive and speed within (0, 1]")
    if args.route_velocity and args.scenes != ["mixed"]:
        parser.error("--route-velocity requires --scenes mixed")
    if args.measure_impacts and args.scenes != ["mixed"]:
        parser.error("--measure-impacts requires --scenes mixed")
    if not all(np.isfinite(value) and value >= 0 for value in (args.spawn_offset_m, args.spawn_yaw_deg)):
        parser.error("Spawn perturbation magnitudes must be finite and nonnegative")
    if (args.spawn_offset_m or args.spawn_yaw_deg) and args.scenes != ["mixed"]:
        parser.error("Spawn perturbations require --scenes mixed")
    if args.visual_correction_limit <= 0:
        parser.error("Visual correction limit must be positive")
    if args.loop_route and (args.mode != "evaluate" or not args.student_only or args.student_checkpoint is None):
        parser.error("--loop-route requires --mode evaluate --student-only and --student-checkpoint")
    if args.mode == "evaluate" and args.student_checkpoint is not None and args.experiment is None:
        parser.error("--student-checkpoint requires --experiment")
    if args.mode == "export" and args.student_checkpoint is None:
        parser.error("--mode export requires --student-checkpoint")
    if args.mode == "compare" and (
        args.student_checkpoint is None or not args.student_checkpoint.name.endswith(".torchscript.pt")
    ):
        parser.error("--mode compare requires a TorchScript --student-checkpoint")
    if (args.mode == "expert") != (args.expert is not None):
        parser.error("--mode expert and --expert must be used together")
    if args.mode == "collect" and args.collection_controller == "student" and args.student_checkpoint is None:
        parser.error("Student collection requires --student-checkpoint")
    if args.collect_demonstrator and (args.mode != "collect" or args.collection_controller != "student"):
        parser.error("--collect-demonstrator requires Student collection")
    if any(name in ROBOGAUGE_SCENES for name in args.scenes or ()) and args.robogauge_root is None:
        parser.error("RoboGauge scenes require --robogauge-root")
    if args.fake_step_heights is not None:
        if not all(np.isfinite(height) and height > 0 for height in args.fake_step_heights):
            parser.error("Virtual stair heights must be positive and finite")
        if args.scenes is not None and not set(args.scenes).intersection(VIRTUAL_STAIR_SCENES):
            parser.error("--fake-step-heights requires a virtual stair scene")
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
    root = args.go2_root.resolve()
    sys.path[:0] = [str(root), *(str(root / "source" / name) for name in ("rsl_rl", "go2_rl_lab"))]
    if args.go2_usd:
        os.environ["GO2_USD_PATH"] = str(args.go2_usd.resolve())
    from deploy.deploy_mujoco.utils.mujoco import load_config
    from isaaclab.app import launch_simulation

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    args.output.mkdir(exist_ok=True, parents=True)
    go2 = load_config(root / "deploy/deploy_mujoco/config.yaml")
    blind_path = args.blind_checkpoint or root / "model_82500.pt"
    manifest = demo_manifest(args.visual_ref)
    names = args.scenes or (TRAIN_SCENES if args.mode == "train" else EVAL_SCENES)
    courses = []
    for replica in range(args.replicas):
        for name in names:
            seed = args.seed + replica
            if name in ROBOGAUGE_SCENES:
                courses.append(load_robogauge_scene(args.robogauge_root, name, seed))
            elif name in VIRTUAL_STAIR_SCENES and args.fake_step_heights is not None:
                for index, height in enumerate(args.fake_step_heights):
                    geometry_seed = seed + args.replicas * index
                    courses.append(make_scene(name, geometry_seed, fake_step_height=height))
            else:
                courses.append(make_scene(name, seed, mixed_virtual=args.mixed_virtual))
    deployment = (
        args.mode == "evaluate" and args.student_only and args.student_checkpoint is not None
        and args.student_checkpoint.name.endswith(".torchscript.pt")
    )
    blind = None if deployment or args.expert == "visual" else BlindExpert(blind_path)
    visual = [] if deployment or args.expert == "blind" or args.mode in ("export", "compare") else [
        VisualExpert(args.visual_ref) for _ in courses
    ]
    pair = ExpertPair(blind, visual, go2, manifest, len(courses))
    dump(args.output / f"{args.mode}-config.json", {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "blind_checkpoint": str(blind_path), "joint_order": manifest["robot"]["actionJointNames"],
        "policy_hz": 50, "camera_hz": 20, "experts_loaded": not deployment,
    })
    if args.mode == "export":
        from student import export_student, load_student

        model, _ = load_student(args.student_checkpoint, pair)
        export_student(args.output / "student-deployment.torchscript.pt", model)
        return
    cfg = simulation_cfg(args.device, visuals=args.visualizer is not None)
    if args.mode == "expert":
        torch.manual_seed(args.seed)
    with launch_simulation(cfg, {"visualizer": [args.visualizer] if args.visualizer else [],
                                 "device": args.device}):
        spacing = 13.0 if any(name in ROBOGAUGE_SCENES for name in names) else 7.0
        if "mixed" in names:
            spacing = max(course.course_end for course in courses) + 10.
        spawn_perturbations = None
        if args.spawn_offset_m or args.spawn_yaw_deg:
            magnitudes = np.array([args.spawn_offset_m, np.deg2rad(args.spawn_yaw_deg)])
            spawn_perturbations = [np.random.default_rng([course.geometry_seed, 317]).uniform(-1, 1, 2) * magnitudes
                                   for course in courses]
        env = IsaacGo2(cfg, courses, manifest["robot"]["actionJointNames"], env_spacing=spacing,
                      measure_impacts=args.measure_impacts, spawn_perturbations=spawn_perturbations,
                      visuals_enabled=args.visualizer is not None)
        if args.visualizer:
            for visualizer in env.sim.visualizers:
                visualizer.set_camera_view((12.0, -3.5, 2.2), (12.0, 0.0, 0.55))

        def run(mode, *, seed=args.seed, **kwargs):
            return rollout(
                env, courses, manifest["camera"], pair, mode=mode,
                steps=args.steps, speed=args.speed, seed=seed, visible_reliability=args.visible_reliability,
                route_velocity=args.route_velocity,
                **kwargs,
            )

        if args.loop_route:
            from student import StudentRunner

            runner = StudentRunner(torch.jit.load(str(args.student_checkpoint), map_location="cpu"), exported=True)
            route_index = 0
            while env.sim.is_running():
                runner.reset()
                metrics, _ = run("student", seed=args.seed + route_index, student=runner)
                route_index += 1
                print(json.dumps({"loop_route": route_index, "metrics": metrics}, allow_nan=False), flush=True)
            print(f"[INFO] Loop stopped after {route_index} route(s)", flush=True)
        elif args.mode == "collect":
            mode = args.collection_controller
            runner = None
            if mode == "student":
                from student import StudentRunner

                policy = torch.jit.load(str(args.student_checkpoint), map_location="cpu")
                if hasattr(policy, "reference_command") and not args.collect_demonstrator:
                    raise ValueError("Student collection uses a direct joint policy")
                runner = StudentRunner(policy, exported=True)
            metrics, episodes = run(mode, student=runner, collect=True,
                                    collect_demonstrator=args.collect_demonstrator)
            save_dataset(args.output / "trajectories.npz", episodes)
            dump(args.output / "rollout.json", metrics)
        elif args.mode == "expert":
            metrics, _ = run(args.expert)
            dump(args.output / "expert-evaluation.json", metrics)
        elif args.mode == "compare":
            from student import StudentRunner

            torch.manual_seed(args.seed)
            blind_results, _ = run("blind")
            student = StudentRunner(torch.jit.load(str(args.student_checkpoint), map_location="cpu"), exported=True)
            torch.manual_seed(args.seed)
            student_results, _ = run("student", student=student)
            dump(args.output / "paired-acceptance.json", {"blind": blind_results, "student": student_results})
        elif args.mode == "baselines":
            results = {}
            for mode in ("visual", "blind", "routed"):
                metrics, episodes = run(mode, collect=True)
                results[mode] = metrics
                dump(args.output / "isaac-baselines.json", results)
                save_dataset(args.output / f"baseline-{mode}.npz", episodes)
                print(json.dumps({mode: metrics}), flush=True)
        elif args.mode == "train":
            from student import train_experiments

            train_experiments(args, pair, run, dump, save_dataset)
        else:
            from student import evaluate_experiments

            evaluate_experiments(args, pair, run, dump)
        if args.capture_image:
            if not args.visualizer:
                raise ValueError("--capture-image requires --visualizer")
            from PIL import Image

            visualizers = env.sim.visualizers
            if not visualizers:
                raise RuntimeError("The requested visualizer did not initialize")
            frame = visualizers[0].render_rgb_array()
            if frame is None:
                raise RuntimeError("The visualizer did not provide an RGB frame")
            args.capture_image.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame).save(args.capture_image)


if __name__ == "__main__":
    main()
