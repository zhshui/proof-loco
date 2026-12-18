"""Replay seeded mixed courses with route tracking and whole-route scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from stair_contacts import MIN_IMPACT_FORCE_N, STRONG_IMPACT_FORCE_N


def summarize(rows):
    return {
        "routes": len(rows),
        "passed": sum(row["success"] for row in rows),
        "falls": sum(row["fell"] for row in rows),
        "lateral_exits": sum(row["lateral_exit"] for row in rows),
        "mean_planar_speed_error_mps": mean(row["speed_mae_mps"] for row in rows),
        "mean_abs_cross_track_m": mean(row["mean_abs_cross_track_m"] for row in rows),
        "max_abs_cross_track_m": max(row["max_abs_cross_track_m"] for row in rows),
        "impact_threshold_n": MIN_IMPACT_FORCE_N,
        "strong_impact_threshold_n": STRONG_IMPACT_FORCE_N,
        "impact_events": sum(row["impact_events"] for row in rows),
        "routes_with_impact": sum(row["impact_events"] > 0 for row in rows),
        "routes_with_strong_impact": sum(row["max_impact_force_n"] >= STRONG_IMPACT_FORCE_N for row in rows),
        "mean_route_peak_force_n": mean(row["max_impact_force_n"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go2-root", type=Path)
    parser.add_argument("--go2-usd", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--controllers", nargs="+", choices=("student", "blind", "visual"),
                        default=("student", "blind", "visual"))
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--mixed-virtual", choices=("rock", "stairs"), default="rock")
    parser.add_argument("--speeds", nargs="+", type=float, default=(.55, .65, .75, .85, .95))
    parser.add_argument("--spawn-offset-m", type=float, default=0.)
    parser.add_argument("--spawn-yaw-deg", type=float, default=0.)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--replicas", type=int, default=4, help="Courses per speed")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse completed batches from the same replay")
    args = parser.parse_args()
    if "student" in args.controllers and not args.checkpoint:
        parser.error("Student replay requires --checkpoint")
    if len(set(args.controllers)) != len(args.controllers):
        parser.error("Duplicate controllers")
    if min(args.replicas, args.workers) < 1:
        parser.error("Replica and worker counts must be positive")
    if not all(0. < speed <= 1. for speed in args.speeds):
        parser.error("Speeds must be within (0, 1]")
    args.output.mkdir(parents=True, exist_ok=True)
    batches = []
    for index, speed in enumerate(args.speeds):
        for offset in range(0, args.replicas, 4):
            seed = args.seed + index * args.replicas + offset
            batches.append((speed, seed, min(4, args.replicas - offset)))
    checkpoint_hash = None
    if args.checkpoint:
        with args.checkpoint.open("rb") as checkpoint:
            checkpoint_hash = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    plan = {
        "batches_speed_seed_replicas": batches, "controllers": args.controllers,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_sha256": checkpoint_hash,
        "command_profile": "route_velocity",
        "mixed_virtual": args.mixed_virtual,
        "measure_impacts": True,
        "initial_perturbation_bounds": {"lateral_m": args.spawn_offset_m, "yaw_deg": args.spawn_yaw_deg},
    }
    if args.resume:
        config_path = args.output / "replay-config.json"
        config = json.dumps({**plan, "collect": args.collect,
                             "go2_root": str(args.go2_root.resolve()) if args.go2_root else None,
                             "go2_usd": str(args.go2_usd.resolve()) if args.go2_usd else None}, indent=2) + "\n"
        if config_path.exists() and config_path.read_text() != config:
            parser.error(f"Replay options differ from {config_path}")
        config_path.write_text(config)
    common = [sys.executable, "-u", str(Path(__file__).with_name("run_dagger.py")),
              "--mixed-virtual", args.mixed_virtual]
    if args.go2_root:
        common.extend(("--go2-root", str(args.go2_root)))
    if args.go2_usd:
        common.extend(("--go2-usd", str(args.go2_usd)))
    common.extend(("--spawn-offset-m", str(args.spawn_offset_m), "--spawn-yaw-deg", str(args.spawn_yaw_deg)))

    def evaluate(controller, batch):
        speed, seed, replicas = batch
        output = args.output / controller / f"{speed}-{seed}"
        output.mkdir(parents=True, exist_ok=True)
        options = ["--output", str(output), "--speed", str(speed), "--seed", str(seed),
                   "--replicas", str(replicas), "--steps", str(math.ceil(50 * (13 / speed + 6)))]
        options.extend(("--controller", controller))
        if args.collect:
            options.append("--collect")
        if controller == "student":
            options.extend(("--student-checkpoint", str(args.checkpoint)))
        done = output / "replay-complete"
        if not args.resume or not done.is_file():
            done.unlink(missing_ok=True)
            with (output / "run.log").open("w") as log:
                subprocess.run(common + options, stdout=log, stderr=subprocess.STDOUT, check=True,
                               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        rows = json.loads((output / "rollout.json").read_text())
        if [row["geometry_seed"] for row in rows] != list(range(seed, seed + replicas)):
            raise RuntimeError(f"Unexpected routes for {controller} at {speed} m/s and seed {seed}")
        if args.resume:
            done.touch()
        return rows

    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(evaluate, c, b): (c, b) for c, b in product(args.controllers, batches)}
        for future in as_completed(pending):
            controller, batch = pending[future]
            rows = future.result()
            results[controller, batch] = rows
            print(controller, batch, sum(row["success"] for row in rows), "/", len(rows), flush=True)
            ordered = {c: [row for b in batches for row in results.get((c, b), ())] for c in args.controllers}
            temporary = args.output / "episodes.tmp"
            temporary.write_text(json.dumps(ordered, indent=2) + "\n")
            temporary.replace(args.output / "episodes.json")
    temporary = args.output / "plan.tmp"
    temporary.write_text(json.dumps(plan, indent=2) + "\n")
    temporary.replace(args.output / "plan.json")
    (args.output / "summary.json").write_text(json.dumps({
        controller: summarize(rows) for controller, rows in ordered.items()
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
