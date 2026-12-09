"""Collect paired teachers, train a reward-selected policy and replay the acceptance routes."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from report_full_evaluation import episodes, geometry, mixed, standalone, validate_export
from run_dagger import dump


SPEEDS = (.55, .65, .75, .85, .95)
MIXED_SUITES = (
    ("fresh-mixed-100", 97000, SPEEDS, 20, "stairs"),
    ("low-speed-40", 101000, (.55, .575), 20, "stairs"),
    ("rock-mixed-40", 106000, SPEEDS, 8, "rock"),
)
BASIC_SCENES = ("flat", "stairs", "fake_stairs", "grass", "occlusion", "noise", "grass_noise")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def run(script, common, *args):
    subprocess.run(
        [sys.executable, "-u", str(Path(__file__).with_name(script)), *map(str, (*common, *args))],
        check=True,
        env={"XDG_CACHE_HOME": str(Path(tempfile.gettempdir()) / "proof-loco-warp-cache"),
             **os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def route_keys(seed, speeds, replicas):
    return [(seed + i * replicas + j, speed) for i, speed in enumerate(speeds) for j in range(replicas)]


def mixed_rows(folder, controller, keys, layout, checkpoint_hash=None):
    plan = read_json(folder / "plan.json")
    rows = episodes(folder, controller)
    actual = [(row["geometry_seed"], row["command_speed_mps"]) for row in rows]
    if (actual != keys or plan["checkpoint_sha256"] != checkpoint_hash or not plan["measure_impacts"]
            or plan.get("mixed_virtual", "stairs") != layout
            or plan["command_profile"] != "route_velocity"
            or any(plan["initial_perturbation_bounds"].values()) or any(row["recovery_attempts"] for row in rows)):
        raise ValueError(f"Unexpected route matrix, commands or checkpoint in {folder}")
    return rows


def standalone_rows(folder, suite, checkpoint_hash):
    configs = list(folder.rglob("evaluate-config.json"))
    if len(configs) != (5 if suite == "grass-40" else 1):
        raise ValueError(f"Incomplete standalone configuration in {folder}")
    rows = []
    for path in configs:
        cfg = read_json(path)
        if cfg["experts_loaded"] or digest(Path(cfg["student_checkpoint"])) != checkpoint_hash:
            raise ValueError(f"Unexpected checkpoint in {path}")
        for row in read_json(path.with_name("heldout-evaluation.json"))["dagger_reliability"]:
            rows.append({**row, "command_speed_mps": cfg["speed"]})
    speeds, seed, replicas, scenes = (SPEEDS, 102000, 4, ("grass_stairs", "grass_fake_stairs")) if suite == "grass-40" else (
        (.65,), 103000, 5, BASIC_SCENES)
    expected = sorted((seed, speed, scene) for seed, speed in route_keys(seed, speeds, replicas) for scene in scenes)
    actual = sorted((row["geometry_seed"], row["command_speed_mps"], row["scene"]) for row in rows)
    if expected != actual or any(row["recovery_attempts"] for row in rows):
        raise ValueError(f"Unexpected standalone route matrix in {folder}")
    return rows


def compare(candidate, reference, tolerance, *, check_lift=True):
    checks = {"completion": candidate["passed"] >= reference["passed"],
              "falls": candidate["falls"] <= reference["falls"]}
    if "impacts" in reference:
        checks["lateral_exits"] = candidate["lateral_exits"] <= reference["lateral_exits"]
        for name in ("impact_events", "sections_with_strong_impact", "mean_section_peak_force_n"):
            checks[name] = candidate["impacts"][name] <= reference["impacts"][name] * (1 + tolerance)
        if check_lift:
            checks["virtual_high_foot_events"] = (
                candidate["virtual_stairs"]["high_foot_events"] <=
                reference["virtual_stairs"]["high_foot_events"] * (1 + tolerance))
    elif check_lift:
        for scene in ("fake_stairs", "grass_fake_stairs"):
            if scene in reference["scenes"]:
                checks[f"{scene}_high_foot_events"] = (
                    candidate["scenes"][scene]["high_foot_events"] <=
                    reference["scenes"][scene]["high_foot_events"] * (1 + tolerance))
    return {"passed": all(checks.values()), "checks": checks, "candidate": candidate, "reference": reference}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("go2-root", "go2-usd", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="Protected 498-state fusion checkpoint")
    parser.add_argument("--feedback", type=Path, required=True, help="Prior contact-feedback policy for training rollouts")
    parser.add_argument("--reference", type=Path, required=True, help="Policy to match in acceptance replays")
    parser.add_argument("--reuse-collection", type=Path, help="Reuse complete, matched teacher trajectories")
    parser.add_argument("--additional-collection", type=Path, action="append",
                        help="Add matched trajectories from another training collection")
    parser.add_argument("--reference-results", type=Path, help="Reuse verified acceptance results for --reference")
    parser.add_argument("--resume", action="store_true", help="Continue the same pipeline in an existing output directory")
    parser.add_argument("--train-seed", type=int, default=103000)
    parser.add_argument("--training-layout", choices=("rock", "stairs"), default="rock")
    parser.add_argument("--replicas", type=int, default=4, help="Training courses per speed")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--init-head", type=Path)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--visual-slack", type=float, default=4.)
    parser.add_argument("--visual-primary", action="store_true",
                        help="Prefer visual demonstrations and disable lift penalties and protection")
    parser.add_argument("--strength", type=float, default=.55)
    parser.add_argument("--threshold", type=float, default=.60)
    parser.add_argument("--peak-weight", type=float, default=65.,
                        help="Peak contact force in newtons that costs one reward point")
    parser.add_argument("--strong-impact-penalty", type=float, default=0.)
    parser.add_argument("--time-penalty", type=float, default=0.)
    parser.add_argument("--virtual-lift-penalty", type=float)
    parser.add_argument("--steep-lift-penalty", type=float, default=0.)
    parser.add_argument("--metric-tolerance", type=float, default=0.,
                        help="Relative tolerance for impact and foot lift metrics")
    args = parser.parse_args()
    if args.virtual_lift_penalty is None:
        args.virtual_lift_penalty = 0. if args.visual_primary else 1.
    if args.visual_primary and (args.virtual_lift_penalty or args.steep_lift_penalty):
        parser.error("--visual-primary requires zero lift penalties")
    if (min(args.epochs, args.workers, args.replicas) < 1 or not 0. <= args.metric_tolerance < 1.
            or args.train_seed < 0):
        parser.error("Expected positive counts, a nonnegative seed and a metric tolerance in [0, 1)")
    keys = route_keys(args.train_seed, SPEEDS, args.replicas)
    test_seeds = {key[0] for _, seed, speeds, replicas, _ in MIXED_SUITES
                  for key in route_keys(seed, speeds, replicas)}
    if any(seed in test_seeds for seed, _ in keys):
        parser.error("Training and mixed acceptance geometry seeds must be disjoint")

    args.output.mkdir(parents=True, exist_ok=args.resume)
    with (args.output / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_pipeline(args, keys)


def run_pipeline(args, keys):
    defaults = {"init_head": None, "learning_rate": .001, "additional_collection": None, "peak_weight": 65.,
                "visual_primary": False, "strength": .55, "threshold": .60,
                "virtual_lift_penalty": 1., "steep_lift_penalty": 0.}
    settings = {name: str(value.resolve()) if isinstance(value, Path) else value
                for name, value in vars(args).items()
                if name not in ("resume", "workers") and (name not in defaults or value != defaults[name])}
    if args.additional_collection:
        settings["additional_collection"] = [str(path.resolve()) for path in args.additional_collection]
    inputs = {name: digest(getattr(args, name)) for name in ("base", "feedback", "reference", "go2_usd")}
    if args.init_head is not None:
        inputs["init_head"] = digest(args.init_head)
    config_path = args.output / "pipeline.json"
    config = {"settings": settings, "inputs": inputs}
    if config_path.exists():
        previous = read_json(config_path)
        for name, value in defaults.items():
            if name in previous["settings"] and previous["settings"][name] == value:
                previous["settings"].pop(name)
        if previous != config:
            raise ValueError(f"Pipeline options or input hashes differ from {config_path}")
    dump(config_path, config)

    hardware = ("--go2-root", args.go2_root, "--go2-usd", args.go2_usd)
    mixed_options = (*hardware, "--route-velocity", "--measure-impacts", "--workers", args.workers, "--resume")
    collection = args.reuse_collection or args.output / "collection"
    teacher_stats = {}
    for controller in ("student", "blind", "visual"):
        folder = collection / controller
        checkpoint = ("--checkpoint", args.feedback) if controller == "student" else ()
        if args.reuse_collection is None and not (folder / "plan.json").is_file():
            run("eval_mixed.py", mixed_options, "--controllers", controller, "--collect",
                "--seed", args.train_seed, "--replicas", args.replicas, "--mixed-virtual", args.training_layout,
                "--output", folder, *checkpoint)
        rows = mixed_rows(folder, controller, keys, args.training_layout, digest(args.feedback) if checkpoint else None)
        teacher_stats[controller] = mixed(rows)

    candidate = args.output / "student-deployment.torchscript.pt"
    if not (candidate.is_file() and (args.output / "training.json").is_file()):
        extra = args.additional_collection or []
        for path in extra:
            rows = episodes(path / "student", "student")
            if any(seed <= row["geometry_seed"] < seed + len(speeds) * replicas
                   for _, seed, speeds, replicas, _ in MIXED_SUITES for row in rows):
                raise ValueError(f"Training and mixed acceptance geometry seeds overlap in {path}")
        run("train_selected_experts.py", (), "--base", args.base, "--data", collection, *extra, "--output", args.output,
            "--epochs", args.epochs, "--visual-slack", args.visual_slack,
            "--threshold", args.threshold, "--strength", args.strength,
            "--visual-primary" if args.visual_primary else "--protect-low-lift",
            "--peak-weight", args.peak_weight, "--strong-impact-penalty", args.strong_impact_penalty,
            "--time-penalty", args.time_penalty,
            "--virtual-lift-penalty", args.virtual_lift_penalty, "--steep-lift-penalty", args.steep_lift_penalty,
            "--learning-rate", args.learning_rate, *(("--init-head", args.init_head) if args.init_head else ()))
    report = {
        **config,
        "collection": str(collection.resolve()), "teachers": teacher_stats,
        "checkpoint_sha256": digest(candidate), "export": validate_export(candidate), "suites": {},
    }
    dump(args.output / "verification.json", report)
    for suite, seed, speeds, replicas, layout in (*MIXED_SUITES, ("grass-40", 102000, SPEEDS, 4, None),
                                                  ("standard-35", 103000, (.65,), 5, None)):
        pair = {}
        for role, path in (("candidate", candidate), ("reference", args.reference)):
            cached = role == "reference" and args.reference_results is not None
            if cached and layout == "rock":
                cached = (args.reference_results / suite).is_dir()
            folder = (args.reference_results if cached else args.output / role) / suite
            if layout is not None:
                if not cached and not (folder / "plan.json").is_file():
                    run("eval_mixed.py", mixed_options, "--controllers", "student", "--checkpoint", path,
                        "--seed", seed, "--speeds", *speeds, "--replicas", replicas,
                        "--mixed-virtual", layout, "--output", folder)
                pair[role] = mixed_rows(folder, "student", route_keys(seed, speeds, replicas), layout, digest(path))
            else:
                if not cached and suite == "grass-40" and not (folder / "episodes.json").is_file():
                    run("eval_grass_stairs.py", hardware, "--checkpoint", path,
                        "--seed", seed, "--replicas", replicas, "--output", folder)
                elif not cached and suite == "standard-35" and not (folder / "heldout-evaluation.json").is_file():
                    run("run_dagger.py", hardware, "--mode", "evaluate", "--experiment", "dagger_reliability",
                        "--student-only", "--visible-reliability", "--scenes", *BASIC_SCENES, "--seed", seed,
                        "--replicas", replicas, "--steps", 420, "--student-checkpoint", path, "--output", folder)
                pair[role] = standalone_rows(folder, suite, digest(path))
        is_mixed = "segments" in pair["candidate"][0]
        if is_mixed and list(map(geometry, pair["candidate"])) != list(map(geometry, pair["reference"])):
            raise ValueError(f"Candidate and reference geometry differ in {suite}")
        summarize = mixed if is_mixed else standalone
        report["suites"][suite] = compare(summarize(pair["candidate"]), summarize(pair["reference"]),
                                         args.metric_tolerance, check_lift=not args.visual_primary)
        dump(args.output / "verification.json", report)
    report["reproduced"] = all(result["passed"] for result in report["suites"].values())
    dump(args.output / "verification.json", report)
    print(json.dumps({name: result["passed"] for name, result in report["suites"].items()}), flush=True)
    return 0 if report["reproduced"] else 1


if __name__ == "__main__":
    sys.exit(main())
