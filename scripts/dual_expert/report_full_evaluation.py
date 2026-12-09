"""Summarize the frozen-checkpoint standard, grass, mixed, and stress replays."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from eval_mixed import impact_summary, summarize
from run_dagger import dump


FLAT_SCENES = {"fake_stairs", "grass_fake_stairs", "flat", "grass", "occlusion", "noise", "grass_noise"}
VIRTUAL_STAIRS = {"fake_stairs", "grass_fake_stairs"}
SOLID_STAIRS = {"stairs", "steep_stairs", "grass_stairs"}


def episodes(folder, controller):
    rows = json.loads((folder / "episodes.json").read_text())
    return rows[controller] if isinstance(rows, dict) else rows


def validate_export(path):
    import torch

    torch.set_num_threads(1)
    model = torch.jit.load(str(path), map_location="cpu").eval()
    if model._c._method_names() != ["forward"]:
        raise ValueError("Expected a single forward-only policy")
    with torch.inference_mode():
        for batch in (1, 4):
            depth = torch.zeros(batch, 2, 23, 44)
            body = torch.zeros(batch, 10, 45)
            state = None
            for _ in range(3):
                joints, confidence, state = model(depth, body, state)
                if joints.shape != (batch, 12) or confidence.shape != (batch,):
                    raise ValueError("Unexpected policy output shape")
                if not all(torch.isfinite(tensor).all() for tensor in (joints, confidence, state)):
                    raise ValueError("Nonfinite policy output")
    return {"methods": ["forward"], "validated_batch_sizes": [1, 4],
            "joint_targets": 12, "recurrent_state": [int(state.shape[0]), "batch", int(state.shape[-1])]}


def failure(row):
    remaining = [s for s in row.get("segments", []) if not s["passed"] or s["lateral_exit"]]
    return {
        "scene": row["scene"], "geometry_seed": row["geometry_seed"], "speed_mps": row["command_speed_mps"],
        "fell": row["fell"], "final_xyz_m": row["final_xyz_m"], "steps": row["steps"],
        "course_length_m": row.get("course_length_m"), "initial_lateral_offset_m": row.get("initial_lateral_offset_m"),
        "initial_yaw_offset_deg": row.get("initial_yaw_offset_deg"), "remaining_sections": remaining,
    }


def standalone(rows):
    scenes = {}
    for name in sorted({row["scene"] for row in rows}):
        group = [row for row in rows if row["scene"] == name]
        stats = {"episodes": len(group), "passed": sum(row["success"] for row in group),
                 "falls": sum(row["fell"] for row in group)}
        if name in FLAT_SCENES:
            stats.update(high_foot_events=sum(row["high_foot_events"] for row in group),
                         peak_foot_height_m=max(row["max_foot_height_m"] for row in group))
        scenes[name] = stats
    return {"episodes": len(rows), "passed": sum(row["success"] for row in rows),
            "falls": sum(row["fell"] for row in rows), "scenes": scenes}


def mixed(rows):
    result = summarize(rows)
    virtual = [s for row in rows for s in row["segments"] if s["terrain"] in VIRTUAL_STAIRS and s["entered"]]
    result["virtual_stairs"] = {"entered": len(virtual), "high_foot_events": sum(s["high_foot_events"] for s in virtual),
                                "peak_foot_height_m": max((s["max_foot_height_m"] for s in virtual), default=None)}
    steep = [s for row in rows for s in row["segments"] if s["terrain"] == "steep_stairs" and s["entered"]]
    if steep:
        result["steep_stair_motion"] = {
            "mean_peak_foot_height_m": mean(s["max_foot_height_m"] for s in steep),
            "peak_foot_height_m": max(s["max_foot_height_m"] for s in steep),
        }
    result["by_speed"] = {}
    for speed in sorted({row["command_speed_mps"] for row in rows}):
        group = [row for row in rows if row["command_speed_mps"] == speed]
        result["by_speed"][str(speed)] = {"routes": len(group), "passed": sum(row["success"] for row in group),
                                         "falls": sum(row["fell"] for row in group)}
    return result


def geometry(row):
    return (row["geometry_seed"], row["command_speed_mps"], row["course_length_m"],
            [(section["terrain"], section["start_m"], section["end_m"]) for section in row["segments"]])


def visual_comparison(student, visual):
    if list(map(geometry, student)) != list(map(geometry, visual)):
        raise ValueError("Student and visual expert route matrices differ")
    cohort = [(s, v) for s, v in zip(student, visual, strict=True) if v["success"]]
    completed_pairs = [(s, v) for s, v in cohort if s["success"]]

    def impact_metrics(rows):
        sections = [s for row in rows for s in row["segments"] if s["terrain"] in SOLID_STAIRS]
        return {**impact_summary(sections), "routes": len(rows),
                "mean_cross_track_m": mean(row["mean_abs_cross_track_m"] for row in rows) if rows else None}

    return {"visual_all_routes": mixed(visual), "visual_success_cohort": len(cohort),
            "student_passed_on_visual_success_cohort": len(completed_pairs),
            "cohort_student_failures": [failure(s) for s, _ in cohort if not s["success"]],
            "both_completed": {"student": impact_metrics([s for s, _ in completed_pairs]),
                               "visual": impact_metrics([v for _, v in completed_pairs])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.checkpoint.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    report = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": digest,
              "export": validate_export(args.checkpoint), "suites": {}}
    total = {"episodes": 0, "passed": 0, "falls": 0}
    suites = (("standard-100", 100), ("standard-new-seeds-100", 100), ("grass-40", 40),
              ("fresh-mixed-100", 100), ("stress-40", 40))
    for suite, expected in suites:
        directory = args.output / suite
        rows = episodes(directory, "student")
        if len(rows) != expected or any(row["recovery_attempts"] for row in rows):
            raise ValueError(f"Incomplete or supervised evaluation in {suite}")
        stats = mixed(rows) if "segments" in rows[0] else standalone(rows)
        stats["failures"] = [failure(row) for row in rows if not row["success"]]
        if "routes" in stats:
            plan = json.loads((directory / "plan.json").read_text())
            if plan["checkpoint_sha256"] != digest or plan["command_profile"] != "route_velocity":
                raise ValueError(f"Unexpected checkpoint or command profile in {suite}")
            if not plan["measure_impacts"] or len({row["geometry_seed"] for row in rows}) != expected:
                raise ValueError(f"Missing contact metrics or duplicate routes in {suite}")
            stats["initial_perturbation_bounds"] = plan.get("initial_perturbation_bounds", {"lateral_m": 0., "yaw_deg": 0.})
        for config_path in directory.rglob("evaluate-config.json"):
            config = json.loads(config_path.read_text())
            if Path(config["student_checkpoint"]).resolve() != args.checkpoint.resolve() or config["experts_loaded"]:
                raise ValueError(f"Unexpected policy configuration in {config_path}")
        if suite == "stress-40":
            offsets = [row["initial_lateral_offset_m"] for row in rows]
            yaw = [row["initial_yaw_offset_deg"] for row in rows]
            bounds = stats["initial_perturbation_bounds"]
            if max(map(abs, offsets)) > bounds["lateral_m"] or max(map(abs, yaw)) > bounds["yaw_deg"]:
                raise ValueError("Unexpected initial pose perturbation")
            stats["realized_initial_perturbations"] = {"lateral_m": [min(offsets), max(offsets)],
                                                       "yaw_deg": [min(yaw), max(yaw)]}
        report["suites"][suite] = stats
        total["episodes"] += expected
        total["passed"] += stats["passed"]
        total["falls"] += stats["falls"]
    report["student_total"] = total
    visual = episodes(args.output / "fresh-mixed-visual-100", "visual")
    student = episodes(args.output / "fresh-mixed-100", "student")
    report["paired_visual_reference"] = visual_comparison(student, visual)
    diagnostic_dir = args.output / "diagnostic-97002"
    diagnostics = diagnostic_dir / "heldout-evaluation.json"
    if diagnostics.is_file():
        failed_seeds = {row["geometry_seed"] for row in student if not row["success"]}
        extended = json.loads(diagnostics.read_text())["dagger_reliability"]
        config = json.loads((diagnostic_dir / "evaluate-config.json").read_text())
        if Path(config["student_checkpoint"]).resolve() != args.checkpoint.resolve() or config["experts_loaded"]:
            raise ValueError("Unexpected policy configuration for the extended-time diagnostic")
        report["extended_time_diagnostic"] = {
            "step_limit": config["steps"],
            "failed_routes_replayed": [{**failure({**row, "command_speed_mps": config["speed"]}),
                                        "passed": row["success"]} for row in extended
                                       if row["geometry_seed"] in failed_seeds],
        }
    dump(args.output / "verification.json", report)
    print(json.dumps(total), flush=True)


if __name__ == "__main__":
    main()
