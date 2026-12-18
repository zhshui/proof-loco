"""Choose one expert per route and distill its joint targets into a single Student."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn

from stair_contacts import STRONG_IMPACT_FORCE_N
from experts import BLIND_CHECKPOINT, GO2_ROOT, BlindExpert, demo_manifest, load_go2
from rollout import ExpertPair
from run_dagger import dump
from student import ProprioceptiveBranch, Student, export_student, fit_epoch


EXPERTS = ("visual", "blind")
ORDER = ("route_failed", "strong_impact", "impact_events", "peak_force_n")


class InitializedActorFeatures(nn.Module):
    """Initialize the Student's body features and sole joint head from the blind policy."""

    def __init__(self, pair):
        super().__init__()
        self.body = ProprioceptiveBranch(pair)
        self.initial_output = self.body.actor.network[-1]
        self.body.actor = self.body.actor.network[:-1]
        self.register_buffer("blind_default", torch.from_numpy(pair.blind_default[pair.visual_order]))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.body.actor(self.body.encode(history))

    @torch.no_grad()
    def make_output(self, scale, default):
        old = self.initial_output
        order = self.body.target_order
        output = nn.Linear(old.in_features + 128, 12)
        ratio = self.body.blind_scale / scale
        output.weight.zero_()
        output.weight[:, :old.in_features].copy_(old.weight[order] * ratio[:, None])
        output.bias.copy_(old.bias[order] * ratio + (self.blind_default - default) / scale)
        del self.initial_output
        return output


def make_student(args):
    manifest = demo_manifest()
    go2 = load_go2(args.go2_root)
    pair = ExpertPair(BlindExpert(BLIND_CHECKPOINT), [], go2, manifest)
    actor_features = InitializedActorFeatures(pair)
    robot = manifest["robot"]
    return Student(np.asarray(robot["defaultQpos"]), np.asarray(robot["actionScale"]),
                   actor_features=actor_features)


def episodes(folder, controller):
    rows = json.loads((folder / "episodes.json").read_text())
    return rows[controller] if isinstance(rows, dict) else rows


def validate_export(path):
    model = torch.jit.load(str(path), map_location="cpu").eval()
    if model._c._method_names() != ["forward"]:
        raise ValueError("Expected a single forward-only policy")
    with torch.inference_mode():
        for batch in (1, 4):
            depth = torch.zeros(batch, 2, 23, 44)
            body = torch.zeros(batch, 10, 45)
            state = None
            for _ in range(3):
                joints, state = model(depth, body, state)
                if joints.shape != (batch, 12) or state.shape != (1, batch, 128):
                    raise ValueError("Unexpected policy output shape")
                if not all(torch.isfinite(tensor).all() for tensor in (joints, state)):
                    raise ValueError("Nonfinite policy output")
    return {"methods": ["forward"], "validated_batch_sizes": [1, 4],
            "joint_targets": 12, "recurrent_state": [int(state.shape[0]), "batch", int(state.shape[-1])]}


def geometry(row):
    return (row["geometry_seed"], row["command_speed_mps"], row["course_length_m"],
            [(section["terrain"], section["start_m"], section["end_m"]) for section in row["segments"]])


def route_score(row):
    if "impact_events" not in row:
        raise ValueError("Route is missing measured impacts")
    peak = row.get("max_impact_force_n")
    if peak is None:  # Archived demonstrations store peaks per obstacle.
        peak = max(section["max_impact_force_n"] for section in row["segments"])
    return (not row["success"] or row["fell"] or bool(row.get("recovery_attempts", 0)),
            peak >= STRONG_IMPACT_FORCE_N, row["impact_events"], peak)


def read_plan(folder):
    plan = json.loads((folder / "plan.json").read_text())
    if not plan["measure_impacts"] or plan["command_profile"] != "route_velocity":
        raise ValueError(f"Expected measured impacts and route velocity in {folder}")
    return {
        "layout": plan.get("mixed_virtual", "stairs"),
        "matrix": plan["batches_speed_seed_replicas"],
        "spawn": plan.get("initial_perturbation_bounds", {"lateral_m": 0., "yaw_deg": 0.}),
    }


def select_routes(root):
    # Earlier collections used a separate evaluation directory for each expert.
    folders = {name: root if (root / "plan.json").exists() else root / name for name in EXPERTS}
    reference = read_plan(folders["visual"])
    visual, blind = (episodes(folders[name], name) for name in EXPERTS)
    if read_plan(folders["blind"]) != reference or list(map(geometry, visual)) != list(map(geometry, blind)):
        raise ValueError(f"Expert route matrices differ in {root}")
    expected = [(seed + i, speed) for speed, seed, replicas in reference["matrix"] for i in range(replicas)]
    if [(row["geometry_seed"], row["command_speed_mps"]) for row in visual] != expected:
        raise ValueError(f"Expert routes are incomplete or out of order in {root}")
    choices = {}
    records = []
    for pair in zip(visual, blind, strict=True):
        key = pair[0]["geometry_seed"], pair[0]["command_speed_mps"]
        if key in choices:
            raise ValueError(f"Duplicate route {key} in {root}")
        scores = {name: route_score(row) for name, row in zip(EXPERTS, pair, strict=True)}
        winner = min(EXPERTS, key=scores.__getitem__)
        choices[key] = None if scores[winner][0] else winner
        records.append({"geometry_seed": key[0], "speed_mps": key[1], "selected": choices[key],
                        "scores": {name: dict(zip(ORDER, score, strict=True)) for name, score in scores.items()}})
    return choices, records, reference, folders


def training_sequences(folder, controller, choices, plan, length, *, student_rollout=False):
    seen = set()
    for speed, seed, replicas in plan["matrix"]:
        batch = folder / controller / f"{speed}-{seed}"
        rows = json.loads((batch / "rollout.json").read_text())
        if [row["geometry_seed"] for row in rows] != list(range(seed, seed + replicas)):
            raise ValueError(f"Unexpected route order in {batch}")
        if not student_rollout and not any(choices[row["geometry_seed"], speed] == controller for row in rows):
            continue
        with np.load(batch / "trajectories.npz", allow_pickle=False) as archive:
            lengths = archive["episode_lengths"]
            depth, proprio, visual, blind = arrays = tuple(torch.from_numpy(archive[name]) for name in
                ("depth", "proprio", "visual_action", "blind_action"))
        frame_count = int(lengths.sum())
        if any(len(array) != frame_count for array in arrays):
            raise ValueError(f"Unexpected trajectory length in {batch}")
        start = 0
        for row, n in zip(rows, lengths, strict=True):
            key = row["geometry_seed"], speed
            teacher = choices[key]
            if teacher is not None and (student_rollout or teacher == controller):
                if (not student_rollout and route_score(row)[0]) or n != row["steps"]:
                    raise ValueError(f"Selected route {key} has an invalid trajectory in {batch}")
                seen.add(key)
                target = visual if teacher == "visual" else blind
                for offset in range(start, start + n, length):
                    sl = slice(offset, min(offset + length, start + n))
                    yield depth[sl], proprio[sl], target[sl]
            start += n
    if seen != {key for key, winner in choices.items() if winner is not None and (student_rollout or winner == controller)}:
        raise ValueError(f"Missing selected {controller} trajectories in {folder}")


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = make_student(args)
    if args.initialize:
        weights = torch.load(args.initialize, map_location="cpu", weights_only=True)["model"]
        # The previous direct Student stored an unused auxiliary head.
        for key in ("reliability_head.weight", "reliability_head.bias"):
            weights.pop(key, None)
        model.load_state_dict(weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    exports = args.output
    data, selected = [], []
    for index, collection in enumerate(args.data):
        choices, records, plan, folders = select_routes(collection)
        for name in EXPERTS:
            data.extend(training_sequences(folders[name], name, choices, plan, args.sequence_length))
        if args.student_rollouts and (rollouts := args.student_rollouts[index]) != "-":
            path = Path(rollouts)
            if read_plan(path) != plan:
                raise ValueError(f"Student and expert routes differ in {path}")
            data.extend(training_sequences(path, "student", choices, plan, args.sequence_length,
                                           student_rollout=True))
        selected.append({"collection": str(collection.resolve()), "layout": plan["layout"], "routes": records})
    if not data:
        raise ValueError("No completed expert trajectories to train on")
    exports.mkdir(parents=True, exist_ok=False)
    dump(exports / "demonstrations.json", {"order": ORDER, "collections": selected})
    counts = Counter(row["selected"] or "neither" for group in selected for row in group["routes"])
    frames = sum(len(row[0]) for row in data)
    print(json.dumps({"selected_routes": counts, "frames": frames}), flush=True)
    history = []
    for epoch in range(args.epochs):
        history.append(fit_epoch(model, optimizer, data, args.seed + epoch))
        print(json.dumps({"epoch": epoch + 1, "action_mse": history[-1]}), flush=True)
    temporary = exports / "student.tmp"
    torch.save({"model": model.state_dict()}, temporary)
    temporary.replace(exports / "student.pt")
    checkpoint = exports / "student-deployment.torchscript.pt"
    export_student(checkpoint, model)
    dump(exports / "training.json", {"selected_routes": counts, "frames": frames, "action_mse": history,
                                   "sequence_length": args.sequence_length, "seed": args.seed,
                                   "learning_rate": args.learning_rate, "student_rollouts": args.student_rollouts,
                                   "initialize": str(args.initialize) if args.initialize else None,
                                   "blind_checkpoint": str(BLIND_CHECKPOINT),
                                   "export": validate_export(checkpoint)})


def compare(args):
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    candidate_plan = read_plan(args.student)
    if json.loads((args.student / "plan.json").read_text())["checkpoint_sha256"] != digest:
        raise ValueError("Student evaluation checkpoint does not match")
    student = episodes(args.student, "student")
    expected = [(seed + i, speed) for speed, seed, replicas in candidate_plan["matrix"] for i in range(replicas)]
    if not student or [(row["geometry_seed"], row["command_speed_mps"]) for row in student] != expected:
        raise ValueError("Student route matrix is incomplete")
    result = {}
    for label, folder, controller in (("visual", args.visual, "visual"), ("blind", args.blind, "blind")):
        if folder is None:
            continue
        reference = episodes(folder, controller)
        if candidate_plan != read_plan(folder) or list(map(geometry, student)) != list(map(geometry, reference)):
            raise ValueError(f"Evaluation route matrices differ for {label}")
        paired = [(a, b) for a, b in zip(student, reference, strict=True)
                  if not route_score(a)[0] and not route_score(b)[0]]
        result[label] = {
            "reference_passed": sum(not route_score(row)[0] for row in reference),
            "reference_falls": sum(row["fell"] for row in reference),
            "both_passed": len(paired),
            "student_ranked_higher": sum(route_score(a) < route_score(b) for a, b in paired),
            "reference_ranked_higher": sum(route_score(b) < route_score(a) for a, b in paired),
        }
        if paired:
            for role, rows in zip(("student", label), zip(*paired, strict=True), strict=True):
                scores = [route_score(row) for row in rows]
                result[label][role] = {"routes_with_strong_impact": sum(score[1] for score in scores),
                                       "impact_events": sum(score[2] for score in scores),
                                       "mean_route_peak_force_n": mean(score[3] for score in scores)}
    report = {"order": ORDER, "checkpoint_sha256": digest, "routes": len(student),
              "strong_impact_threshold_n": STRONG_IMPACT_FORCE_N,
              "student_passed": sum(not route_score(row)[0] for row in student),
              "student_falls": sum(row["fell"] for row in student), "comparisons": result}
    dump(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train")
    training.add_argument("--data", nargs="+", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--epochs", type=int, default=12)
    training.add_argument("--sequence-length", type=int, default=64)
    training.add_argument("--threads", type=int, default=2)
    training.add_argument("--learning-rate", type=float, default=1e-4)
    training.add_argument("--seed", type=int, default=617)
    training.add_argument("--initialize", type=Path)
    training.add_argument("--go2-root", type=Path, default=GO2_ROOT)
    training.add_argument("--student-rollouts", nargs="+",
                          help="One student collection per --data entry. Use '-' to skip an entry.")
    evaluation = modes.add_parser("compare")
    for name in ("student", "checkpoint", "output"):
        evaluation.add_argument(f"--{name}", type=Path, required=True)
    for name in EXPERTS:
        evaluation.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.mode == "train":
        if min(args.epochs, args.sequence_length, args.threads) < 1 or not 0. < args.learning_rate <= 1.:
            parser.error("Training counts must be positive and learning rate must be in (0, 1]")
        if args.student_rollouts and len(args.student_rollouts) != len(args.data):
            parser.error("Supply one --student-rollouts entry per expert collection")
        train(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
