"""Train a direct joint-position Student on new expert and DAgger trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experts import BlindExpert, demo_manifest
from rollout import ExpertPair
from student import export_student, fit, load_student, save_student


def mirrored_sequences(data):
    """Reflect depth, proprioception, and target positions across the sagittal plane."""
    joints = torch.tensor([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
    joint_sign = torch.tensor([-1.0, 1.0, 1.0] * 4)
    body_sign = torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    for depth, proprio, target, reliable, weight in data:
        reflected = torch.cat((
            proprio[..., :9] * body_sign,
            proprio[..., 9:21].index_select(-1, joints) * joint_sign,
            proprio[..., 21:33].index_select(-1, joints) * joint_sign,
            proprio[..., 33:45].index_select(-1, joints) * joint_sign,
        ), dim=-1)
        yield depth.flip(-1), reflected, target.index_select(-1, joints) * joint_sign, reliable, weight


def load_sequences(path: Path, hard_terrain: bool):
    """Group consecutive timesteps within episodes for recurrent training."""
    keys = ("depth", "proprio", "expert_action", "visual_reliability")
    with np.load(path, allow_pickle=False) as data:
        arrays = [torch.from_numpy(data[key].astype(np.float32, copy=False)) for key in keys]
        lengths = data["episode_lengths"]
        observed = data["position_after_step"][:, 0]
        difference = data["action_conflict"]
        physical = data["physical_obstacle"]
        success = data["episode_success"]

    weights = np.ones(len(physical), dtype=np.float32)
    if hard_terrain:
        weights += physical * (1.0 + np.minimum(difference, 2.0))
        weights += physical & success
    start = 0
    for length in lengths:
        stop = start + int(length)
        episode_weights = weights[start:stop].copy()
        if hard_terrain and not success[start] and length > 150:
            # Long stalls repeat nearly identical states. Keep the approach and some stalled frames.
            advance = np.diff(observed[start:stop], prepend=observed[start])
            forward = np.convolve(advance, np.ones(31) / 31, mode="same")
            episode_weights[forward < 0.0015] *= 0.25
        episode_weights = torch.from_numpy(episode_weights)
        for offset in range(start, stop, 48):
            end = min(offset + 48, stop)
            yield (
                *(array[offset:end] for array in arrays),
                episode_weights[offset - start:end - start],
            )
        start = stop
    if start != len(physical):
        raise ValueError(f"Episode lengths do not match {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go2-root", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hard-data", nargs="+", type=Path, required=True)
    parser.add_argument("--replay", nargs="+", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=309)
    parser.add_argument("--correction-limit", type=float, default=0.21)
    parser.add_argument("--learning-rate", type=float, default=0.00035)
    parser.add_argument("--adapt-proprioception", action="store_true")
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.correction_limit, args.learning_rate) <= 0:
        parser.error("Epochs, correction limit, and learning rate must be positive")

    root = args.go2_root.resolve()
    sys.path[:0] = [str(root), *(str(root / "source" / name) for name in ("rsl_rl", "go2_rl_lab"))]
    from deploy.deploy_mujoco.utils.mujoco import load_config

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    pair = ExpertPair(
        BlindExpert(root / "model_82500.pt"), [],
        load_config(root / "deploy/deploy_mujoco/config.yaml"), demo_manifest(),
    )
    student, supervised = load_student(args.resume, pair)
    branch = student.proprioceptive_branch
    if branch is None:
        raise ValueError("Expected the Student with a proprioceptive branch")
    branch.angle_limit = args.correction_limit
    branch.requires_grad_(False)
    parameters = [{"params": [p for p in student.parameters() if p.requires_grad]}]
    if args.adapt_proprioception:
        branch.actor.network[-1].requires_grad_(True)
        parameters.append({"params": branch.actor.network[-1].parameters(), "lr": args.learning_rate * 0.2})
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    data = [sequence for path in args.hard_data for sequence in load_sequences(path, True)]
    data += [sequence for path in args.replay for sequence in load_sequences(path, False)]
    if args.mirror:
        data += list(mirrored_sequences(data))
    args.output.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["hard_data"] = [str(path) for path in args.hard_data]
    config["replay"] = [str(path) for path in args.replay]
    config["training_sequences"] = len(data)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config["training_sequences"], "training sequences", flush=True)
    history = []
    for start in range(0, args.epochs, 4):
        count = min(4, args.epochs - start)
        history.extend(fit(student, optimizer, data, count, 0.3, args.seed + start))
        (args.output / "losses.json").write_text(json.dumps(history, indent=2) + "\n")
        print(start + count, history[-1], flush=True)
        save_student(args.output / f"epoch-{start + count}.pt", student, supervised)
        export_student(args.output / f"epoch-{start + count}.torchscript.pt", student)


if __name__ == "__main__":
    main()
