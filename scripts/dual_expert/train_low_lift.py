"""Train the Student to suppress visual joint corrections on non-solid terrain."""

from __future__ import annotations

import argparse
import hashlib
from itertools import cycle
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from train_gate import TerrainGate


class StairPrior(nn.Module):
    """Recognize a start on steep stairs from the first camera observation."""

    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(77, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(depth[:, :1], (7, 11)).flatten(1)
        return self.classifier(pooled)


class LowLiftStudent(nn.Module):
    def __init__(self, student, stair_prior=None):
        super().__init__()
        self.student = student
        self.low_lift = TerrainGate()
        self.stair_prior = stair_prior

    def forward(self, depth: torch.Tensor, proprio: torch.Tensor, hidden: Optional[torch.Tensor] = None):
        student_state = torch.jit.annotate(Optional[torch.Tensor], None)
        lift_state = torch.jit.annotate(Optional[torch.Tensor], None)
        protected = torch.jit.annotate(Optional[torch.Tensor], None)
        if hidden is not None:
            student_state = hidden[..., :304]
            lift_state = hidden[..., 304:352]
            if self.stair_prior is not None:
                protected = hidden[0, :, 352:353]
            student_state = student_state.contiguous()
            lift_state = lift_state.contiguous()
        target, reliability, student_state = self.student(depth, proprio, student_state)
        lift_logits, lift_state = self.low_lift(depth[:, None], proprio[:, None], lift_state)
        blind = self.student.default_angles + self.student.common(proprio)
        weight = torch.clamp((lift_logits.sigmoid() - 0.15) / 0.70, 0., 1.)
        state = torch.cat((student_state, lift_state), dim=-1)
        if self.stair_prior is not None:
            if protected is None:
                protected = (self.stair_prior(depth) > 0).to(depth.dtype)
            weight = weight * (1. - protected)
            state = torch.cat((state, protected[None]), dim=-1)
        return target.lerp(blind, weight), reliability, state


def fit_stair_prior(prior, paths, positive_scene="stairs_10"):
    depth = []
    labels = []
    for path in paths:
        rows = json.loads(path.with_name("rollout.json").read_text())
        with np.load(path, allow_pickle=False) as data:
            lengths = data["episode_lengths"]
            depth.append(torch.from_numpy(data["depth"][np.r_[0, lengths.cumsum()[:-1]]]))
        labels.extend(row["scene"] == positive_scene for row in rows)
    images = torch.cat(depth)
    target = torch.tensor(labels, dtype=torch.float32)
    positive = target == 1
    if not positive.any() or positive.all():
        raise ValueError(f"The terrain prior requires {positive_scene} and other terrain examples")
    counts = torch.where(positive, positive.sum(), (~positive).sum())
    weights = len(target) / (2 * counts)
    optimizer = torch.optim.AdamW(prior.parameters(), lr=0.005)
    for _ in range(180):
        jitter = torch.randn(len(images), 1, 1, 1) * 0.02
        logits = prior((images + jitter).clamp(0, 1))[:, 0]
        loss = F.binary_cross_entropy_with_logits(logits, target, weight=weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        correct = (prior(images)[:, 0] > 0) == positive
        positive_count = "steep_stair_examples" if positive_scene == "stairs_10" else "obstacle_examples"
        return {"epochs": 180, "examples": len(target), positive_count: int(positive.sum()),
                "correct": int(correct.sum()), "loss": float(loss.detach())}


@torch.no_grad()
def load_episodes(paths, student):
    """Cache the frozen Student action and the dual-expert action on each visited state."""
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            lengths = data["episode_lengths"]
            arrays = [torch.from_numpy(data[key]) for key in (
                "depth", "proprio", "blind_action", "physical_obstacle", "foot_height",
            )]
        start = 0
        for length in lengths:
            end = start + int(length)
            depth, prop, blind, physical, feet = [array[start:end] for array in arrays]
            start = end
            low_lift = not bool(physical[0])
            visual, visual_logit, _ = student.primary(depth[None], prop[None])
            obstacle, obstacle_logit, _ = student.obstacle(depth[None], prop[None])
            terrain_logit, _ = student.gate(depth[None], prop[None])
            residual = torch.where(
                (terrain_logit[0] >= 0).unsqueeze(-1),
                obstacle[0].tanh() * obstacle_logit[0, :, None].sigmoid(),
                visual[0].tanh() * visual_logit[0, :, None].sigmoid(),
            ) * student.action_limit
            fused = student.default_angles + student.common(prop) + residual
            # An error in fusion matters most when the two actions differ.
            action_weight = (fused - blind).square().mean(dim=-1) / 0.01
            sample_weight = torch.ones(len(depth))
            if low_lift:
                sample_weight += (feet.amax(dim=-1) > 0.12).float()
            else:
                sample_weight[:70] = 2.
            yield depth, prop, sample_weight, action_weight, low_lift
        if start != len(arrays[0]):
            raise ValueError(f"Episode lengths do not match {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=231)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--stair-prior", action="store_true",
                        help="Learn a reset-depth prior that preserves the original steep-stair gait")
    args = parser.parse_args()
    if args.epochs < 0 or (args.epochs == 0 and (not args.init or not args.stair_prior)):
        parser.error("Zero fusion epochs requires --init and --stair-prior")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    student = torch.jit.load(str(args.base), map_location="cpu").eval()
    prior = StairPrior() if args.stair_prior else None
    model = LowLiftStudent(student, prior)
    gate = model.low_lift
    if args.init:
        gate.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    initial = {key: value.clone() for key, value in gate.state_dict().items()}
    episodes = list(load_episodes(sorted(args.data), student)) if args.epochs else []
    low = [episode for episode in episodes if episode[-1]]
    physical = [episode for episode in episodes if not episode[-1]]
    if args.epochs and (not low or not physical):
        raise ValueError("Training requires both non-solid and physical courses")
    args.output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=0.001)
    history = []
    for epoch in range(1, args.epochs + 1):
        low_batches = torch.randperm(len(low)).split(6)
        physical_batches = torch.randperm(len(physical)).split(6)
        pairs = zip(cycle(low_batches), cycle(physical_batches))
        total_loss = 0.
        correct = torch.zeros(2)
        counts = torch.zeros(2)
        for _ in range(max(len(low_batches), len(physical_batches))):
            low_ids, physical_ids = next(pairs)
            batch = [low[index] for index in low_ids] + [physical[index] for index in physical_ids]
            depth, prop, sample_weight, action_weight = [
                pad_sequence([row[k] for row in batch], batch_first=True) for k in range(4)
            ]
            labels = torch.tensor([row[-1] for row in batch])[:, None]
            lengths = torch.tensor([len(row[0]) for row in batch])
            mask = torch.arange(depth.shape[1])[None] < lengths[:, None]
            hidden = None
            for start in range(0, depth.shape[1], 96):
                section = slice(start, start + 96)
                logits, hidden = gate(depth[:, section], prop[:, section], hidden)
                hidden = hidden.detach()
                valid = mask[:, section]
                target = labels.expand_as(logits)
                gate_loss = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
                joint_loss = (logits.sigmoid() - target.float()).square() * action_weight[:, section]
                loss = ((gate_loss + joint_loss) * sample_weight[:, section])[valid].mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(gate.parameters(), 1.)
                optimizer.step()
                count = int(valid.sum())
                total_loss += loss.item() * count
                matches = ((logits.detach() > 0) == target) & valid
                correct += torch.stack((matches[target].sum(), matches[~target].sum()))
                counts += torch.stack((valid[target].sum(), valid[~target].sum()))
        entry = {"epoch": epoch, "loss": total_loss / float(counts.sum()),
                 "accuracy_non_solid_physical": (correct / counts).tolist()}
        history.append(entry)
        print(json.dumps(entry), flush=True)

    stair_metrics = None
    if prior is not None:
        stair_metrics = fit_stair_prior(prior, sorted(args.data))
        torch.save(prior.state_dict(), args.output / "stair-prior.pt")
        print(json.dumps(stair_metrics), flush=True)
    torch.save(gate.state_dict(), args.output / "low-lift-gate.pt")
    destination = args.output / "student-deployment.torchscript.pt"
    temporary = destination.with_suffix(".tmp")
    torch.jit.script(model.eval()).save(str(temporary))
    temporary.replace(destination)
    with args.base.open("rb") as checkpoint:
        base_hash = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    record = {
        "base": str(args.base), "base_sha256": base_hash,
        "data": [str(path) for path in sorted(args.data)], "init": str(args.init) if args.init else None,
        "seed": args.seed, "non_solid_episodes": len(low), "physical_episodes": len(physical),
        "updated_gate_tensors": sum(not torch.equal(value, initial[key]) for key, value in gate.state_dict().items()),
        "stair_prior": stair_metrics,
        "epochs": history,
    }
    (args.output / "training.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
