"""Distill a mixed-course fusion gate from measured impacts and expert actions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from train_gate import TerrainGate
from train_low_lift import StairPrior, fit_stair_prior


class ImpactFusion(nn.Module):
    def __init__(self, policy, gate, obstacle_prior=None):
        super().__init__()
        self.policy = policy
        self.gate = gate
        self.obstacle_prior = obstacle_prior

    def forward(self, depth: torch.Tensor, proprio: torch.Tensor, hidden: Optional[torch.Tensor] = None):
        base_state = torch.jit.annotate(Optional[torch.Tensor], None)
        gate_state = torch.jit.annotate(Optional[torch.Tensor], None)
        protected_obstacle = torch.jit.annotate(Optional[torch.Tensor], None)
        if hidden is not None:
            base_state = hidden[..., :353].contiguous()
            gate_state = hidden[..., 353:401].contiguous()
            if self.obstacle_prior is not None:
                protected_obstacle = hidden[0, :, 401:402]
        target, reliability, base_state = self.policy(depth, proprio, base_state)
        logits, gate_state = self.gate(depth[:, None], proprio[:, None], gate_state)
        fraction = ((logits.sigmoid() - .10) / .80).clamp(0., 1.)
        fraction = fraction * (1. - base_state[0, :, 352:353])
        state = torch.cat((base_state, gate_state), dim=-1)
        if self.obstacle_prior is not None:
            if protected_obstacle is None:
                protected_obstacle = (self.obstacle_prior(depth) > 0).to(depth.dtype)
            fraction = fraction * (1. - protected_obstacle)
            state = torch.cat((state, protected_obstacle[None]), dim=-1)
        blind = self.policy.student.default_angles + self.policy.student.common(proprio)
        return target.lerp(blind, fraction), reliability, state


def load_episodes(paths, terrain_weights):
    for path in paths:
        rows = json.loads(path.with_name("rollout.json").read_text())
        with np.load(path, allow_pickle=False) as data:
            lengths = data["episode_lengths"]
            depth = torch.from_numpy(data["depth"])
            proprio = torch.from_numpy(data["proprio"])
            position = data["position_after_step"][:, 0]
            load = data["impact_force_n"]
        start = 0
        for length, row in zip(lengths, rows, strict=True):
            stop = start + int(length)
            indices = np.searchsorted([s["end_m"] for s in row["segments"]], position[start:stop], side="right")
            indices = indices.clip(max=len(row["segments"]) - 1)
            labels = np.array([terrain_weights.get(s["terrain"], 1.) for s in row["segments"]], dtype=np.float32)[indices]
            # Emphasize the approach to the impact, where a different swing could avoid it.
            forces = np.pad(load[start:stop], (0, 12))
            upcoming_load = np.lib.stride_tricks.sliding_window_view(forces, 13).max(axis=-1)
            weights = (1. + (upcoming_load / 100.).clip(0., 2.)).astype(np.float32)
            yield depth[start:stop], proprio[start:stop], torch.from_numpy(labels), torch.from_numpy(weights)
            start = stop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-weights", nargs=3, type=float, metavar=("GRASS", "STAIRS", "STEEP"), required=True)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--seed", type=int, default=391)
    parser.add_argument("--init-gate", type=Path)
    parser.add_argument("--obstacle-prior-data", type=Path, nargs="+")
    args = parser.parse_args()
    if args.epochs < 0 or (not args.epochs and not (args.init_gate and args.obstacle_prior_data)):
        parser.error("Zero fusion epochs requires an existing gate and obstacle prior data")
    if not all(0. <= weight <= 1. for weight in args.real_weights):
        parser.error("Blind blend weights must be in [0, 1]")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    preferences = dict(zip(("grass_stairs", "stairs", "steep_stairs"), args.real_weights, strict=True))
    policy = torch.jit.load(str(args.base), map_location="cpu").eval()
    gate = TerrainGate()
    gate.load_state_dict(policy.low_lift.state_dict())
    initial = {name: value.clone() for name, value in gate.state_dict().items()}
    if args.init_gate:
        gate.load_state_dict(torch.load(args.init_gate, map_location="cpu", weights_only=True))
    data = list(load_episodes(sorted(args.data), preferences))
    optimizer = torch.optim.AdamW(gate.parameters(), lr=.001)
    history = []
    frames = sum(len(episode[0]) for episode in data)
    for epoch in range(args.epochs):
        total_loss, frames = 0., 0
        for indices in torch.randperm(len(data)).split(6):
            batch = [data[index] for index in indices]
            depth, proprio, target, weights = [pad_sequence(values, batch_first=True) for values in zip(*batch)]
            state = None
            for start in range(0, depth.shape[1], 96):
                chunk = slice(start, start + 96)
                logits, state = gate(depth[:, chunk], proprio[:, chunk], state)
                state = state.detach()
                weights_chunk = weights[:, chunk]
                loss = F.binary_cross_entropy_with_logits(logits, target[:, chunk], reduction="none")
                loss = (loss * weights_chunk).sum() / weights_chunk.sum()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(gate.parameters(), 1.)
                optimizer.step()
                count = int((weights_chunk > 0).sum())
                frames += count
                total_loss += float(loss.detach()) * count
        history.append(total_loss / frames)
        print(epoch + 1, history[-1], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    prior = None
    prior_metrics = None
    if args.obstacle_prior_data:
        prior = StairPrior()
        prior_metrics = fit_stair_prior(prior, sorted(args.obstacle_prior_data), positive_scene="obstacle_10")
        torch.save(prior.state_dict(), args.output / "obstacle-prior.pt")
        print(json.dumps(prior_metrics), flush=True)
    torch.save(gate.state_dict(), args.output / "fusion-gate.pt")
    destination = args.output / "student-deployment.torchscript.pt"
    temporary = destination.with_suffix(".tmp")
    torch.jit.script(ImpactFusion(policy, gate, prior).eval()).save(str(temporary))
    temporary.replace(destination)
    record = {"base": str(args.base), "data": list(map(str, sorted(args.data))), "seed": args.seed,
              "real_terrain_blind_weights": preferences, "episodes": len(data), "frames": frames,
              "updated_gate_tensors": sum(not torch.equal(value, initial[name]) for name, value in gate.state_dict().items()),
              "initial_gate": str(args.init_gate) if args.init_gate else None, "epoch_loss": history,
              "obstacle_prior": prior_metrics,
              "obstacle_prior_data": list(map(str, sorted(args.obstacle_prior_data or [])))}
    (args.output / "training.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
