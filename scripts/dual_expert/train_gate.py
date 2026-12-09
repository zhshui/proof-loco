"""Learn direct joint-output fusion of two fine-tuned Student branches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experts import BlindExpert, demo_manifest
from rollout import ExpertPair
from student import load_student


class TerrainGate(nn.Module):
    """Predict whether the continuous-obstacle action head should be active."""

    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(nn.Linear(154, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(45, 32), nn.SiLU())
        self.memory = nn.GRU(64, 48, batch_first=True)
        self.classifier = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))

    def encode(self, depth: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        shape = depth.shape
        spatial = F.adaptive_avg_pool2d(depth.reshape(-1, 2, 23, 44), (7, 11)).flatten(1)
        body = proprio.reshape(-1, 10, 45)[:, -1]
        body = torch.cat((body[:, :21], body[:, 21:33] * .1, body[:, 33:] * .3), dim=-1)
        return torch.cat((self.image(spatial), self.body(body)), dim=-1).reshape(shape[0], shape[1], 64)

    def forward(self, depth: torch.Tensor, proprio: torch.Tensor, hidden: Optional[torch.Tensor] = None):
        feature, hidden = self.memory(self.encode(depth, proprio), hidden)
        return self.classifier(feature).squeeze(-1), hidden


class FusedStudent(nn.Module):
    """Use shared proprioceptive weights and select a learned joint correction."""

    def __init__(self, primary, obstacle, gate):
        super().__init__()
        self.common = primary.proprioceptive_branch
        self.action_limit = self.common.angle_limit
        self.register_buffer('default_angles', primary.default_angles.detach().clone())
        self.register_buffer('action_scale', primary.action_scale.detach().clone())
        self.primary = primary
        self.obstacle = obstacle
        self.primary.proprioceptive_branch = None
        self.obstacle.proprioceptive_branch = None
        self.gate = gate

    def forward(self, depth: torch.Tensor, proprio: torch.Tensor, hidden: Optional[torch.Tensor] = None):
        h_primary = torch.jit.annotate(Optional[torch.Tensor], None)
        h_obstacle = torch.jit.annotate(Optional[torch.Tensor], None)
        h_gate = torch.jit.annotate(Optional[torch.Tensor], None)
        if hidden is not None:
            h_primary, h_obstacle, h_gate = hidden.split([128, 128, 48], dim=-1)
            h_primary, h_obstacle, h_gate = h_primary.contiguous(), h_obstacle.contiguous(), h_gate.contiguous()
        primary, primary_logit, h_primary = self.primary(depth[:, None], proprio[:, None], h_primary)
        obstacle, obstacle_logit, h_obstacle = self.obstacle(depth[:, None], proprio[:, None], h_obstacle)
        gate_logit, h_gate = self.gate(depth[:, None], proprio[:, None], h_gate)
        primary_action = primary[:, 0].tanh() * primary_logit[:, 0, None].sigmoid()
        obstacle_action = obstacle[:, 0].tanh() * obstacle_logit[:, 0, None].sigmoid()
        use_obstacle = (gate_logit[:, 0] >= 0).unsqueeze(-1)
        residual = torch.where(use_obstacle, obstacle_action, primary_action) * self.action_limit
        action = (self.common(proprio) + residual) / self.action_scale
        target = self.default_angles + action * self.action_scale
        return target, primary_logit[:, 0].sigmoid(), torch.cat((h_primary, h_obstacle, h_gate), dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go2-root", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--obstacle", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--router-weights", type=Path)
    args = parser.parse_args()
    go2 = args.go2_root.resolve()
    sys.path[:0] = [str(go2), str(go2 / "source/rsl_rl"), str(go2 / "source/go2_rl_lab")]
    from deploy.deploy_mujoco.utils.mujoco import load_config

    torch.manual_seed(168)
    torch.set_num_threads(2)
    episodes = []
    for path in sorted(args.data):
        scenes = json.loads(path.with_name("rollout.json").read_text())
        with np.load(path, allow_pickle=False) as data:
            lengths = data["episode_lengths"]
            depth = data["depth"]
            proprio = data["proprio"].astype(np.float32, copy=False)
            start = 0
            for length, scene in zip(lengths, scenes, strict=True):
                step = slice(start, start + int(length))
                episodes.append((
                    torch.from_numpy(depth[step]),
                    torch.from_numpy(proprio[step]),
                    float(scene["scene"] == "obstacle_10"),
                ))
                start += int(length)
    gate = TerrainGate()
    if args.router_weights is not None:
        gate.load_state_dict(torch.load(args.router_weights, map_location="cpu", weights_only=True))
    optimizer = torch.optim.AdamW(gate.parameters(), lr=0.001)
    for epoch in range(0 if args.router_weights is not None else 24):
        accurate = 0
        count = 0
        total_loss = 0.
        for group in torch.randperm(len(episodes)).split(12):
            selected = [episodes[k] for k in group.tolist()]
            depth, prop = [pad_sequence([row[k] for row in selected], batch_first=True)
                           for k in range(2)]
            target = torch.tensor([row[2] for row in selected])[:, None]
            lengths = torch.tensor([len(row[0]) for row in selected])
            mask = torch.arange(depth.shape[1])[None] < lengths[:, None]
            state = None
            for start in range(0, depth.shape[1], 96):
                section = slice(start, start + 96)
                logits, state = gate(depth[:, section], prop[:, section], state)
                state = state.detach()
                valid = mask[:, section]
                output_label = target.expand_as(logits)
                weight = torch.ones_like(logits)
                if start == 0:
                    weight[:, :48] = 2.
                loss = (F.binary_cross_entropy_with_logits(logits, output_label, reduction='none') *
                        weight)[valid].mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(gate.parameters(), 1.)
                optimizer.step()
                n = int(valid.sum())
                count += n
                accurate += int(((logits > 0) == (output_label > 0.5))[valid].sum())
                total_loss += loss.item() * n
        if (epoch + 1) % 4 == 0:
            print(epoch + 1, total_loss / count, accurate / count, flush=True)
    pair = ExpertPair(BlindExpert(go2/'model_82500.pt'), [],
                      load_config(go2/'deploy/deploy_mujoco/config.yaml'), demo_manifest())
    primary, _ = load_student(args.primary, pair)
    obstacle, _ = load_student(args.obstacle, pair)
    if primary.proprioceptive_branch is None or obstacle.proprioceptive_branch is None:
        raise ValueError("Both Student heads require a shared proprioceptive branch")
    common = primary.proprioceptive_branch.state_dict()
    other = obstacle.proprioceptive_branch.state_dict()
    if (
        primary.proprioceptive_branch.angle_limit != obstacle.proprioceptive_branch.angle_limit
        or not torch.equal(primary.default_angles, obstacle.default_angles)
        or not torch.equal(primary.action_scale, obstacle.action_scale)
        or common.keys() != other.keys()
        or any(not torch.equal(value, other[key]) for key, value in common.items())
    ):
        raise ValueError("Student heads must share proprioceptive weights and action normalization")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(gate.state_dict(), args.output / "terrain-gate.pt")
    fused = FusedStudent(primary, obstacle, gate).eval()
    destination = args.output / "student-deployment.torchscript.pt"
    temporary = destination.with_suffix(".tmp")
    torch.jit.script(fused).save(str(temporary))
    temporary.replace(destination)


if __name__ == '__main__':
    main()
