"""CNN-GRU student, trajectory training, and teacher-free deployment."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def flatten_terms(history: torch.Tensor) -> torch.Tensor:
    return torch.cat([
        history[:, :, :3].flatten(1), history[:, :, 3:6].flatten(1),
        history[:, :, 6:9].flatten(1), history[:, :, 9:21].flatten(1),
        history[:, :, 21:33].flatten(1), history[:, :, 33:].flatten(1),
    ], dim=-1)


class ProprioceptiveBranch(nn.Module):
    """Initialize the student's proprioceptive branch from the frozen blind policy."""

    def __init__(self, pair):
        super().__init__()
        policy = pair.blind.policy
        self.encoder = deepcopy(policy.student_moe_encoder)
        self.actor = deepcopy(policy.actor)
        self.history_norm = deepcopy(policy.actor_obs_normalizer)
        self.frame_norm = deepcopy(policy.single_obs_normalizer)
        self.register_buffer("joint_order", torch.as_tensor(pair.blind_order))
        self.register_buffer("target_order", torch.as_tensor(pair.visual_order))
        self.register_buffer("action_ratio", torch.as_tensor(pair.visual_scale / pair.blind_scale))
        self.register_buffer("command_scale", torch.tensor(pair.go2["command_scale"], dtype=torch.float32))
        self.blind_scale = float(pair.blind_scale)

    def encode(self, history: torch.Tensor) -> torch.Tensor:
        # PROOF primes its buffer on reset. The original blind export zero pads older frames.
        changed = (history[:, 1:] != history[:, :-1]).any(dim=-1)
        has_transition = changed.any(dim=-1)
        index = torch.arange(9, device=history.device)
        first_transition = torch.where(changed, index, 9).amin(dim=-1)
        starts_at_reset = (history[:, 0, 33:] == 0).all(dim=-1)
        first_valid = torch.where(starts_at_reset & has_transition, first_transition, 0)
        first_valid = torch.where(starts_at_reset & ~has_transition, 9, first_valid)
        valid = torch.arange(10, device=history.device) >= first_valid[:, None]
        frames = torch.cat((
            history[:, :, :3] * 0.25, history[:, :, 3:6], history[:, :, 6:9] * self.command_scale,
            history[:, :, 9:21].index_select(-1, self.joint_order),
            history[:, :, 21:33].index_select(-1, self.joint_order) * 0.05,
            (history[:, :, 33:] * self.action_ratio).index_select(-1, self.joint_order),
        ), dim=-1)
        stack = flatten_terms(frames * valid[:, :, None])
        latent, _ = self.encoder(self.history_norm(stack))
        return torch.cat((latent, self.frame_norm(frames[:, -1])), dim=-1)


class Student(nn.Module):
    """Predict normalized joint targets from depth and proprioception."""

    def __init__(self, default: np.ndarray, action_scale: np.ndarray, actor_features):
        super().__init__()
        self.register_buffer("default_angles", torch.as_tensor(default, dtype=torch.float32))
        self.register_buffer("action_scale", torch.as_tensor(action_scale, dtype=torch.float32))
        self.register_buffer("observation_scale", torch.tensor(
            [0.25] * 3 + [1.0] * 18 + [0.1] * 12 + [0.5] * 12
        ), persistent=False)
        self.actor_features = actor_features
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(2, 12, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 6)), nn.Flatten(),
            nn.Linear(24 * 3 * 6, 64), nn.SiLU(),
        )
        self.proprio_encoder = nn.Sequential(
            nn.Linear(450, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU()
        )
        self.recurrent = nn.GRU(128, 128, batch_first=True)
        self.actor = actor_features.make_output(self.action_scale, self.default_angles)

    def forward(
        self, depth: torch.Tensor, proprio: torch.Tensor, hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps = depth.shape[:2]
        history = proprio.reshape(batch * steps, 10, 45)
        visual = self.depth_encoder(depth.reshape(batch * steps, 2, 23, 44))
        prop_features = flatten_terms(history * self.observation_scale)
        body = self.proprio_encoder(prop_features)
        joined = torch.cat((visual, body), dim=-1).reshape(batch, steps, 128)
        features, hidden = self.recurrent(joined, hidden)
        body_features = self.actor_features(history).reshape(batch, steps, -1)
        action = self.actor(torch.cat((body_features, features), dim=-1))
        return action, hidden


class DeploymentStudent(nn.Module):
    """Single policy tick using preprocessed PROOF depth and proprioception history."""

    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(
        self, depth: torch.Tensor, proprio: torch.Tensor, hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw, hidden = self.student(depth[:, None], proprio[:, None], hidden)
        goal = self.student.default_angles + raw[:, 0] * self.student.action_scale
        return goal, hidden


class StudentRunner:
    """Keep recurrent state local to one rollout."""

    def __init__(self, path: Path):
        self.model = torch.jit.load(str(path), map_location="cpu").eval()
        self.hidden = None

    @torch.inference_mode()
    def __call__(self, depth: np.ndarray, proprio: np.ndarray):
        # The original direct Student also returned an unused diagnostic between these outputs.
        outputs = self.model(torch.from_numpy(depth), torch.from_numpy(proprio), self.hidden)
        self.hidden = outputs[-1]
        return outputs[0].numpy()


def fit_epoch(model, optimizer, data, seed):
    generator = torch.Generator().manual_seed(seed)
    total = torch.zeros(())
    batches = 0
    model.train()
    for indices in torch.randperm(len(data), generator=generator).split(12):
        rows = [data[int(index)] for index in indices]
        depth, proprio, target = [pad_sequence(items, batch_first=True) for items in zip(*rows, strict=True)]
        lengths = torch.tensor([len(row[0]) for row in rows])
        valid = torch.arange(depth.size(1)) < lengths[:, None]
        raw, _ = model(depth, proprio)
        goal = (target - model.default_angles) / model.action_scale
        error = (raw - goal).square().mean(dim=-1)
        loss = (error * valid).sum() / valid.sum()
        if not torch.isfinite(loss):
            raise RuntimeError("Student loss became non-finite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # The original unused diagnostic head contributed two zero gradients.
        # Preserve the reduction order for bitwise reproducibility of gradient clipping.
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        zero = grads[0].new_zeros(1)
        norm = nn.utils.get_total_norm([*grads, zero, zero])
        nn.utils.clip_grads_with_norm_(model.parameters(), 1.0, norm)
        optimizer.step()
        total += loss.detach()
        batches += 1
    return (total / batches).item()


def export_student(path: Path, model: Student) -> None:
    temporary = path.with_suffix(".tmp")
    torch.jit.script(DeploymentStudent(model.eval())).save(str(temporary))
    temporary.replace(path)
