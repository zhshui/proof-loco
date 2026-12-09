"""Train a short-horizon impact predictor and export direct joint feedback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_gate import TerrainGate
from train_stair_motion import swing_correction


class ImpactFeedback(nn.Module):
    def __init__(self, base, predictor, neutral, settings, state_size: int, protect_low_lift: bool = False,
                 speed_centers=(), extra_speed: Optional[float] = None, extra_settings=()):
        super().__init__()
        self.base = base
        self.predictor = predictor
        self.state_size = state_size
        self.protect_low_lift = protect_low_lift
        self.register_buffer("neutral", neutral.detach().clone())
        self.register_buffer("settings", torch.tensor([settings], dtype=torch.float32))
        self.register_buffer("speed_centers", torch.tensor(speed_centers, dtype=torch.float32))
        self.extra_speed = extra_speed
        self.register_buffer("extra_settings", torch.tensor([extra_settings], dtype=torch.float32))

    def forward(self, depth: torch.Tensor, prop: torch.Tensor, hidden: Optional[torch.Tensor] = None):
        policy_state = torch.jit.annotate(Optional[torch.Tensor], None)
        impact_state = torch.jit.annotate(Optional[torch.Tensor], None)
        if hidden is not None:
            policy_state = hidden[..., :self.state_size].contiguous()
            impact_state = hidden[..., self.state_size:].contiguous()
        target, reliability, policy_state = self.base(depth, prop, policy_state)
        logits, impact_state = self.predictor(depth[:, None], prop[:, None], impact_state)
        risk = ((logits.sigmoid() - .43) / .35).clamp(0., 1.)
        speed = prop[:, -1, 6:8].norm(p=2, dim=-1, keepdim=True)
        standard_risk = risk
        if self.speed_centers.numel() > 0:
            distance = (speed - self.speed_centers).abs().amin(dim=-1, keepdim=True)
            standard_risk = risk * ((.045 - distance) / .015).clamp(0., 1.)
        low_lift_weight = torch.ones_like(risk)
        if self.protect_low_lift or self.extra_speed is not None:
            lift_state = policy_state[0, :, 304:352]
            low_lift = self.base.base.policy.policy.low_lift.classifier(lift_state).sigmoid()
            low_lift_weight = ((.92 - low_lift) / .20).clamp(0., 1.)
        if self.protect_low_lift:
            standard_risk = standard_risk * low_lift_weight
        protected = torch.maximum(policy_state[0, :, 352:353], policy_state[0, :, 401:402])
        actual = prop[:, -1, 9:21] + self.neutral
        delta = swing_correction(self.settings, actual, target, prop[:, -1, 21:33])
        corrected = target + standard_risk * (1. - protected) * delta
        extra_speed = self.extra_speed
        if extra_speed is not None:
            extra_band = ((.045 - (speed - extra_speed).abs()) / .015).clamp(0., 1.)
            extra_delta = swing_correction(self.extra_settings, actual, target, prop[:, -1, 21:33])
            corrected = corrected + risk * extra_band * low_lift_weight * (1. - protected) * extra_delta
        return corrected, reliability, torch.cat((policy_state, impact_state), dim=-1)


def sequences(paths):
    for path in sorted(paths):
        with np.load(path, allow_pickle=False) as data:
            depth = torch.from_numpy(data["depth"])
            proprio = torch.from_numpy(data["proprio"])
            forces = data["impact_force_n"]
            start = 0
            for length in data["episode_lengths"]:
                stop = start + int(length)
                # The next 20–120 ms is supervised with the measured normal force.
                upcoming = np.pad(forces[start:stop], (0, 6))
                window = np.lib.stride_tricks.sliding_window_view(upcoming, 7)
                labels = torch.from_numpy((window[:, 1:].max(axis=-1) >= 100.).astype(np.float32))
                for offset in range(0, len(labels) - 47, 48):
                    part = slice(start + offset, start + offset + 48)
                    yield depth[part], proprio[part], labels[offset:offset + 48]
                start = stop


def fit(model, paths, epochs):
    chunks = list(sequences(paths))
    positive = [i for i, row in enumerate(chunks) if row[2].any()]
    if not positive:
        raise ValueError("Expected labeled contact events in the training data")
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    history = []
    for epoch in range(epochs):
        total = 0.
        all_ids = torch.randperm(len(chunks))
        for group in all_ids.split(20):
            nearby = torch.randint(len(positive), (8,))
            selected = [chunks[i] for i in group] + [chunks[positive[i]] for i in nearby]
            depth, prop, label = [torch.stack(values) for values in zip(*selected)]
            logits, _ = model(depth, prop)
            loss = F.binary_cross_entropy_with_logits(logits, label, weight=1. + 4. * label)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += float(loss.detach()) * len(group)
        history.append(total / len(chunks))
        print(epoch + 1, history[-1], flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="+")
    parser.add_argument("--predictor", type=Path)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--settings", nargs=4, type=float, default=(.04, .008, .008, .004))
    parser.add_argument("--protect-low-lift", action="store_true")
    parser.add_argument("--speed-centers", nargs="+", type=float, default=())
    parser.add_argument("--extra-speed", type=float)
    parser.add_argument("--extra-settings", nargs=4, type=float)
    args = parser.parse_args()
    if (args.data is None) == (args.predictor is None):
        parser.error("Supply training data or a saved predictor")
    if (args.extra_speed is None) != (args.extra_settings is None):
        parser.error("Supply --extra-speed and --extra-settings together")
    if args.extra_speed is not None and (
        not args.speed_centers or not np.isfinite(args.extra_speed) or args.extra_speed <= 0
        or any(abs(args.extra_speed - speed) < .09 for speed in args.speed_centers)
    ):
        parser.error("The additional speed band must be positive and separate from the existing bands")
    torch.set_num_threads(2)
    torch.manual_seed(491)
    policy = torch.jit.load(str(args.base), map_location="cpu").eval()
    with torch.inference_mode():
        _, _, hidden = policy(torch.zeros(1, 2, 23, 44), torch.zeros(1, 10, 45))
    state_size = hidden.shape[-1]
    if (args.protect_low_lift or args.extra_speed is not None) and state_size != 498:
        parser.error("Low-lift protection requires the selected-expert fusion checkpoint")
    neutral = policy.base.neutral if state_size == 498 else policy.neutral
    predictor = TerrainGate()
    log = []
    if args.predictor:
        predictor.load_state_dict(torch.load(args.predictor, weights_only=True, map_location="cpu"))
    else:
        log = fit(predictor, args.data, args.epochs)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(predictor.state_dict(), args.output / "impact-predictor.pt")
    model = ImpactFeedback(policy, predictor, neutral, args.settings, state_size, args.protect_low_lift,
                           args.speed_centers, args.extra_speed, args.extra_settings or ())
    script = torch.jit.script(model.eval())
    checkpoint = args.output / "student-deployment.torchscript.pt"
    temporary = checkpoint.with_suffix(".tmp")
    script.save(str(temporary))
    temporary.replace(checkpoint)
    record = dict(base=str(args.base), data=list(map(str, args.data or [])), settings=args.settings,
                  protect_low_lift=args.protect_low_lift,
                  speed_centers=args.speed_centers,
                  extra_speed=args.extra_speed, extra_settings=args.extra_settings,
                  epochs=log, predictor=str(args.predictor) if args.predictor else None)
    (args.output / "training.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
