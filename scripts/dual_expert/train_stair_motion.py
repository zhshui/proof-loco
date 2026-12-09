"""Fit a steep-stair detector and optimize joint targets against simulated impacts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from train_gate import TerrainGate


def swing_correction(parameters, joints, target, velocity):
    damping, front, rear, retract = parameters.unbind(dim=-1)
    joints = joints.reshape(-1, 4, 3)
    target = target.reshape(-1, 4, 3)
    velocity = velocity.reshape(-1, 4, 3)
    thigh, calf = joints[..., 1], joints[..., 2]
    joint_error = target - joints
    forward_velocity = -.213 * ((thigh.cos() + (thigh + calf).cos()) * velocity[..., 1]
                                 + (thigh + calf).cos() * velocity[..., 2])
    swing_weight = ((forward_velocity + .1) / .65).clamp(0., 1.)
    thigh, calf = target[..., 1], target[..., 2]
    jxt = -.213 * (thigh.cos() + (thigh + calf).cos())
    jxc = -.213 * (thigh + calf).cos()
    jzt = .213 * (thigh.sin() + (thigh + calf).sin())
    jzc = .213 * (thigh + calf).sin()
    denominator = (jxt * jzc - jxc * jzt).clamp_min(.018)
    dx = -retract[:, None] * swing_weight
    dz = torch.stack((front, front, rear, rear), dim=-1) * swing_weight
    thigh_delta = ((jzc * dx - jxc * dz) / denominator).clamp(-.20, .20)
    calf_delta = ((jxt * dz - jzt * dx) / denominator).clamp(-.24, .24)
    delta = torch.stack((torch.zeros_like(thigh_delta), thigh_delta, calf_delta), dim=-1)
    return (delta - damping[:, None, None] * joint_error).flatten(1)



class StairMotion(nn.Module):
    def __init__(self, policy, gate, parameters, swing=False, speed_centers=()):
        super().__init__()
        self.policy = policy
        self.gate = gate
        self.swing = swing
        self.register_buffer("speed_centers", torch.as_tensor(speed_centers, dtype=torch.float32))
        self.register_buffer("parameters_fit", torch.as_tensor(parameters, dtype=torch.float32).reshape(-1, 4 if swing else 3))
        self.register_buffer("neutral", policy.policy.student.default_angles.detach().clone())
        self.register_buffer("flex_pattern", torch.tensor([0., .5, -1.] * 4))

    def forward(self, depth: torch.Tensor, proprio: torch.Tensor, hidden: Optional[torch.Tensor] = None):
        state = torch.jit.annotate(Optional[torch.Tensor], None)
        gate_state = torch.jit.annotate(Optional[torch.Tensor], None)
        if hidden is not None:
            state = hidden[..., :402].contiguous()
            gate_state = hidden[..., 402:].contiguous()
        target, reliability, state = self.policy(depth, proprio, state)
        weight = torch.ones_like(target[:, :1])
        if self.gate is not None:
            logits, gate_state = self.gate(depth[:, None], proprio[:, None], gate_state)
            weight = ((logits.sigmoid() - .25) / .60).clamp(0., 1.)
            state_out = torch.cat((state, gate_state), dim=-1)
        else:
            state_out = state
        protect = torch.maximum(state[0, :, 352:353], state[0, :, 401:402])
        weight = weight * (1. - protect)
        if self.speed_centers.numel() > 0:
            commanded_speed = proprio[:, -1, 6:8].norm(p=2, dim=-1, keepdim=True)
            speed_distance = (commanded_speed - self.speed_centers).abs().amin(dim=-1, keepdim=True)
            weight = weight * ((.045 - speed_distance) / .015).clamp(0., 1.)
        actual = proprio[:, -1, 9:21] + self.neutral
        if self.swing:
            correction = swing_correction(self.parameters_fit, actual, target, proprio[:, -1, 21:33])
        else:
            compliance, front, rear = self.parameters_fit.unbind(dim=-1)
            flex = torch.stack((front, front, rear, rear), dim=-1).repeat_interleave(3, dim=-1)
            correction = (actual - target) * compliance[:, None] + flex * self.flex_pattern
        return target + weight * correction, reliability, state_out



def load_detector_data(paths):
    for path in sorted(paths):
        rows = json.loads(path.with_name("rollout.json").read_text())
        with np.load(path, allow_pickle=False) as data:
            lengths = data["episode_lengths"]
            pos = data["position_after_step"][:, 0]
            depth = torch.from_numpy(data["depth"])
            prop = torch.from_numpy(data["proprio"])
        start = 0
        for length, row in zip(lengths, rows, strict=True):
            end = start + int(length)
            labels = np.zeros(length, dtype=np.float32)
            for section in row.get("segments", ()):
                if section["terrain"] == "steep_stairs":
                    # Train throughout the climb and descent, beginning at the approach.
                    labels[(pos[start:end] >= section["start_m"] + .35)
                           & (pos[start:end] <= section["end_m"] + .06)] = 1.
            yield depth[start:end], prop[start:end], torch.from_numpy(labels)
            start = end


def fit_gate(gate, paths, epochs):
    episodes = list(load_detector_data(paths))
    optimizer = torch.optim.AdamW(gate.parameters(), lr=.0007)
    log = []
    for epoch in range(epochs):
        misses, false_alarms, positives, negatives = 0, 0, 0, 0
        for batch in torch.randperm(len(episodes)).split(6):
            selected = [episodes[i] for i in batch]
            depth, prop = [pad_sequence([row[k] for row in selected], batch_first=True) for k in range(2)]
            labels = pad_sequence([row[2] for row in selected], batch_first=True, padding_value=-1.)
            state = None
            for start in range(0, depth.shape[1], 96):
                chunk = slice(start, start + 96)
                logits, state = gate(depth[:, chunk], prop[:, chunk], state)
                state = state.detach()
                valid = labels[:, chunk] >= 0.
                truth = labels[:, chunk][valid]
                prediction = logits[valid]
                weight = 1. + 2.5 * truth
                loss = F.binary_cross_entropy_with_logits(prediction, truth, weight=weight)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(gate.parameters(), 1.)
                optimizer.step()
                positive = truth > .5
                predicted = prediction > 0.
                positives += int(positive.sum())
                negatives += int((~positive).sum())
                misses += int((positive & ~predicted).sum())
                false_alarms += int((~positive & predicted).sum())
        report = dict(epoch=epoch + 1, missed=misses / max(positives, 1),
                      false_alarm=false_alarms / max(negatives, 1))
        log.append(report)
        print(json.dumps(report), flush=True)
    return log


def run_search(args, policy):
    from dataclasses import replace

    from experts import demo_manifest
    from isaac_scene import IsaacGo2, simulation_cfg
    from rollout import ExpertPair, rollout
    from scenes import make_mixed_scene
    from student import StudentRunner

    go2_root = args.go2_root.resolve()
    sys.path[:0] = [str(go2_root), str(go2_root / "source/go2_rl_lab"), str(go2_root / "source/rsl_rl")]
    os.environ["GO2_USD_PATH"] = str(args.go2_usd.resolve())
    from deploy.deploy_mujoco.utils.mujoco import load_config
    from isaaclab.app import launch_simulation

    configurations = json.loads(args.configurations.read_text())
    selected = []
    for seed in range(args.seed, args.seed + 100):
        source = make_mixed_scene(seed)
        index = next((i for i, section in enumerate(source.segments) if section.name == "steep_stairs"), None)
        if index is None:
            continue
        first = max(0, index - 1) if args.predecessor else index
        offset = source.segments[first].start
        sections = []
        for section in source.segments[first:index + 1]:
            boxes = tuple(replace(box, center=(box.center[0] - offset, *box.center[1:])) for box in section.boxes)
            sections.append(replace(section, start=section.start - offset, end=section.end - offset, boxes=boxes))
        selected.append(replace(source, boxes=tuple(b for s in sections for b in s.boxes),
                                course_end=sections[-1].end, segments=tuple(sections)))
        if len(selected) == args.replicas:
            break
    courses = selected * len(configurations)
    candidate_parameters = [parameters for parameters in configurations for _ in selected]
    manifest = demo_manifest()
    go2 = load_config(go2_root / "deploy/deploy_mujoco/config.yaml")
    pair = ExpertPair(None, [], go2, manifest, len(courses))
    gate = None
    if args.gate:
        gate = TerrainGate()
        gate.load_state_dict(torch.load(args.gate, weights_only=True))
    runner = StudentRunner(StairMotion(policy, gate, candidate_parameters, args.swing), exported=True)
    cfg = simulation_cfg("cpu")
    with launch_simulation(cfg, {"visualizer": [], "device": "cpu"}):
        env = IsaacGo2(cfg, courses, manifest["robot"]["actionJointNames"], env_spacing=9., measure_impacts=True)
        steps = 800 if args.predecessor else 460
        rows, _ = rollout(env, courses, manifest["camera"], pair, mode="student", steps=steps,
                          speed=args.speed, seed=args.seed, student=runner, route_velocity=True)
    for config, row in zip(candidate_parameters, rows, strict=True):
        row["stair_parameters"] = config
        row["command_speed_mps"] = args.speed
    (args.output / "search.json").write_text(json.dumps(rows, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--swing", action="store_true")
    mode = parser.add_subparsers(dest="mode", required=True)
    search = mode.add_parser("search")
    search.add_argument("--go2-root", required=True, type=Path)
    search.add_argument("--go2-usd", required=True, type=Path)
    search.add_argument("--configurations", required=True, type=Path)
    search.add_argument("--speed", required=True, type=float)
    search.add_argument("--seed", type=int, default=80000)
    search.add_argument("--replicas", type=int, default=2)
    search.add_argument("--predecessor", action="store_true")
    search.add_argument("--gate", type=Path)
    train = mode.add_parser("train")
    train.add_argument("--data", nargs="+", type=Path)
    train.add_argument("--gate", type=Path)
    train.add_argument("--epochs", type=int, default=15)
    train.add_argument("--seed", type=int, default=471)
    train.add_argument("--parameters", nargs="+", type=float, required=True)
    train.add_argument("--speed-centers", nargs="+", type=float, default=())
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    policy = torch.jit.load(str(args.base), map_location="cpu").eval()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "search":
        run_search(args, policy)
        return
    if not args.data and not args.gate:
        parser.error("Training requires --data or saved --gate weights")
    if len(args.parameters) != (4 if args.swing else 3):
        parser.error("Expected 4 swing parameters or 3 joint parameters")
    gate = TerrainGate()
    gate.load_state_dict(torch.load(args.gate, weights_only=True) if args.gate else policy.gate.state_dict())
    log = fit_gate(gate, args.data, args.epochs) if args.data else []
    torch.save(gate.state_dict(), args.output / "stair-gate.pt")
    model = torch.jit.script(StairMotion(policy, gate, args.parameters, args.swing, args.speed_centers).eval())
    temporary = args.output / "student-deployment.tmp"
    model.save(str(temporary))
    temporary.replace(args.output / "student-deployment.torchscript.pt")
    record = dict(base=str(args.base), parameters=args.parameters, data=list(map(str, sorted(args.data or []))),
                  gate=str(args.gate) if args.gate else None, swing=args.swing, speed_centers=args.speed_centers,
                  seed=args.seed, epochs=log)
    (args.output / "training.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
