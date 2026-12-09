"""Distill low-impact expert actions from paired mixed-course rollouts."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from train_gate import TerrainGate
from scenes import make_mixed_scene


CONTROLLERS = ("student", "blind", "visual")
SOLID_TERRAINS = ("grass_stairs", "stairs", "steep_stairs")


def section_key(section):
    return section["terrain"], section["start_m"], section["end_m"]


@dataclass(frozen=True)
class ExpertReward:
    peak_weight: float
    margin: float
    visual_slack: float
    strong_impact_penalty: float = 0.
    time_penalty: float = 0.
    virtual_lift_penalty: float = 1.
    steep_lift_penalty: float = 0.
    visual_primary: bool = False

    def score(self, section, crest=0.):
        if not section["passed"] or section["lateral_exit"]:
            return None
        score = -self.time_penalty * section["steps"] / 50.
        if section["terrain"] not in SOLID_TERRAINS:
            return score - self.virtual_lift_penalty * section["high_foot_events"]
        peak = section["max_impact_force_n"]
        score -= section["impact_events"] + peak / self.peak_weight + self.strong_impact_penalty * (peak >= 100.)
        if section["terrain"] == "steep_stairs":
            score -= self.steep_lift_penalty * max(0., section["max_foot_height_m"] - crest - .15) / .10
        return score


def select_demonstrations(root, reward):
    routes = {}
    layouts = set()
    for controller in CONTROLLERS:
        directory = root / controller
        plan = json.loads((directory / "plan.json").read_text())
        if plan["command_profile"] != "route_velocity" or not plan["measure_impacts"]:
            raise ValueError(f"Expected matched velocity and contact recording for {controller}")
        layouts.add(plan.get("mixed_virtual", "stairs"))
        rows = json.loads((directory / "episodes.json").read_text())[controller]
        for row in rows:
            key = (row["geometry_seed"], row["command_speed_mps"])
            matched = routes.setdefault(key, {})
            if controller in matched:
                raise ValueError(f"Duplicate {controller} route at {key}")
            matched[controller] = row
    if len(layouts) != 1:
        raise ValueError(f"Unmatched virtual obstacle layouts in {root}")
    layout = layouts.pop()

    choices = {}
    selection = []
    for key, rollouts in sorted(routes.items()):
        if set(rollouts) != set(CONTROLLERS):
            raise ValueError(f"Missing controller rollouts at {key}")
        sections = [rollouts[controller]["segments"] for controller in CONTROLLERS]
        if any(list(map(section_key, rows)) != list(map(section_key, sections[0])) for rows in sections[1:]):
            raise ValueError(f"Mismatched route geometry at {key}")
        labels = []
        decisions = []
        crests = [0.] * len(sections[0])
        if reward.steep_lift_penalty:
            course = make_mixed_scene(key[0], virtual_layout=layout)
            if [(s.name, s.start, s.end) for s in course.segments] != list(map(section_key, sections[0])):
                raise ValueError(f"Cannot reconstruct recorded stair geometry at {key}")
            crests = [max((box.center[2] + box.size[2] / 2 for box in s.boxes if box.collision), default=0.)
                      for s in course.segments]
        for (student, blind, visual), crest in zip(zip(*sections, strict=True), crests, strict=True):
            scores = [reward.score(row, crest) for row in (student, blind, visual)]
            incumbent, blind_score, visual_score = scores
            incumbent = incumbent if incumbent is not None else -float("inf")
            teacher = 0
            if student["terrain"] not in SOLID_TERRAINS:
                # Switch to blind walking only when it materially reduces unnecessary lift.
                if scores[0] is not None and blind_score is not None and blind_score > incumbent + 2.:
                    teacher = 1
                if reward.visual_primary and visual_score is not None:
                    teacher = 2
            else:
                valid = [(score, -index) for index, score in enumerate(scores[1:], 1) if score is not None]
                best, winner = max(valid, default=(-float("inf"), 0))
                if best > incumbent + reward.margin:
                    teacher = -winner
                if (reward.visual_slack or reward.visual_primary) and visual_score is not None:
                    reference = (student, blind, visual)[teacher]
                    nearby_score = visual_score >= max(best, incumbent) - reward.visual_slack
                    nearby_force = visual["max_impact_force_n"] <= reference["max_impact_force_n"] + 25.
                    if reward.strong_impact_penalty and reference["max_impact_force_n"] < 100.:
                        nearby_force &= visual["max_impact_force_n"] < 100.
                    if nearby_score and nearby_force:
                        teacher = 2
            labels.append(teacher)
            decisions.append({"terrain": student["terrain"], "start_m": student["start_m"],
                              "end_m": student["end_m"], "rewards": dict(zip(CONTROLLERS, scores, strict=True)),
                              "selected": CONTROLLERS[teacher]})
        choices[key] = labels
        selection.append({"seed": key[0], "speed_mps": key[1],
                          "selected": [CONTROLLERS[index] for index in labels], "sections": decisions})
    if not selection:
        raise ValueError("No matched routes to score")
    return choices, selection


def load_training(root, choices):
    for controller in CONTROLLERS:
        seen = set()
        for path in sorted((root / controller).glob(f"{controller}/*/trajectories.npz")):
            rows = json.loads(path.with_name("rollout.json").read_text())
            speed = float(path.parent.name.split("-")[0])
            with np.load(path, allow_pickle=False) as data:
                lengths = data["episode_lengths"]
                depth = torch.from_numpy(data["depth"])
                prop = torch.from_numpy(data["proprio"])
                x = data["position_after_step"][:, 0]
                force = data["impact_force_n"]
                delta = torch.from_numpy(data["visual_action"] - data["blind_action"])
            start = 0
            for length, row in zip(lengths, rows, strict=True):
                end = start + int(length)
                section = np.searchsorted([s["end_m"] for s in row["segments"]], x[start:end], side="right")
                section = np.minimum(section, len(row["segments"]) - 1)
                key = row["geometry_seed"], speed
                if key in seen:
                    raise ValueError(f"Duplicate {controller} trajectory at {key}")
                seen.add(key)
                labels = np.array(choices[key], dtype=np.int64)[section]
                window = np.lib.stride_tricks.sliding_window_view(np.pad(force[start:end], (0, 8)), 9)
                weights = 1. + (window.max(axis=-1) / 150.).clip(0., 1.5)
                yield depth[start:end], prop[start:end], torch.from_numpy(labels), delta[start:end], torch.from_numpy(weights)
                start = end
        if seen != choices.keys():
            raise ValueError(f"Missing {controller} trajectories for {sorted(choices.keys() - seen)}")


class ExpertHead(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.preference = nn.Linear(48, len(CONTROLLERS))
        self.visual_action = nn.Sequential(nn.Linear(48 + 45, 96), nn.SiLU(), nn.Linear(96, 12))

    def forward(self, depth: torch.Tensor, prop: torch.Tensor, hidden: Optional[torch.Tensor] = None):
        encoded = self.encoder.encode(depth, prop)
        state, hidden = self.encoder.memory(encoded, hidden)
        frame = prop[..., -1, :]
        frame = torch.cat((frame[..., :21], frame[..., 21:33] * .1, frame[..., 33:] * .3), dim=-1)
        residual = .45 * self.visual_action(torch.cat((state, frame), dim=-1)).tanh()
        return self.preference(state), residual, hidden


class DistilledFusion(nn.Module):
    def __init__(self, base, head, strength: float, threshold: float, protect_low_lift: bool):
        super().__init__()
        self.base = base
        self.head = head
        self.strength = strength
        self.threshold = threshold
        self.protect_low_lift = protect_low_lift

    def forward(self, depth: torch.Tensor, prop: torch.Tensor, hidden: Optional[torch.Tensor] = None):
        base_state = torch.jit.annotate(Optional[torch.Tensor], None)
        expert_state = torch.jit.annotate(Optional[torch.Tensor], None)
        if hidden is not None:
            # The protected incumbent already contains the 450-dimensional
            # stair-motion state plus its 48-dimensional expert selector.
            base_state = hidden[..., :498].contiguous()
            expert_state = hidden[..., 498:].contiguous()
        target, reliability, base_state = self.base(depth, prop, base_state)
        logits, visual_delta, expert_state = self.head(depth[:, None], prop[:, None], expert_state)
        probs = logits[:, 0].softmax(dim=-1)
        use_expert = probs[:, 1:].sum(dim=-1, keepdim=True)
        blend = ((use_expert - self.threshold) / (1. - self.threshold)).clamp(0., 1.) * self.strength
        protected = torch.maximum(base_state[0, :, 352:353], base_state[0, :, 401:402])
        blend = blend * (1. - protected)
        if self.protect_low_lift:
            lift_state = base_state[0, :, 304:352]
            low_lift = self.base.base.policy.policy.low_lift.classifier(lift_state).sigmoid()
            blend = blend * ((.92 - low_lift) / .20).clamp(0., 1.)
        # The deployment base is a StairMotion wrapper.  Its policy chain is
        # StairMotion -> ImpactFusion -> LowLiftStudent -> FusedStudent.
        # Keep this path static so TorchScript can resolve the nested module
        # type when exporting a new fusion policy.
        common = self.base.base.policy.policy.student
        blind = common.default_angles + common.common(prop)
        visual_weight = probs[:, 2:] / use_expert.clamp_min(1.e-6)
        teacher = blind + visual_weight * visual_delta[:, 0]
        return target.lerp(teacher, blend), reliability, torch.cat((base_state, expert_state), dim=-1)


def train(head, data, epochs, learning_rate=.001):
    opt = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    counts = torch.bincount(torch.cat([row[2] for row in data]), minlength=len(CONTROLLERS))
    balance = (counts.max() / counts.clamp_min(1)).sqrt().clamp(max=3.)
    log = []
    for epoch in range(epochs):
        samples, correct, total = 0, 0, 0.
        for indices in torch.randperm(len(data)).split(6):
            batch = [data[i] for i in indices]
            depth, prop, labels, delta, weights = [pad_sequence(rows, batch_first=True) for rows in zip(*batch)]
            state = None
            for i in range(0, depth.shape[1], 96):
                chunk = slice(i, i + 96)
                logits, predicted_delta, state = head(depth[:, chunk], prop[:, chunk], state)
                state = state.detach()
                weight = weights[:, chunk]
                label = labels[:, chunk]
                valid = weight > 0
                preference = F.cross_entropy(logits[valid], label[valid], weight=balance, reduction="none")
                direction = F.smooth_l1_loss(predicted_delta, delta[:, chunk].clamp(-.45, .45), reduction="none").mean(-1)
                action_weight = .12 + (label == 2).float()
                loss = ((preference + 8. * direction[valid] * action_weight[valid]) * weight[valid]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.)
                opt.step()
                n = int(valid.sum())
                samples += n
                correct += int((logits.argmax(-1)[valid] == label[valid]).sum())
                total += float(loss.detach()) * n
        metrics = dict(epoch=epoch + 1, loss=total / samples, preference_accuracy=correct / samples)
        log.append(metrics)
        print(json.dumps(metrics), flush=True)
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--init-head", type=Path, help="Resume training from a previously fitted expert head")
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--strength", type=float, default=.55)
    parser.add_argument("--threshold", type=float, default=.45)
    parser.add_argument("--peak-weight", type=float, default=65.)
    parser.add_argument("--margin", type=float, default=1.)
    parser.add_argument("--visual-slack", type=float, default=0.,
                        help="Allow a completed visual demonstration within this cost margin and 25 N of the selected peak")
    parser.add_argument("--strong-impact-penalty", type=float, default=0.,
                        help="Additional reward penalty for a section reaching 100 N")
    parser.add_argument("--time-penalty", type=float, default=0.,
                        help="Additional reward penalty per second of traversal")
    parser.add_argument("--virtual-lift-penalty", type=float, default=1.,
                        help="Reward penalty per high-foot event on grass or virtual obstacles")
    parser.add_argument("--steep-lift-penalty", type=float, default=0.,
                        help="Reward penalty per 10 cm of peak foot height above the crest plus 15 cm")
    parser.add_argument("--protect-low-lift", action="store_true")
    parser.add_argument("--visual-primary", action="store_true",
                        help="Prefer successful visual demonstrations on non-solid terrain")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--seed", type=int, default=617)
    args = parser.parse_args()
    if (args.head is None) == (args.data is None):
        parser.error("Supply either paired --data or a trained --head")
    if (args.init_head is not None and args.data is None) or not 0. < args.learning_rate <= 1.:
        parser.error("--init-head requires training data and --learning-rate must be in (0, 1]")
    if not 0. <= args.threshold < 1. or not 0. <= args.strength <= 1.:
        parser.error("--threshold must be in [0, 1) and --strength must be in [0, 1]")
    if args.visual_primary and (args.protect_low_lift or args.virtual_lift_penalty or args.steep_lift_penalty):
        parser.error("--visual-primary requires zero lift penalties and disabled low-lift protection")
    reward_values = [args.peak_weight, args.margin, args.visual_slack, args.strong_impact_penalty,
                     args.time_penalty, args.virtual_lift_penalty, args.steep_lift_penalty]
    if not np.isfinite(reward_values).all() or args.peak_weight <= 0 or min(reward_values[1:]) < 0:
        parser.error("Reward parameters must be finite and nonnegative, and --peak-weight must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    base = torch.jit.load(str(args.base), map_location="cpu").eval()
    encoder = TerrainGate()
    source = base
    if hasattr(source, "base"):
        source = source.base
    if hasattr(source, "base"):
        source = source.base
    gate_source = source.gate if hasattr(source, "gate") else base.gate
    encoder.load_state_dict(gate_source.state_dict())
    head = ExpertHead(encoder)
    if args.init_head is not None:
        head.load_state_dict(torch.load(args.init_head, weights_only=True))
    args.output.mkdir(parents=True, exist_ok=True)
    epochs = []
    preference_counts = Counter()
    if args.head:
        head.load_state_dict(torch.load(args.head, weights_only=True))
    else:
        reward = ExpertReward(*reward_values, visual_primary=args.visual_primary)
        data, selection = [], []
        for root in args.data:
            choices, decisions = select_demonstrations(root, reward)
            preference_counts.update(CONTROLLERS[index] for labels in choices.values() for index in labels)
            selection.extend({**row, "collection": str(root)} for row in decisions)
            data.extend(load_training(root, choices))
        print(dict(preference_counts), flush=True)
        epochs = train(head, data, args.epochs, args.learning_rate)
        torch.save(head.state_dict(), args.output / "expert-head.pt")
        (args.output / "demonstrations.json").write_text(json.dumps(selection, indent=2) + "\n")
    model = torch.jit.script(DistilledFusion(base, head, args.strength, args.threshold, args.protect_low_lift).eval())
    destination = args.output / "student-deployment.torchscript.pt"
    temporary = destination.with_suffix(".tmp")
    model.save(str(temporary))
    temporary.replace(destination)
    record = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if args.data is not None:
        record["data"] = list(map(str, args.data))
    record.update(training_log=epochs, preference_counts=preference_counts)
    (args.output / "training.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
