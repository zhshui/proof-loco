"""CNN-GRU student, trajectory training, and teacher-free deployment."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

EXPERIMENTS = ("mixed_bc", "routed_bc", "dagger", "dagger_reliability")


def flatten_terms(history: torch.Tensor) -> torch.Tensor:
    return torch.cat([
        history[:, :, :3].flatten(1), history[:, :, 3:6].flatten(1),
        history[:, :, 6:9].flatten(1), history[:, :, 9:21].flatten(1),
        history[:, :, 21:33].flatten(1), history[:, :, 33:].flatten(1),
    ], dim=-1)


class ProprioceptiveBranch(nn.Module):
    """Initialize the student's proprioceptive branch from the frozen blind policy."""

    def __init__(self, pair, correction_limit: float):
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
        self.angle_limit = correction_limit

    def forward(self, history: torch.Tensor) -> torch.Tensor:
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
        action = self.actor(torch.cat((latent, self.frame_norm(frames[:, -1])), dim=-1))
        return action.index_select(-1, self.target_order) * self.blind_scale


class Student(nn.Module):
    """Predict normalized joint targets and visual reliability from depth and proprioception."""

    def __init__(
        self, default: np.ndarray, action_scale: np.ndarray | None = None,
        proprioceptive_branch=None, legacy_layout: bool = False,
    ):
        super().__init__()
        if action_scale is None:
            action_scale = np.full(12, 0.25, dtype=np.float32)
        self.register_buffer("default_angles", torch.as_tensor(default, dtype=torch.float32))
        self.register_buffer("action_scale", torch.as_tensor(action_scale, dtype=torch.float32))
        self.register_buffer("observation_scale", torch.tensor(
            [0.25] * 3 + [1.0] * 18 + [0.1] * 12 + [0.5] * 12
        ), persistent=False)
        self.proprioceptive_branch = proprioceptive_branch
        self.legacy_layout = legacy_layout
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
        self.actor = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 12))
        self.reliability_head = nn.Linear(128, 1)
        if proprioceptive_branch is not None:
            nn.init.zeros_(self.actor[-1].weight)
            nn.init.zeros_(self.actor[-1].bias)

    def forward(
        self, depth: torch.Tensor, proprio: torch.Tensor, hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, steps = depth.shape[:2]
        history = proprio.reshape(batch * steps, 10, 45)
        visual = self.depth_encoder(depth.reshape(batch * steps, 2, 23, 44))
        prop_features = history.flatten(1) if self.legacy_layout else flatten_terms(history * self.observation_scale)
        body = self.proprio_encoder(prop_features)
        joined = torch.cat((visual, body), dim=-1).reshape(batch, steps, 128)
        features, hidden = self.recurrent(joined, hidden)
        logits = self.reliability_head(features).squeeze(-1)
        action = self.actor(features)
        if self.proprioceptive_branch is not None:
            base = self.proprioceptive_branch(history).reshape(batch, steps, 12)
            correction = action.tanh() * self.proprioceptive_branch.angle_limit
            action = (base + correction * logits.sigmoid().unsqueeze(-1)) / self.action_scale
        return action, logits, hidden


class DeploymentStudent(nn.Module):
    """Single policy tick using preprocessed PROOF depth and proprioception history."""

    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(
        self, depth: torch.Tensor, proprio: torch.Tensor, hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw, logits, hidden = self.student(depth[:, None], proprio[:, None], hidden)
        goal = self.student.default_angles + raw[:, 0] * self.student.action_scale
        return goal, logits[:, 0].sigmoid(), hidden


class StudentRunner:
    """Keep recurrent state local to one rollout."""

    def __init__(self, model: nn.Module, *, exported: bool = False):
        self.model = model.eval() if exported else DeploymentStudent(model.eval())
        self.reset()
        self.has_recovery = hasattr(self.model, "reference_command")

    def reset(self):
        """Reset recurrent policy state before starting another route."""
        self.hidden = None
        self.command_state = None

    @torch.inference_mode()
    def reference_command(self, requested: np.ndarray, state):
        command, self.command_state, retried = self.model.reference_command(
            torch.from_numpy(requested), torch.from_numpy(state["omega"]),
            torch.from_numpy(state["gravity"]), torch.from_numpy(state["velocity"]), self.command_state,
        )
        return command.numpy(), retried.numpy()

    @torch.inference_mode()
    def __call__(self, depth: np.ndarray, proprio: np.ndarray):
        target, reliability, self.hidden = self.model(
            torch.from_numpy(depth), torch.from_numpy(proprio), self.hidden
        )
        return target.numpy(), reliability.numpy()


def sequences(episodes, target_key: str, length: int = 48, focus_stairs: bool = False):
    for episode in episodes:
        for start in range(0, len(episode), length):
            chunk = episode[start:start + length]
            keys = ("depth", "proprio", target_key, "visual_reliability")
            tensors = [torch.as_tensor(np.stack([row[key] for row in chunk]), dtype=torch.float32) for key in keys]
            weight = torch.ones(len(chunk))
            if focus_stairs and chunk[0]["physical_obstacle"]:
                positions = np.array([row["position_after_step"][0] for row in chunk])
                weight[torch.from_numpy((positions > 0.45) & (positions < 2.85))] = 4
            yield (*tensors, weight)


def fit(model, optimizer, data, epochs, reliability_weight, seed):
    generator = torch.Generator().manual_seed(seed)
    log = []
    model.train()
    for _ in range(epochs):
        sums = torch.zeros(3)
        batches = 0
        for indices in torch.randperm(len(data), generator=generator).split(12):
            rows = [data[int(index)] for index in indices]
            depth, proprio, target, reliable, weight = [
                pad_sequence(items, batch_first=True) for items in zip(*rows, strict=True)
            ]
            raw, logits, _ = model(depth, proprio)
            mask = weight > 0
            goal = (target - model.default_angles) / model.action_scale
            error = (raw - goal).square().mean(dim=-1)
            action_loss = (error * weight).sum() / weight.sum()
            reliability_loss = F.binary_cross_entropy_with_logits(logits[mask], reliable[mask])
            consecutive = mask[:, 1:] & mask[:, :-1]
            change = (raw[:, 1:] - raw[:, :-1]).square().mean(dim=-1)
            smooth_loss = (change * consecutive).sum() / consecutive.sum().clamp_min(1)
            loss = action_loss + reliability_weight * reliability_loss + 0.01 * smooth_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Student loss became non-finite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sums += torch.stack((action_loss, reliability_loss, smooth_loss)).detach()
            batches += 1
        log.append(dict(zip(("action_mse", "reliability_bce", "action_smoothness"),
                            (sums / batches).tolist(), strict=True)))
    return log


def save_student(path: Path, model: Student, reliability_supervised: bool) -> None:
    temporary = path.with_suffix(".tmp")
    branch = model.proprioceptive_branch
    torch.save({
        "model": model.state_dict(), "reliability_supervised": reliability_supervised,
        "correction_limit": branch.angle_limit if branch is not None else None,
    }, temporary)
    temporary.replace(path)


def load_student(path: Path, pair) -> tuple[Student, bool]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    weights = data["model"]
    limit = data.get("correction_limit")
    branch = ProprioceptiveBranch(pair, limit) if limit is not None else None
    legacy_layout = "action_scale" not in weights
    if legacy_layout:
        weights = {**weights, "action_scale": torch.full_like(weights["default_angles"], 0.25)}
    model = Student(
        weights["default_angles"].numpy(), weights["action_scale"].numpy(),
        branch, legacy_layout=legacy_layout,
    )
    model.load_state_dict(weights)
    return model, data["reliability_supervised"]


def export_student(path: Path, model: Student) -> None:
    temporary = path.with_suffix(".tmp")
    torch.jit.script(DeploymentStudent(model.eval())).save(str(temporary))
    temporary.replace(path)


def train_experiments(args, pair, run, dump, save_dataset):
    output = args.output
    routed_metrics, routed = run("routed", collect=True)
    dump(output / "training-expert-routes.json", routed_metrics)
    save_dataset(output / "routed-initial.npz", routed)
    experiments = (args.experiment,) if args.experiment else EXPERIMENTS
    initial = list(sequences(routed, "expert_action", focus_stairs=True))
    if "mixed_bc" in experiments:
        visual_metrics, visual = run("visual", collect=True)
        blind_metrics, blind = run("blind", collect=True)
        dump(output / "training-expert-baselines.json", {"visual": visual_metrics, "blind": blind_metrics})
        save_dataset(output / "mixed-visual.npz", visual)
        save_dataset(output / "mixed-blind.npz", blind)
        mixed = list(sequences(visual, "visual_action")) + list(sequences(blind, "blind_action"))
    for experiment in experiments:
        torch.manual_seed(args.seed)
        branch = None
        if args.blind_initialization:
            branch = ProprioceptiveBranch(pair, args.visual_correction_limit).requires_grad_(False)
        model = Student(pair.visual_default, pair.visual_scale, branch)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=8e-4, weight_decay=1e-4,
        )
        reliability_weight = 0.25 if experiment == "dagger_reliability" else 0.0
        data = list(mixed if experiment == "mixed_bc" else initial)
        results = [{
            "stage": "behavior_cloning",
            "losses": fit(model, optimizer, data, args.epochs, reliability_weight, args.seed),
        }]
        print(json.dumps({"experiment": experiment, "behavior_cloning": results[-1]["losses"][-1]}),
              flush=True)
        if experiment.startswith("dagger"):
            for round_index in range(args.rounds):
                seed = args.seed + round_index + 1
                probability = 0.45 * (1 - round_index / max(1, args.rounds - 1))
                if args.rounds == 1:
                    probability = 0.0
                metrics, student_episodes = run(
                    "student", seed=seed, student=StudentRunner(model),
                    expert_probability=probability, collect=True,
                )
                save_dataset(output / f"{experiment}-round-{round_index + 1}.npz", student_episodes)
                data.extend(sequences(student_episodes, "expert_action", focus_stairs=True))
                losses = fit(model, optimizer, data, args.epochs, reliability_weight, seed)
                results.append({
                    "round": round_index + 1, "expert_execution_probability": probability,
                    "rollout": metrics, "losses": losses,
                })
                dump(output / f"{experiment}-training.json", results)
                save_student(output / f"{experiment}-round-{round_index + 1}.pt", model, bool(reliability_weight))
                print(json.dumps({"experiment": experiment, "round": round_index + 1,
                                  "samples": sum(map(len, student_episodes)), "losses": losses[-1]}),
                      flush=True)
        save_student(output / f"{experiment}.pt", model, bool(reliability_weight))
        dump(output / f"{experiment}-training.json", results)
        if reliability_weight:
            export_student(output / "student-deployment.torchscript.pt", model)


def evaluate_experiments(args, pair, run, dump):
    checkpoint_dir = args.checkpoint_dir or args.output
    result = {}
    for name in () if args.student_only else ("visual", "blind", "routed"):
        result[name], _ = run(name)
        dump(args.output / "heldout-evaluation.json", result)
    for name in (args.experiment,) if args.experiment else EXPERIMENTS:
        path = args.student_checkpoint or checkpoint_dir / f"{name}.pt"
        if path.name.endswith(".torchscript.pt"):
            runner = StudentRunner(torch.jit.load(str(path), map_location="cpu"), exported=True)
            supervised = True
        else:
            model, supervised = load_student(path, pair)
            runner = StudentRunner(model)
        result[name], _ = run("student", student=runner)
        if not supervised:
            for episode in result[name]:
                episode["reliability_mean"] = episode["reliability_accuracy"] = None
                episode["predicted_fallback_rate"] = None
                episode["false_fallback_rate"] = None
        dump(args.output / "heldout-evaluation.json", result)
        print(json.dumps({"experiment": name, "heldout": result[name]}), flush=True)
    summary = {}
    for name, episodes in result.items():
        groups = {scene: [row for row in episodes if row["scene"] == scene]
                  for scene in dict.fromkeys(row["scene"] for row in episodes)}
        summary[name] = {}
        for scene, group in groups.items():
            aggregate = {
                "episodes": len(group), "successes": sum(row["success"] for row in group),
                "falls": sum(row["fell"] for row in group),
                "high_foot_episodes": sum(row["high_foot_events"] > 0 for row in group),
                "mean_high_foot_events": float(np.mean([row["high_foot_events"] for row in group])),
            }
            for key in ("distance_m", "speed_mae_mps", "max_tilt_deg", "action_change_rad",
                        "reliability_accuracy", "predicted_fallback_rate", "false_fallback_rate"):
                valid = [row[key] for row in group if row[key] is not None]
                if valid:
                    aggregate[f"mean_{key}"] = float(np.mean(valid))
            summary[name][scene] = aggregate
    dump(args.output / "heldout-summary.json", summary)
