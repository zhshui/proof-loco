"""Frozen inference for the Go2 RL Lab blind and PROOF browser policies."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tensordict import TensorDict

FEATURE_DIMS = (3, 3, 3, 12, 12, 12)
HISTORY_LENGTH = 10
PROOF_DEMO_REF = "afd6ada"
REPO_ROOT = Path(__file__).resolve().parents[2]


def demo_asset(path: str, ref: str = PROOF_DEMO_REF) -> bytes:
    return subprocess.check_output(
        ["git", "show", f"{ref}:demo/{path}"], cwd=REPO_ROOT
    )


def demo_manifest(ref: str = PROOF_DEMO_REF) -> dict:
    return json.loads(demo_asset("src/manifest.json", ref))


def term_major(history: np.ndarray) -> np.ndarray:
    """Flatten ten oldest-first frames in observation-term order."""
    if history.shape != (HISTORY_LENGTH, sum(FEATURE_DIMS)):
        raise ValueError(f"Expected proprioception history (10, 45), got {history.shape}")
    terms = np.split(history, np.cumsum(FEATURE_DIMS)[:-1], axis=1)
    return np.concatenate([term.reshape(-1) for term in terms]).astype(np.float32)


def load_blind_policy(checkpoint: Path):
    """Reconstruct the blind inference branch from the Go2 RL Lab checkpoint."""
    from go2_rl_lab.tasks.mixed.rsl_rl_cfg import Go2MoECTSRunnerCfg
    from rsl_rl.moe_cts import ActorCriticMoECTS

    parameters = Go2MoECTSRunnerCfg().policy.to_dict()
    parameters.pop("class_name")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = saved["model_state_dict"]
    critic_dim = weights["teacher_encoder.0.network.0.weight"].shape[1]
    observations = TensorDict(
        {"policy": torch.zeros(1, 450), "single_obs": torch.zeros(1, 45),
         "critic": torch.zeros(1, critic_dim)},
        batch_size=[1],
    )
    policy = ActorCriticMoECTS(
        observations, {"policy": ["policy"], "critic": ["critic"]}, 12, **parameters
    )
    policy.load_state_dict(weights, strict=True)
    return policy.eval().requires_grad_(False)


class BlindExpert:
    """Evaluate a batch of prepared Go2 RL Lab history and current frames."""

    def __init__(self, checkpoint: Path):
        self.policy = load_blind_policy(checkpoint)

    @torch.inference_mode()
    def action(self, history: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        return self.policy.act_inference({"policy": history, "single_obs": frame})

    def export_torchscript(self, path: Path) -> None:
        from rsl_rl.moe_cts.exporter import TorchMoeCtsHistoryExporter

        export = TorchMoeCtsHistoryExporter(
            self.policy, self.policy.actor_obs_normalizer, self.policy.single_obs_normalizer
        )
        export.export(str(path.parent), path.name)


class VisualExpert:
    """Evaluate the original singleton ONNX graphs with per-episode state."""

    def __init__(self, ref: str = PROOF_DEMO_REF):
        manifest = demo_manifest(ref)
        config = manifest["policy"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        def session(asset: str) -> ort.InferenceSession:
            return ort.InferenceSession(
                demo_asset(asset, ref), options, providers=["CPUExecutionProvider"]
            )

        self.encoder = session(config["encoderUrl"])
        self.actor = session(config["actorUrl"])
        self.state_outputs = {
            "h_in": "h_out", "gate_in": "gate_out", "gate_valid_in": "gate_valid_out",
            "gate_open_in": "gate_open_out",
        }
        self.initial_open = config["gate"]["initialOpen"]
        self.reset()

    def reset(self) -> None:
        self.state = {
            "h_in": np.zeros((1, 1, 32), dtype=np.float32),
            "gate_in": np.full((1, 1), self.initial_open, dtype=np.float32),
            "gate_valid_in": np.full((1, 1), self.initial_open, dtype=np.float32),
            "gate_open_in": np.full((1, 1), self.initial_open, dtype=np.bool_),
        }

    def action(self, depth: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        """Return raw actions given a preprocessed depth pair and ten frames."""
        depth = np.asarray(depth, dtype=np.float32)
        if depth.shape != (2, 23, 44):
            raise ValueError(f"Expected depth shape (2, 23, 44), got {depth.shape}")
        prop = term_major(proprio)[None]
        latent, = self.encoder.run(["depth_image_latent"], {"depth_image": depth[None]})
        names = ["actions", *self.state_outputs.values()]
        action, *state = self.actor.run(
            names, {"obs": np.concatenate((prop, latent), axis=1), **self.state}
        )
        self.state = dict(zip(self.state_outputs, state, strict=True))
        return action[0]
