"""Track the commanded course and retry traversal using onboard odometry."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class RecoveryStudent(nn.Module):
    """Package the Student and its command supervisor in a single deployment file."""

    def __init__(self, policy, retreat_steps=32, retry_speed=0.95, heading_gain=1.4):
        super().__init__()
        self.policy = policy
        self.retreat_steps = retreat_steps
        self.retry_speed = retry_speed
        self.heading_gain = heading_gain

    def forward(
        self, depth: torch.Tensor, proprio: torch.Tensor, hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.policy(depth, proprio, hidden)

    @torch.jit.export
    def reference_command(
        self, requested: torch.Tensor, omega: torch.Tensor, gravity: torch.Tensor,
        velocity: torch.Tensor, state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update a 50 Hz supervisor from measured angular and linear body velocities."""
        if state is None:
            state = requested.new_zeros((requested.shape[0], 6))
        yaw, lateral, filtered_speed, stalled, retreat, approach = state.unbind(-1)
        forward = (requested[:, 0] > 0.2) & (requested[:, 1:].abs().amax(-1) < 1e-5)
        yaw = yaw + (-omega * gravity).sum(-1) * 0.02
        yaw = torch.atan2(yaw.sin(), yaw.cos())
        world_forward = yaw.cos() * velocity[:, 0] - yaw.sin() * velocity[:, 1]
        world_lateral = yaw.sin() * velocity[:, 0] + yaw.cos() * velocity[:, 1]
        lateral = (lateral + 0.02 * world_lateral).clamp(-2.0, 2.0)
        filtered_speed = 0.95 * filtered_speed + 0.05 * world_forward
        stalled = torch.where(forward & (retreat == 0) & (filtered_speed < 0.13), stalled + 1, 0.0)
        start_retry = stalled >= 100
        retreat = torch.where(start_retry, float(self.retreat_steps), (retreat - 1).clamp_min(0))
        approach = torch.where(
            start_retry, float(self.retreat_steps + 140), (approach - 1).clamp_min(0),
        )
        stalled = torch.where(start_retry, 0.0, stalled)
        commanded_heading = (-0.7 * lateral).clamp(-0.50, 0.50)
        heading_error = commanded_heading - yaw
        heading_error = torch.atan2(heading_error.sin(), heading_error.cos())
        yaw_command = (self.heading_gain * heading_error).clamp(-0.65, 0.65)
        vx = torch.where(approach > 0, torch.maximum(requested[:, 0], requested.new_full((), self.retry_speed)),
                         requested[:, 0])
        vx = torch.where(retreat > 0, -0.45, vx)
        adjusted = torch.stack((vx, requested[:, 1], yaw_command), dim=-1)
        command = torch.where(forward[:, None], adjusted, requested)
        return command, torch.stack((yaw, lateral, filtered_speed, stalled, retreat, approach), -1), start_retry


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policy = torch.jit.load(str(args.student), map_location="cpu").eval()
    if hasattr(policy, "reference_command"):
        parser.error("--student must be a policy without a command supervisor")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    torch.jit.script(RecoveryStudent(policy).eval()).save(str(temporary))
    temporary.replace(args.output)
