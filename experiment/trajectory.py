from __future__ import annotations

import math

import torch


TRAJECTORY_COND_CHANNELS_V2 = 24


def trajectory_condition_channels_v2(
    coo: torch.Tensor,
    velocity: torch.Tensor,
    endpoint: torch.Tensor,
    phase: torch.Tensor,
    direction: torch.Tensor | None = None,
    pos_scale: float = 40.0,
    vel_scale: float = 100.0,
    acc_scale: float = 100.0,
) -> torch.Tensor:
    """Richer trajectory condition channels as (batch, channels, time).

    This variant keeps the original trajectory channels and adds direction,
    endpoint-distance, heading, speed-change, and deceleration cues.
    """
    coo = coo.float()
    velocity = velocity.float()
    endpoint = endpoint.float()
    phase = phase.float()

    pos = coo / float(pos_scale)
    vel = velocity / float(vel_scale)
    raw_acc = torch.zeros_like(velocity)
    raw_acc[:, 1:, :] = velocity[:, 1:, :] - velocity[:, :-1, :]
    acc = raw_acc / float(acc_scale)
    end_vec = coo[:, -1:, :] - coo
    end_vec_scaled = end_vec / float(pos_scale)
    speed_raw = torch.linalg.norm(velocity, dim=-1, keepdim=True)
    speed = speed_raw / float(vel_scale)

    cross = velocity[..., 0] * raw_acc[..., 1] - velocity[..., 1] * raw_acc[..., 0]
    denom = torch.linalg.norm(velocity, dim=-1).pow(3).clamp_min(1e-3)
    curvature = torch.tanh((cross.abs() / denom).unsqueeze(-1))

    dist_to_end = torch.linalg.norm(end_vec_scaled, dim=-1, keepdim=True)
    soft_endpoint = torch.exp(-torch.square(dist_to_end / 0.20))
    acc_norm = torch.linalg.norm(raw_acc, dim=-1, keepdim=True) / float(acc_scale)
    heading = velocity / speed_raw.clamp_min(1e-6)
    end_dir = end_vec / torch.linalg.norm(end_vec, dim=-1, keepdim=True).clamp_min(1e-6)

    if direction is None:
        dir_feat = torch.zeros((*coo.shape[:2], 2), device=coo.device, dtype=coo.dtype)
    else:
        angle = (direction.float() % 8.0) * (2.0 * math.pi / 8.0)
        dir_feat = torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)

    speed_delta = torch.zeros_like(speed)
    speed_delta[:, 1:, :] = speed[:, 1:, :] - speed[:, :-1, :]
    pos_norm = torch.linalg.norm(pos, dim=-1, keepdim=True)
    decel = (speed_delta < 0).float()

    cond = torch.cat(
        [
            endpoint[..., None],
            phase[..., None],
            pos,
            vel,
            acc,
            end_vec_scaled,
            speed,
            curvature,
            dist_to_end,
            soft_endpoint,
            acc_norm,
            heading,
            end_dir,
            dir_feat,
            speed_delta,
            pos_norm,
            decel,
        ],
        dim=-1,
    )
    cond = torch.nan_to_num(cond, nan=0.0, posinf=0.0, neginf=0.0)
    return cond.transpose(1, 2).contiguous()
