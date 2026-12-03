from __future__ import annotations

import math

import torch


TRAJECTORY_CHANNELS = 24


def trajectory_features(coo, velocity, target, endpoint, phase, direction):
    """Return the 24 time-aligned conditions as [batch, features, time]."""
    p = coo / 40.0
    v = velocity / 100.0
    a = torch.diff(v, dim=1, prepend=v[:, :1])
    g = target / 40.0 - p
    speed = v.norm(dim=-1, keepdim=True)
    distance = g.norm(dim=-1, keepdim=True)
    near_target = torch.exp(-(distance / 0.20).square())
    eps = 1e-6
    curvature = (v[..., 0] * a[..., 1] - v[..., 1] * a[..., 0]).abs()
    curvature = torch.tanh(curvature[..., None] / (speed.pow(3) + eps))
    angle = direction.float() * (2.0 * math.pi / 8.0)
    direction_code = torch.stack((angle.sin(), angle.cos()), dim=-1)
    speed_change = torch.diff(speed, dim=1, prepend=speed[:, :1])
    features = torch.cat(
        (
            endpoint[..., None].float(), phase[..., None], p, v, a, g,
            speed, curvature, distance, near_target, a.norm(dim=-1, keepdim=True),
            v / (speed + eps), g / (distance + eps), direction_code,
            speed_change, p.norm(dim=-1, keepdim=True), (speed_change < 0).float(),
        ),
        dim=-1,
    )
    return torch.nan_to_num(features).transpose(1, 2).contiguous()


def batch_trajectory(batch):
    return trajectory_features(
        batch["coo"], batch["velocity"], batch["target"],
        batch["endpoint"], batch["phase"], batch["direction"],
    )


def endpoint_weights(batch, weight):
    distance = ((batch["target"] - batch["coo"]) / 40.0).norm(dim=-1)
    proximity = torch.exp(-(distance / 0.20).square()).nan_to_num(0.0)
    return 1.0 + weight * proximity
