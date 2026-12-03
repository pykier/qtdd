import torch
import torch.nn.functional as F


def restoration_loss(prediction, clean, counts, weights, bin_size_s=0.02):
    rate = (F.smooth_l1_loss(prediction, clean, reduction="none") * weights[:, None, :]).mean()
    expected_counts = (torch.expm1(prediction) * bin_size_s).clamp_min(1e-6)
    count = F.poisson_nll_loss(expected_counts, counts, log_input=False)
    dynamics = F.smooth_l1_loss(prediction.diff(dim=-1), clean.diff(dim=-1))
    pattern = (1 - F.cosine_similarity(prediction, clean, dim=1)).mean()
    population = F.smooth_l1_loss(prediction.mean(dim=1), clean.mean(dim=1))
    return rate + 0.005 * count + 0.15 * dynamics + 0.08 * pattern + 0.05 * population


def decoding_loss(prediction, position, weights, velocity_weight=0.05, smoothness_weight=0.001):
    trajectory = ((prediction - position).square().sum(dim=-1) * weights).mean()
    velocity = F.mse_loss(prediction.diff(dim=1), position.diff(dim=1))
    smoothness = prediction.diff(n=2, dim=1).square().mean()
    return trajectory + velocity_weight * velocity + smoothness_weight * smoothness


def distillation_loss(student, teacher, weights):
    return ((student - teacher.detach()).square().sum(dim=-1) * weights).mean()
