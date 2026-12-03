from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass
class SimulationConfig:
    n_sessions: int = 10
    trials_per_session: int = 96
    n_directions: int = 8
    bins_per_trial: int = 128
    bin_size_s: float = 0.02
    n_neurons: int = 512
    n_latents: int = 8
    target_radius_cm: float = 32.0
    endpoint_delta: float = 0.2
    observation_model: str = "negative_binomial"
    nb_dispersion: float = 4.0
    zero_inflation: float = 0.02
    refractory_correct: bool = False
    seed: int = 42

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def softplus(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def min_jerk(s: np.ndarray) -> np.ndarray:
    s = np.clip(np.asarray(s, dtype=np.float32), 0.0, 1.0)
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def quality_class_for_index(index: int, n_sessions: int) -> tuple[str, float, float]:
    if index < min(3, n_sessions):
        return "high_quality_reference", 0.90, 0.95
    if index < min(8, n_sessions):
        return "medium_quality_recoverable", 0.65, 0.80
    return "low_quality_recoverable", 0.38, 0.58


def circular_error_bins(a: np.ndarray, b: np.ndarray, n_dirs: int = 8) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = np.abs(a - b)
    diff = np.minimum(diff, int(n_dirs) - diff)
    return diff * (360.0 / float(n_dirs))


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a = a[ok]
    b = b[ok]
    if np.nanstd(a) < 1e-12 or np.nanstd(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def js_divergence(a: np.ndarray, b: np.ndarray, bins: int = 80, log1p: bool = False) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if log1p:
        a = np.log1p(np.clip(a, 0.0, None))
        b = np.log1p(np.clip(b, 0.0, None))
    if a.size == 0 or b.size == 0:
        return float("nan")
    both = np.concatenate([a, b])
    lo = float(np.nanpercentile(both, 0.5))
    hi = float(np.nanpercentile(both, 99.5))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.nanmin(both))
        hi = float(np.nanmax(both) + 1e-6)
    ha, edges = np.histogram(np.clip(a, lo, hi), bins=int(bins), range=(lo, hi))
    hb, _ = np.histogram(np.clip(b, lo, hi), bins=edges)
    p = ha.astype(np.float64) + 1e-12
    q = hb.astype(np.float64) + 1e-12
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def pca_projection(x: np.ndarray, n_components: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.nanmean(x, axis=0, keepdims=True)
    x = np.nan_to_num(x, nan=0.0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    comp = vt[: int(n_components)]
    score = x @ comp.T
    denom = float(np.sum(s**2) + 1e-12)
    var = (s[: int(n_components)] ** 2) / denom
    return score, comp, var


def pca_subspace_similarity(a: np.ndarray, b: np.ndarray, n_components: int = 3) -> float:
    _, ca, _ = pca_projection(a, n_components=n_components)
    _, cb, _ = pca_projection(b, n_components=n_components)
    if ca.size == 0 or cb.size == 0:
        return float("nan")
    _, s, _ = np.linalg.svd(ca @ cb.T, full_matrices=False)
    return float(np.mean(np.clip(s, 0.0, 1.0)))


def canonical_corr(a: np.ndarray, b: np.ndarray, n_components: int = 5, ridge: float = 1e-3) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(a.shape[0], b.shape[0])
    if n < 5:
        return float("nan")
    a = a[:n] - np.nanmean(a[:n], axis=0, keepdims=True)
    b = b[:n] - np.nanmean(b[:n], axis=0, keepdims=True)
    a = np.nan_to_num(a, nan=0.0)
    b = np.nan_to_num(b, nan=0.0)
    ca = (a.T @ a) / max(1, n - 1) + np.eye(a.shape[1]) * float(ridge)
    cb = (b.T @ b) / max(1, n - 1) + np.eye(b.shape[1]) * float(ridge)
    cab = (a.T @ b) / max(1, n - 1)
    ua, sa, _ = np.linalg.svd(ca, full_matrices=False)
    ub, sb, _ = np.linalg.svd(cb, full_matrices=False)
    wa = ua @ np.diag(1.0 / np.sqrt(np.maximum(sa, 1e-8))) @ ua.T
    wb = ub @ np.diag(1.0 / np.sqrt(np.maximum(sb, 1e-8))) @ ub.T
    _, s, _ = np.linalg.svd(wa @ cab @ wb, full_matrices=False)
    return float(np.nanmean(np.clip(s[: int(n_components)], 0.0, 1.0)))


def sample_spikes_from_rate(
    rate_hz: np.ndarray,
    bin_size_s: float,
    rng: np.random.Generator,
    model: str = "negative_binomial",
    dispersion: float = 4.0,
    zero_inflation: float = 0.0,
    refractory_correct: bool = False,
) -> np.ndarray:
    mu = np.clip(np.asarray(rate_hz, dtype=np.float32) * float(bin_size_s), 0.0, 100.0)
    if model == "poisson":
        counts = rng.poisson(mu).astype(np.float32)
    elif model == "negative_binomial":
        theta = max(float(dispersion), 1e-3)
        lam = rng.gamma(shape=theta, scale=np.maximum(mu, 1e-8) / theta).astype(np.float32)
        counts = rng.poisson(lam).astype(np.float32)
    else:
        raise ValueError(f"unknown observation model: {model}")
    if float(zero_inflation) > 0:
        counts[rng.random(counts.shape) < float(zero_inflation)] = 0.0
    if refractory_correct:
        multi = counts > 1
        counts[multi] = 1.0 + (rng.random(int(multi.sum())) < 0.08).astype(np.float32)
    return counts.astype(np.float32)


def generate_trajectory_trial(
    direction_id: int,
    cfg: SimulationConfig,
    rng: np.random.Generator,
    curve_amp: float | None = None,
    speed_scale: float | None = None,
    endpoint_pause: bool = True,
) -> dict[str, np.ndarray]:
    t = np.arange(cfg.bins_per_trial, dtype=np.float32)
    phase = t / max(1.0, float(cfg.bins_per_trial - 1))
    angle = float(direction_id) * (2.0 * math.pi / float(cfg.n_directions))
    unit = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float32)
    perp = np.asarray([-unit[1], unit[0]], dtype=np.float32)
    radius = float(cfg.target_radius_cm) * float(rng.normal(1.0, 0.06))
    move_frac = float(np.clip(rng.normal(0.80, 0.05), 0.68, 0.92))
    if speed_scale is not None:
        move_frac = float(np.clip(move_frac / max(float(speed_scale), 0.25), 0.58, 0.96))
    s = np.clip(phase / move_frac, 0.0, 1.0)
    progress = min_jerk(s)
    if curve_amp is None:
        curve_amp = float(rng.normal(0.0, 3.0))
    curve = float(curve_amp) * np.sin(math.pi * s) * (1.0 - 0.15 * progress)
    pos = progress[:, None] * radius * unit[None, :] + curve[:, None] * perp[None, :]
    if endpoint_pause:
        pause_start = int(round(move_frac * cfg.bins_per_trial))
        if pause_start < cfg.bins_per_trial:
            pos[pause_start:] = pos[pause_start - 1] + rng.normal(0.0, 0.15, size=pos[pause_start:].shape)
    pos += rng.normal(0.0, 0.08, size=pos.shape).astype(np.float32)
    vel = np.zeros_like(pos, dtype=np.float32)
    vel[1:] = np.diff(pos, axis=0) / float(cfg.bin_size_s)
    speed = np.linalg.norm(vel, axis=1).astype(np.float32)
    acc = np.zeros_like(vel)
    acc[1:] = np.diff(vel, axis=0)
    denom = np.maximum(np.linalg.norm(vel, axis=1) ** 3, 1e-3)
    curv = np.abs(vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0]) / denom
    curv = np.tanh(curv / (np.nanpercentile(curv, 95) + 1e-6)).astype(np.float32)
    endpoint = phase >= (1.0 - float(cfg.endpoint_delta))
    target = np.repeat((radius * unit)[None, :], cfg.bins_per_trial, axis=0).astype(np.float32)
    direction = np.full((cfg.bins_per_trial,), int(direction_id), dtype=np.int64)
    return {
        "coo_cm": pos.astype(np.float32),
        "velocity_cms": vel.astype(np.float32),
        "speed": speed.astype(np.float32),
        "phase": phase.astype(np.float32),
        "endpoint": endpoint.astype(bool),
        "target": target,
        "curvature": curv,
        "direction": direction,
    }


def generate_session_trajectories(
    cfg: SimulationConfig,
    session_index: int,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    pieces: dict[str, list[np.ndarray]] = {
        "coo_cm": [],
        "velocity_cms": [],
        "speed": [],
        "phase": [],
        "endpoint": [],
        "target": [],
        "curvature": [],
        "direction": [],
    }
    rows = []
    dirs = np.tile(np.arange(cfg.n_directions, dtype=int), int(np.ceil(cfg.trials_per_session / cfg.n_directions)))
    rng.shuffle(dirs)
    dirs = dirs[: cfg.trials_per_session]
    for trial_id, direction_id in enumerate(dirs):
        trial = generate_trajectory_trial(int(direction_id), cfg, rng)
        start = trial_id * cfg.bins_per_trial
        end = start + cfg.bins_per_trial - 1
        for key in pieces:
            pieces[key].append(trial[key])
        rows.append(
            (
                session_index,
                trial_id,
                int(direction_id),
                start,
                end,
                float(trial["target"][0, 0]),
                float(trial["target"][0, 1]),
            )
        )
    out = {key: np.concatenate(vals, axis=0) for key, vals in pieces.items()}
    trial_table = np.asarray(
        rows,
        dtype=[
            ("session_index", "i4"),
            ("trial_id", "i4"),
            ("direction_id", "i4"),
            ("start_bin", "i4"),
            ("end_bin", "i4"),
            ("target_x_cm", "f4"),
            ("target_y_cm", "f4"),
        ],
    )
    return out, trial_table


def generate_latents(
    cfg: SimulationConfig,
    traj: dict[str, np.ndarray],
    rng: np.random.Generator,
    quality: float,
) -> np.ndarray:
    total_t = int(traj["phase"].shape[0])
    z = np.zeros((total_t, cfg.n_latents), dtype=np.float32)
    drive = np.zeros_like(z)
    theta = traj["direction"].astype(np.float32) * (2.0 * math.pi / float(cfg.n_directions))
    drive[:, 0] = np.sin(theta)
    if cfg.n_latents > 1:
        drive[:, 1] = np.cos(theta)
    if cfg.n_latents > 2:
        drive[:, 2] = traj["speed"] / (np.nanpercentile(traj["speed"], 95) + 1e-6)
    if cfg.n_latents > 3:
        drive[:, 3] = traj["endpoint"].astype(np.float32)
    if cfg.n_latents > 4:
        drive[:, 4] = traj["curvature"]
    if cfg.n_latents > 5:
        drive[:, 5:] = rng.normal(0.0, 0.3, size=(total_t, cfg.n_latents - 5))
    ar = 0.965 - 0.04 * (1.0 - float(quality))
    noise = 0.07 + 0.05 * (1.0 - float(quality))
    z[0] = rng.normal(0.0, 0.5, size=cfg.n_latents)
    for i in range(1, total_t):
        z[i] = ar * z[i - 1] + 0.06 * drive[i] + rng.normal(0.0, noise, size=cfg.n_latents)
    z -= np.nanmean(z, axis=0, keepdims=True)
    z /= np.nanstd(z, axis=0, keepdims=True) + 1e-6
    return z.astype(np.float32)


def generate_neuron_params(cfg: SimulationConfig, rng: np.random.Generator, quality: float) -> dict[str, np.ndarray]:
    n = cfg.n_neurons
    baseline_hz = rng.lognormal(mean=math.log(5.5), sigma=0.55, size=n).astype(np.float32)
    baseline_hz = np.clip(baseline_hz, 0.2, 30.0)
    base_drive = np.log(np.expm1(np.maximum(baseline_hz / 8.0, 1e-3))).astype(np.float32)
    pd = rng.integers(0, cfg.n_directions, size=n, endpoint=False).astype(np.int64)
    direction_gain = rng.gamma(shape=1.8, scale=0.35, size=n).astype(np.float32)
    speed_gain = (rng.random(n) < 0.55).astype(np.float32) * rng.gamma(1.6, 0.22, size=n).astype(np.float32)
    pos_gain = rng.normal(0.0, 0.12, size=(n, 2)).astype(np.float32)
    endpoint_gain = rng.normal(0.16, 0.25, size=n).astype(np.float32) * (rng.random(n) < 0.45)
    curvature_gain = rng.gamma(1.3, 0.18, size=n).astype(np.float32) * (rng.random(n) < 0.35)
    latent_loading = rng.normal(0.0, 0.12 + 0.06 * quality, size=(n, cfg.n_latents)).astype(np.float32)
    return {
        "baseline_hz": baseline_hz,
        "base_drive": base_drive,
        "preferred_direction": pd,
        "direction_gain": direction_gain,
        "speed_gain": speed_gain,
        "position_gain": pos_gain,
        "endpoint_gain": endpoint_gain.astype(np.float32),
        "curvature_gain": curvature_gain,
        "latent_loading": latent_loading,
    }


def rates_from_components(
    cfg: SimulationConfig,
    traj: dict[str, np.ndarray],
    latents: np.ndarray,
    params: dict[str, np.ndarray],
    rng: np.random.Generator | None = None,
    quality: float = 1.0,
) -> np.ndarray:
    n = cfg.n_neurons
    t = traj["phase"].shape[0]
    theta = traj["direction"].astype(np.float32) * (2.0 * math.pi / float(cfg.n_directions))
    pd_angle = params["preferred_direction"].astype(np.float32) * (2.0 * math.pi / float(cfg.n_directions))
    dir_term = params["direction_gain"][:, None] * np.cos(theta[None, :] - pd_angle[:, None])
    speed = traj["speed"] / (np.nanpercentile(traj["speed"], 95) + 1e-6)
    speed_term = params["speed_gain"][:, None] * speed[None, :]
    pos = traj["coo_cm"] / max(cfg.target_radius_cm, 1e-6)
    pos_term = params["position_gain"] @ pos.T
    endpoint_term = params["endpoint_gain"][:, None] * traj["endpoint"].astype(np.float32)[None, :]
    curv_term = params["curvature_gain"][:, None] * traj["curvature"][None, :]
    latent_term = params["latent_loading"] @ latents.T
    drift = np.linspace(-0.5, 0.5, t, dtype=np.float32)
    if rng is None:
        drift_gain = np.zeros((n, 1), dtype=np.float32)
        trial_noise = 0.0
    else:
        drift_gain = rng.normal(0.0, 0.10 + 0.18 * (1.0 - quality), size=(n, 1)).astype(np.float32)
        trial_noise = rng.normal(0.0, 0.04 + 0.04 * (1.0 - quality), size=(n, t)).astype(np.float32)
    drive = (
        params["base_drive"][:, None]
        + dir_term
        + speed_term
        + pos_term
        + endpoint_term
        + curv_term
        + latent_term
        + drift_gain * drift[None, :]
        + trial_noise
    )
    rate = 8.0 * softplus(drive)
    return np.clip(rate, 0.02, 140.0).astype(np.float32)


def degrade_session_rate(
    clean_rate: np.ndarray,
    traj: dict[str, np.ndarray],
    rng: np.random.Generator,
    quality: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    rate = np.asarray(clean_rate, dtype=np.float32)
    degraded = rate.copy()
    n, t = degraded.shape
    severity = float(np.clip(1.0 - quality, 0.0, 1.0))
    noise_mask = np.zeros((n, t), dtype=bool)
    noise_type = np.zeros((n, t), dtype=np.int16)

    dropout_prob = 0.02 + 0.16 * severity
    drop = rng.random(n) < dropout_prob
    if drop.any():
        scale = rng.uniform(0.02, 0.25, size=int(drop.sum())).astype(np.float32)
        degraded[drop] *= scale[:, None]
        noise_mask[drop] = True
        noise_type[drop] = 1

    n_bursts = int(round(1 + 5 * severity))
    for _ in range(n_bursts):
        length = int(rng.integers(4, max(5, int(20 + 35 * severity))))
        start = int(rng.integers(0, max(1, t - length)))
        ch = rng.choice(n, size=max(1, int(n * rng.uniform(0.02, 0.08 + 0.08 * severity))), replace=False)
        degraded[ch, start : start + length] += rng.uniform(10, 40 + 80 * severity)
        noise_mask[ch, start : start + length] = True
        noise_type[ch, start : start + length] = 2

    endpoint = traj["endpoint"].astype(bool)
    endpoint_ch = rng.random(n) < (0.08 + 0.24 * severity)
    if endpoint.any() and endpoint_ch.any():
        degraded[np.ix_(endpoint_ch, endpoint)] *= rng.uniform(0.55, 1.0)
        degraded[np.ix_(endpoint_ch, endpoint)] += rng.normal(
            0.0, 6.0 + 10.0 * severity, size=(int(endpoint_ch.sum()), int(endpoint.sum()))
        ).astype(np.float32)
        noise_mask[np.ix_(endpoint_ch, endpoint)] = True
        noise_type[np.ix_(endpoint_ch, endpoint)] = 3

    bins_per_trial = int(len(endpoint) // max(1, np.sum(traj["phase"] == 0.0)))
    if bins_per_trial <= 0:
        bins_per_trial = 128
    n_trials = max(1, t // bins_per_trial)
    low_snr_trials = rng.choice(n_trials, size=max(1, int(round(n_trials * (0.03 + 0.12 * severity)))), replace=False)
    pop_mean = degraded.mean(axis=1, keepdims=True)
    for tr in low_snr_trials:
        s = int(tr) * bins_per_trial
        e = min(t, s + bins_per_trial)
        degraded[:, s:e] = 0.65 * degraded[:, s:e] + 0.35 * pop_mean
        degraded[:, s:e] += rng.normal(0.0, 3.0 + 8.0 * severity, size=(n, e - s)).astype(np.float32)
        noise_mask[:, s:e] = True
        noise_type[:, s:e] = np.where(noise_type[:, s:e] == 0, 4, noise_type[:, s:e])

    drift = np.linspace(-0.5, 0.5, t, dtype=np.float32)
    drift_gain = rng.normal(0.0, 0.10 + 0.28 * severity, size=(n, 1)).astype(np.float32)
    degraded *= np.exp(drift_gain * drift[None, :]).astype(np.float32)
    unstable = np.abs(drift_gain[:, 0]) > (0.12 + 0.12 * quality)
    if unstable.any():
        noise_mask[unstable] = True
        noise_type[unstable] = np.where(noise_type[unstable] == 0, 5, noise_type[unstable])

    degraded += rng.normal(0.0, 0.04 * np.nanstd(rate) * (1.0 + severity), size=degraded.shape).astype(np.float32)
    degraded = np.clip(degraded, 0.0, None).astype(np.float32)
    meta = {
        "dropout_fraction": float(drop.mean()),
        "noise_mask_fraction": float(noise_mask.mean()),
        "low_snr_trial_fraction": float(len(low_snr_trials) / max(1, n_trials)),
        "severity": severity,
    }
    return degraded, noise_mask, noise_type, meta


def simulate_session(cfg: SimulationConfig, session_index: int) -> dict[str, object]:
    rng = np.random.default_rng(int(cfg.seed) + int(session_index) * 1009)
    quality_class, quality, recoverability = quality_class_for_index(session_index, cfg.n_sessions)
    traj, trial_table = generate_session_trajectories(cfg, session_index, rng)
    latents = generate_latents(cfg, traj, rng, quality=quality)
    params = generate_neuron_params(cfg, rng, quality=quality)
    true_rate = rates_from_components(cfg, traj, latents, params, rng=rng, quality=quality)
    degraded_rate, noise_mask, noise_type, degradation_meta = degrade_session_rate(true_rate, traj, rng, quality)
    clean_spikes = sample_spikes_from_rate(
        true_rate,
        cfg.bin_size_s,
        rng,
        model=cfg.observation_model,
        dispersion=cfg.nb_dispersion,
        zero_inflation=cfg.zero_inflation * 0.5,
        refractory_correct=cfg.refractory_correct,
    )
    observed_spikes = sample_spikes_from_rate(
        degraded_rate,
        cfg.bin_size_s,
        rng,
        model=cfg.observation_model,
        dispersion=max(0.5, cfg.nb_dispersion * (0.8 - 0.35 * (1.0 - quality))),
        zero_inflation=cfg.zero_inflation + 0.05 * (1.0 - quality),
        refractory_correct=cfg.refractory_correct,
    )
    return {
        "session": f"sim05_session_{session_index + 1:02d}",
        "quality_class": quality_class,
        "quality": quality,
        "recoverability": recoverability,
        "traj": traj,
        "trial_table": trial_table,
        "latents": latents,
        "params": params,
        "true_rate": true_rate,
        "degraded_rate": degraded_rate,
        "clean_spikes": clean_spikes,
        "observed_spikes": observed_spikes,
        "noise_mask": noise_mask,
        "noise_type": noise_type,
        "degradation_meta": degradation_meta,
    }


def save_sim_session(path: str | Path, session: dict[str, object], cfg: SimulationConfig) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    traj = session["traj"]
    params = session["params"]
    coo_saved = np.asarray(traj["coo_cm"], dtype=np.float32) / 0.1
    label_saved = np.asarray(traj["velocity_cms"], dtype=np.float32) / 100.0
    timestamp = np.arange(coo_saved.shape[0], dtype=np.float64) * float(cfg.bin_size_s)
    np.savez_compressed(
        path,
        spikes=np.asarray(session["observed_spikes"], dtype=np.float32),
        clean_spikes=np.asarray(session["clean_spikes"], dtype=np.float32),
        coo=coo_saved.astype(np.float32),
        coo_cm=np.asarray(traj["coo_cm"], dtype=np.float32),
        label=label_saved.astype(np.float32),
        velocity=np.asarray(traj["velocity_cms"], dtype=np.float32),
        timestamp=timestamp,
        true_rate=np.asarray(session["true_rate"], dtype=np.float32),
        degraded_rate=np.asarray(session["degraded_rate"], dtype=np.float32),
        latent=np.asarray(session["latents"], dtype=np.float32),
        direction=np.asarray(traj["direction"], dtype=np.int64),
        phase=np.asarray(traj["phase"], dtype=np.float32),
        endpoint=np.asarray(traj["endpoint"], dtype=bool),
        target=np.asarray(traj["target"], dtype=np.float32),
        curvature=np.asarray(traj["curvature"], dtype=np.float32),
        speed=np.asarray(traj["speed"], dtype=np.float32),
        trial_table=np.asarray(session["trial_table"]),
        noise_mask=np.asarray(session["noise_mask"], dtype=bool),
        noise_type=np.asarray(session["noise_type"], dtype=np.int16),
        quality=np.asarray(float(session["quality"]), dtype=np.float32),
        recoverability=np.asarray(float(session["recoverability"]), dtype=np.float32),
        quality_class=np.asarray(str(session["quality_class"])),
        degradation_meta=np.asarray(json.dumps(session["degradation_meta"])),
        neuron_params=np.asarray(params, dtype=object),
        baseline_hz=params["baseline_hz"].astype(np.float32),
        preferred_direction=params["preferred_direction"].astype(np.int64),
        direction_gain=params["direction_gain"].astype(np.float32),
        speed_gain=params["speed_gain"].astype(np.float32),
        position_gain=params["position_gain"].astype(np.float32),
        endpoint_gain=params["endpoint_gain"].astype(np.float32),
        curvature_gain=params["curvature_gain"].astype(np.float32),
        latent_loading=params["latent_loading"].astype(np.float32),
    )
    return path


def load_sim_session(path: str | Path) -> dict[str, np.ndarray | str | float]:
    with np.load(path, allow_pickle=True) as data:
        out: dict[str, np.ndarray | str | float] = {key: np.asarray(data[key]) for key in data.files}
    out["session"] = Path(path).stem
    if "quality_class" in out:
        out["quality_class"] = str(np.asarray(out["quality_class"]).item())
    if "quality" in out:
        out["quality"] = float(np.asarray(out["quality"]).item())
    if "recoverability" in out:
        out["recoverability"] = float(np.asarray(out["recoverability"]).item())
    return out


def tuning_curves_by_direction(rate: np.ndarray, direction: np.ndarray, n_dirs: int = 8) -> tuple[np.ndarray, np.ndarray]:
    rate = np.asarray(rate, dtype=np.float32)
    if rate.ndim == 3:
        x = rate.transpose(0, 2, 1).reshape(-1, rate.shape[1])
    else:
        x = rate.T
    d = np.asarray(direction).reshape(-1)
    if d.size != x.shape[0]:
        reps = max(1, x.shape[0] // max(1, d.size))
        d = np.repeat(d, reps)[: x.shape[0]]
    curves = np.full((x.shape[1], int(n_dirs)), np.nan, dtype=np.float64)
    for k in range(int(n_dirs)):
        mask = d == k
        if mask.any():
            curves[:, k] = np.nanmean(x[mask], axis=0)
    pref = np.nanargmax(np.where(np.isfinite(curves), curves, -np.inf), axis=1)
    return curves, pref.astype(np.int64)


def pairwise_corr_matrix(x: np.ndarray, max_channels: int = 128) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:
        x = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    if x.shape[0] > int(max_channels):
        mean_rate = np.nanmean(x, axis=1)
        idx = np.argsort(mean_rate)[-int(max_channels) :]
        x = x[idx]
    x = x - np.nanmean(x, axis=1, keepdims=True)
    x = np.nan_to_num(x, nan=0.0)
    sd = np.nanstd(x, axis=1, keepdims=True)
    x = x / np.maximum(sd, 1e-8)
    return np.corrcoef(x)


def isi_values(counts: np.ndarray, bin_size_s: float, max_channels: int = 128, max_windows: int = 120) -> np.ndarray:
    counts = np.asarray(counts)
    if counts.ndim == 2:
        counts = counts[None]
    n_w, n_c, _ = counts.shape
    ch_idx = np.linspace(0, n_c - 1, min(max_channels, n_c), dtype=int)
    win_idx = np.linspace(0, n_w - 1, min(max_windows, n_w), dtype=int)
    vals: list[np.ndarray] = []
    for w in win_idx:
        for c in ch_idx:
            bins = np.flatnonzero(counts[w, c] > 0)
            if bins.size >= 2:
                vals.append(np.diff(bins).astype(np.float32) * float(bin_size_s))
    if not vals:
        return np.asarray([], dtype=np.float32)
    return np.concatenate(vals).astype(np.float32)
