from __future__ import annotations

import numpy as np


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a = a[ok]
    b = b[ok]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def corr_per_dim(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.asarray([safe_corr(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])], dtype=np.float64)


def r2_per_dim(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    sse = np.nansum((y_pred - y_true) ** 2, axis=0)
    mean = np.nanmean(y_true, axis=0, keepdims=True)
    sst = np.nansum((y_true - mean) ** 2, axis=0)
    out = np.full((y_true.shape[1],), np.nan, dtype=np.float64)
    ok = sst > 1e-12
    out[ok] = 1.0 - sse[ok] / sst[ok]
    return out


def rmse(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = np.sum((y_pred - y_true) ** 2, axis=-1)
    if mask is not None:
        mask = np.asarray(mask).astype(bool)
        err = err[mask]
    if err.size == 0:
        return float("nan")
    return float(np.sqrt(np.nanmean(err)))


def endpoint_metrics(y_true: np.ndarray, y_pred: np.ndarray, endpoint_mask: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    endpoint_mask = np.asarray(endpoint_mask).astype(bool)
    return {
        "rmse_all": rmse(y_true, y_pred),
        "rmse_endpoint": rmse(y_true, y_pred, endpoint_mask),
        "final_error": float(np.linalg.norm(y_pred[-1] - y_true[-1])) if len(y_true) else float("nan"),
    }


def ridge_regression_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float = 100.0,
) -> np.ndarray:
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    mu = np.nanmean(x_train, axis=0, keepdims=True)
    sd = np.nanstd(x_train, axis=0, keepdims=True)
    sd = np.maximum(sd, 1e-6)
    xtr = (x_train - mu) / sd
    xte = (x_test - mu) / sd
    xtr = np.concatenate([xtr, np.ones((xtr.shape[0], 1))], axis=1)
    xte = np.concatenate([xte, np.ones((xte.shape[0], 1))], axis=1)
    reg = np.eye(xtr.shape[1]) * float(alpha)
    reg[-1, -1] = 0.0
    coef = np.linalg.solve(xtr.T @ xtr + reg, xtr.T @ y_train)
    return xte @ coef


