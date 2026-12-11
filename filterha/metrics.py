"""Quality metrics for filter outputs.

With ground truth: accuracy (RMSE, MAE, max error), noise reduction, lag.
Without ground truth: one-step-ahead prediction error, residual level,
roughness and lag *relative to the measurements*.
"""

from __future__ import annotations

import numpy as np

from .base import FilterResult

__all__ = [
    "rmse",
    "mae",
    "max_error",
    "noise_reduction_db",
    "roughness",
    "lag_samples",
    "prediction_rmse",
    "evaluate",
    "METRIC_INFO",
]

METRIC_INFO = {
    "rmse": ("RMSE", "Root-mean-square error vs truth (lower is better)."),
    "mae": ("MAE", "Mean absolute error vs truth - less sensitive to rare large errors."),
    "max_error": ("Max error", "Worst-case absolute error vs truth."),
    "noise_reduction_db": ("Noise reduction", "How much error power was removed: 10·log10(var(z−x)/var(x̂−x)). Higher is better."),
    "lag": ("Lag", "Delay (in samples) that best aligns the estimate with the reference."),
    "smoothness": ("Roughness ratio", "Roughness of the estimate / roughness of the raw data (lower = smoother)."),
    "pred_rmse": ("1-step pred. RMSE", "RMS of z_k − x̂_k|k−1. Needs no ground truth."),
    "residual_std": ("Residual std", "Std of z − x̂: how far the estimate sits from the data."),
    "us_per_sample": ("Speed", "Microseconds of compute per sample."),
}


def _valid(*arrs):
    m = np.ones(len(arrs[0]), bool)
    for a in arrs:
        m &= np.isfinite(a)
    return m


def rmse(est, ref) -> float:
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    m = _valid(est, ref)
    return float(np.sqrt(np.mean((est[m] - ref[m]) ** 2))) if m.any() else np.nan


def mae(est, ref) -> float:
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    m = _valid(est, ref)
    return float(np.mean(np.abs(est[m] - ref[m]))) if m.any() else np.nan


def max_error(est, ref) -> float:
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    m = _valid(est, ref)
    return float(np.max(np.abs(est[m] - ref[m]))) if m.any() else np.nan


def noise_reduction_db(est, z, truth) -> float:
    est, z, truth = (np.asarray(a, float) for a in (est, z, truth))
    m = _valid(est, z, truth)
    e_in = np.mean((z[m] - truth[m]) ** 2)
    e_out = np.mean((est[m] - truth[m]) ** 2)
    if e_out <= 0 or e_in <= 0:
        return np.inf if e_out <= 0 else np.nan
    return float(10 * np.log10(e_in / e_out))


def roughness(x) -> float:
    """RMS of the second difference - a scale-aware 'wiggliness' measure."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return 0.0
    return float(np.sqrt(np.mean(np.diff(x, 2) ** 2)))


def lag_samples(est, ref, max_lag: int | None = None) -> int:
    """Integer delay d >= 0 minimising ||est[k] - ref[k-d]||.

    Uses the *error* rather than cross-correlation so it works for ramps and
    other non-stationary signals.
    """
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    n = len(est)
    if n < 4:
        return 0
    max_lag = max_lag if max_lag is not None else max(2, n // 10)
    best, best_d = np.inf, 0
    for d in range(0, min(max_lag, n - 2) + 1):
        a, b = est[d:], ref[: n - d]
        m = _valid(a, b)
        if m.sum() < 2:
            break
        err = np.mean((a[m] - b[m]) ** 2)
        if err < best - 1e-12:
            best, best_d = err, d
    return int(best_d)


def prediction_rmse(result: FilterResult, z) -> float:
    if result.prediction is None:
        return np.nan
    z = np.asarray(z, float)
    burn = min(len(z) // 20, 20)  # ignore the start-up transient
    return rmse(result.prediction[burn:], z[burn:])


def evaluate(result: FilterResult, z, truth=None, dt: float = 1.0) -> dict:
    """Compute every metric that makes sense for the available data."""
    z = np.asarray(z, float)
    est = result.estimate
    out = {
        "pred_rmse": prediction_rmse(result, z),
        "residual_std": float(np.nanstd(z - est)),
        "smoothness": roughness(est) / max(roughness(z[np.isfinite(z)]), 1e-12),
        "us_per_sample": result.us_per_sample,
    }
    if truth is not None:
        truth = np.asarray(truth, float)
        out.update(
            rmse=rmse(est, truth),
            mae=mae(est, truth),
            max_error=max_error(est, truth),
            noise_reduction_db=noise_reduction_db(est, z, truth),
            lag=lag_samples(est, truth),
        )
    else:
        zf = np.where(np.isfinite(z), z, np.nan)
        out["lag"] = lag_samples(est, zf)
    return out
