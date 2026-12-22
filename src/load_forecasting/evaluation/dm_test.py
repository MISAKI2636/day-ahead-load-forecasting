from __future__ import annotations

import numpy as np
from scipy import stats


def diebold_mariano(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    horizon: int = 1,
) -> dict[str, float]:
    """Diebold-Mariano test with a small Newey-West variance estimate."""
    a = np.asarray(loss_a, dtype=float)
    b = np.asarray(loss_b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    d = a[valid] - b[valid]
    n = d.size
    if n < 3:
        return {"n": float(n), "mean_loss_diff": float("nan"), "dm_stat": float("nan"), "p_value": float("nan")}

    d_mean = float(np.mean(d))
    centered = d - d_mean
    max_lag = max(int(horizon) - 1, 0)
    gamma0 = float(np.dot(centered, centered) / n)
    long_run_var = gamma0
    for lag in range(1, max_lag + 1):
        cov = float(np.dot(centered[lag:], centered[:-lag]) / n)
        weight = 1 - lag / (max_lag + 1)
        long_run_var += 2 * weight * cov

    if long_run_var <= 0:
        return {"n": float(n), "mean_loss_diff": d_mean, "dm_stat": float("nan"), "p_value": float("nan")}

    dm_stat = d_mean / np.sqrt(long_run_var / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return {
        "n": float(n),
        "mean_loss_diff": d_mean,
        "dm_stat": float(dm_stat),
        "p_value": float(p_value),
    }

