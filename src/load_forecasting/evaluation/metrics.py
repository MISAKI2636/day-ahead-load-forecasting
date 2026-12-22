from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y_true_arr, y_pred_arr = _clean_pair(y_true, y_pred)
    return float(np.mean(np.abs(y_true_arr - y_pred_arr)))


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y_true_arr, y_pred_arr = _clean_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))


def wape(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y_true_arr, y_pred_arr = _clean_pair(y_true, y_pred)
    denominator = np.sum(np.abs(y_true_arr))
    if denominator == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true_arr - y_pred_arr)) / denominator)


def smape(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y_true_arr, y_pred_arr = _clean_pair(y_true, y_pred)
    denominator = (np.abs(y_true_arr) + np.abs(y_pred_arr)) / 2
    valid = denominator != 0
    if not np.any(valid):
        return float("nan")
    return float(np.mean(np.abs(y_true_arr[valid] - y_pred_arr[valid]) / denominator[valid]))


def evaluate_point_forecasts(
    predictions: pd.DataFrame,
    group_cols: Sequence[str] = ("model", "split"),
) -> pd.DataFrame:
    rows = []
    for group_key, group in predictions.dropna(subset=["y", "y_pred"]).groupby(list(group_cols)):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        record = dict(zip(group_cols, group_key, strict=True))
        record.update(
            {
                "n": int(len(group)),
                "MAE": mae(group["y"], group["y_pred"]),
                "RMSE": rmse(group["y"], group["y_pred"]),
                "WAPE": wape(group["y"], group["y_pred"]),
                "sMAPE": smape(group["y"], group["y_pred"]),
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


def evaluate_intervals(
    intervals: pd.DataFrame,
    lower_col: str = "lower",
    upper_col: str = "upper",
    alpha: float = 0.1,
    group_cols: Sequence[str] = ("method", "split"),
) -> pd.DataFrame:
    rows = []
    required = ["y", lower_col, upper_col]
    for group_key, group in intervals.dropna(subset=required).groupby(list(group_cols)):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        y = group["y"].to_numpy(dtype=float)
        lower = group[lower_col].to_numpy(dtype=float)
        upper = group[upper_col].to_numpy(dtype=float)
        record = dict(zip(group_cols, group_key, strict=True))
        record.update(
            {
                "n": int(len(group)),
                "PICP": picp(y, lower, upper),
                "MPIW": mpiw(lower, upper),
                "IntervalScore": interval_score(y, lower, upper, alpha=alpha),
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


def picp(y_true: Sequence[float], lower: Sequence[float], upper: Sequence[float]) -> float:
    y, l, u = _clean_interval(y_true, lower, upper)
    return float(np.mean((y >= l) & (y <= u)))


def mpiw(lower: Sequence[float], upper: Sequence[float]) -> float:
    l = np.asarray(lower, dtype=float)
    u = np.asarray(upper, dtype=float)
    valid = np.isfinite(l) & np.isfinite(u)
    return float(np.mean(u[valid] - l[valid]))


def interval_score(
    y_true: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    alpha: float = 0.1,
) -> float:
    y, l, u = _clean_interval(y_true, lower, upper)
    score = (u - l) + (2 / alpha) * (l - y) * (y < l) + (2 / alpha) * (y - u) * (y > u)
    return float(np.mean(score))


def _clean_pair(y_true: Sequence[float], y_pred: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    return y_true_arr[valid], y_pred_arr[valid]


def _clean_interval(
    y_true: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float)
    l = np.asarray(lower, dtype=float)
    u = np.asarray(upper, dtype=float)
    valid = np.isfinite(y) & np.isfinite(l) & np.isfinite(u)
    return y[valid], l[valid], u[valid]

