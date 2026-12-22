from __future__ import annotations

import numpy as np
import pandas as pd


def nonconformity_score(y: pd.Series, lower: pd.Series, upper: pd.Series) -> pd.Series:
    return pd.concat([lower - y, y - upper, pd.Series(0, index=y.index)], axis=1).max(axis=1)


def rolling_conformal_calibration(
    intervals: pd.DataFrame,
    alpha: float = 0.1,
    window_days: int = 90,
) -> pd.DataFrame:
    frame = intervals.copy()
    frame["target_timestamp"] = pd.to_datetime(frame["target_timestamp"])
    frame["forecast_origin"] = pd.to_datetime(frame["forecast_origin"])
    frame = frame.sort_values(["horizon", "forecast_origin"]).reset_index(drop=True)
    frame["raw_lower"] = frame["lower"]
    frame["raw_upper"] = frame["upper"]
    frame["calibration_adjustment"] = np.nan

    adjusted_parts = []
    for _, group in frame.groupby("horizon", sort=False):
        scores_seen: list[float] = []
        lower_values = []
        upper_values = []
        adjustments = []
        for _, row in group.iterrows():
            recent = scores_seen[-window_days:]
            adjustment = float(np.quantile(recent, 1 - alpha)) if recent else 0.0
            lower_values.append(row["lower"] - adjustment)
            upper_values.append(row["upper"] + adjustment)
            adjustments.append(adjustment)
            if row["split"] in {"val", "test"}:
                score = max(row["lower"] - row["y"], row["y"] - row["upper"], 0.0)
                if np.isfinite(score):
                    scores_seen.append(float(score))
        calibrated = group.copy()
        calibrated["lower"] = lower_values
        calibrated["upper"] = upper_values
        calibrated["calibration_adjustment"] = adjustments
        adjusted_parts.append(calibrated)

    result = pd.concat(adjusted_parts, ignore_index=True)
    result["method"] = result["method"].astype(str) + "_rolling_calibrated"
    return result

