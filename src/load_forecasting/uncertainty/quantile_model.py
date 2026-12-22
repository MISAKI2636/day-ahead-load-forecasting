from __future__ import annotations

from functools import reduce

import pandas as pd

from load_forecasting.config import Config
from load_forecasting.models.lightgbm_model import train_direct_gbm


def train_quantile_intervals(
    dataset: pd.DataFrame,
    config: Config,
    lower_q: float = 0.05,
    median_q: float = 0.50,
    upper_q: float = 0.95,
) -> pd.DataFrame:
    quantile_frames = []
    for q, name in [(lower_q, "lower"), (median_q, "median"), (upper_q, "upper")]:
        result = train_direct_gbm(dataset, config, objective="quantile", quantile=q, final_train=False)
        frame = result.predictions.rename(columns={"y_pred": name})
        quantile_frames.append(
            frame[["forecast_origin", "target_timestamp", "horizon", "split", "y", name]]
        )

    key_cols = ["forecast_origin", "target_timestamp", "horizon", "split", "y"]
    intervals = reduce(lambda left, right: left.merge(right, on=key_cols, how="inner"), quantile_frames)
    intervals["method"] = "direct_quantile_gbm"
    intervals["lower"], intervals["upper"] = intervals[["lower", "upper"]].min(axis=1), intervals[
        ["lower", "upper"]
    ].max(axis=1)
    return intervals
