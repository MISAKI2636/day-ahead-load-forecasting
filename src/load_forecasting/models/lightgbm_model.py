from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from sklearn.ensemble import HistGradientBoostingRegressor

from load_forecasting.config import Config
from load_forecasting.features.build_features import feature_columns


try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None


@dataclass
class DirectGBMResult:
    predictions: pd.DataFrame
    engine: str


def train_direct_gbm(
    dataset: pd.DataFrame,
    config: Config,
    objective: str = "regression",
    quantile: float | None = None,
    final_train: bool | None = None,
    selected_features: list[str] | None = None,
    model_name: str | None = None,
) -> DirectGBMResult:
    final_train = config.models.use_train_val_for_final if final_train is None else final_train
    engine = _select_engine(config.models.gbm_engine)
    features = selected_features or feature_columns(dataset)
    train_splits = ["train", "val"] if final_train else ["train"]
    train_data = dataset[dataset["split"].isin(train_splits)].copy()
    predict_splits = ["test"] if final_train else ["val", "test"]
    predict_data = dataset[dataset["split"].isin(predict_splits)].copy()

    frames = []
    for horizon, train_h in train_data.groupby("horizon"):
        pred_h = predict_data[predict_data["horizon"] == horizon].copy()
        if pred_h.empty:
            continue
        model = _make_model(engine, config, objective=objective, quantile=quantile)
        model.fit(train_h[features], train_h["y"])
        pred_h["y_pred"] = model.predict(pred_h[features])
        pred_h["model"] = model_name or _model_name(engine, objective, quantile)
        frames.append(pred_h[["forecast_origin", "target_timestamp", "horizon", "split", "y", "y_pred", "model"]])

    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return DirectGBMResult(predictions=predictions, engine=engine)


def _select_engine(requested: str) -> str:
    requested = requested.lower()
    if requested == "lightgbm":
        if lgb is None:
            raise ImportError("lightgbm is not installed. Install requirements-optional.txt or use engine='sklearn'.")
        return "lightgbm"
    if requested == "sklearn":
        return "sklearn"
    if requested == "auto":
        return "lightgbm" if lgb is not None else "sklearn"
    raise ValueError(f"Unknown GBM engine: {requested}")


def _make_model(engine: str, config: Config, objective: str, quantile: float | None):
    seed = config.models.random_seed
    if engine == "lightgbm":
        params = {
            "n_estimators": 500,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "random_state": seed,
            "n_jobs": -1,
        }
        if objective == "quantile":
            params.update({"objective": "quantile", "alpha": float(quantile)})
        else:
            params.update({"objective": "regression"})
        return lgb.LGBMRegressor(**params)

    if objective == "quantile":
        return HistGradientBoostingRegressor(
            loss="quantile",
            quantile=float(quantile),
            max_iter=250,
            learning_rate=0.05,
            random_state=seed,
        )
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=250,
        learning_rate=0.05,
        random_state=seed,
    )


def _model_name(engine: str, objective: str, quantile: float | None) -> str:
    if objective == "quantile":
        return f"{engine}_q{quantile:.3f}"
    return f"{engine}_direct_gbm"
