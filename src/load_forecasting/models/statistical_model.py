from __future__ import annotations

import math

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from load_forecasting.config import Config


def fourier_terms(index: pd.DatetimeIndex, period: int, order: int, prefix: str) -> pd.DataFrame:
    elapsed_hours = (index - index[0]) / pd.Timedelta(hours=1)
    data = {}
    for k in range(1, order + 1):
        angle = 2 * math.pi * k * elapsed_hours / period
        data[f"{prefix}_sin_{k}"] = pd.Series(angle, index=index).map(math.sin)
        data[f"{prefix}_cos_{k}"] = pd.Series(angle, index=index).map(math.cos)
    return pd.DataFrame(data, index=index)


def harmonic_exog(index: pd.DatetimeIndex, daily_order: int = 3, weekly_order: int = 3) -> pd.DataFrame:
    daily = fourier_terms(index, period=24, order=daily_order, prefix="daily")
    weekly = fourier_terms(index, period=168, order=weekly_order, prefix="weekly")
    return pd.concat([daily, weekly], axis=1)


def fit_dynamic_harmonic_arima(
    series: pd.Series,
    daily_order: int = 3,
    weekly_order: int = 3,
    arima_order: tuple[int, int, int] = (1, 0, 1),
):
    y = series.sort_index().asfreq("h").dropna()
    exog = harmonic_exog(y.index, daily_order=daily_order, weekly_order=weekly_order)
    model = SARIMAX(
        y,
        exog=exog,
        order=arima_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


def harmonic_regression_features(dataset: pd.DataFrame) -> list[str]:
    preferred = [
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_24",
        "lag_48",
        "lag_72",
        "lag_168",
        "lag_336",
        "diff_1",
        "diff_24",
        "load_minus_roll_mean_24",
        "origin_dow_sin",
        "origin_dow_cos",
        "origin_doy_sin",
        "origin_doy_cos",
        "target_hour_sin",
        "target_hour_cos",
        "target_dow_sin",
        "target_dow_cos",
        "target_doy_sin",
        "target_doy_cos",
        "target_is_weekend",
        "target_is_holiday_pt",
        "target_is_dst_transition",
    ]
    return [col for col in preferred if col in dataset.columns]


def train_direct_harmonic_regression(
    dataset: pd.DataFrame,
    config: Config,
    final_train: bool | None = None,
) -> pd.DataFrame:
    final_train = config.models.use_train_val_for_final if final_train is None else final_train
    features = harmonic_regression_features(dataset)
    train_splits = ["train", "val"] if final_train else ["train"]
    predict_splits = ["test"] if final_train else ["val", "test"]
    train_data = dataset[dataset["split"].isin(train_splits)].copy()
    predict_data = dataset[dataset["split"].isin(predict_splits)].copy()
    frames = []

    for horizon, train_h in train_data.groupby("horizon"):
        pred_h = predict_data[predict_data["horizon"] == horizon].copy()
        if pred_h.empty:
            continue
        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=config.models.statistical_alpha),
        )
        model.fit(train_h[features], train_h["y"])
        pred_h["y_pred"] = model.predict(pred_h[features])
        pred_h["model"] = "dynamic_harmonic_ridge"
        frames.append(pred_h[["forecast_origin", "target_timestamp", "horizon", "split", "y", "y_pred", "model"]])

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
