from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from load_forecasting.config import Config, ensure_parent, resolve_project_path
from load_forecasting.data.load_raw import TIMESTAMP_COLUMN, read_client_columns, read_raw_chunks


def audit_raw_data(config: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    raw_path = resolve_project_path(config.data.raw_path)
    clients = read_client_columns(raw_path)
    n_clients = len(clients)
    study_start = np.datetime64(pd.Timestamp(config.data.study_start), "ns")

    first_nonzero = np.full(n_clients, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    last_nonzero = np.full(n_clients, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    zero_count_all = np.zeros(n_clients, dtype=np.int64)
    zero_count_study = np.zeros(n_clients, dtype=np.int64)
    sum_study = np.zeros(n_clients, dtype=np.float64)
    sumsq_study = np.zeros(n_clients, dtype=np.float64)
    max_study = np.full(n_clients, np.nan, dtype=np.float64)
    current_zero_run = np.zeros(n_clients, dtype=np.int32)
    max_zero_run = np.zeros(n_clients, dtype=np.int32)

    row_count = 0
    study_count = 0
    first_time: pd.Timestamp | None = None
    last_time: pd.Timestamp | None = None
    previous_time: np.datetime64 | None = None
    irregular_interval_count = 0
    min_delta_minutes: int | None = None
    max_delta_minutes: int | None = None

    for chunk in read_raw_chunks(raw_path, chunksize=config.data.chunksize):
        times = chunk[TIMESTAMP_COLUMN].to_numpy(dtype="datetime64[ns]")
        values = chunk[clients].to_numpy(dtype=np.float64, copy=False)
        valid_time_mask = ~np.isnat(times)

        if valid_time_mask.any():
            valid_times = times[valid_time_mask]
            if first_time is None:
                first_time = pd.Timestamp(valid_times[0])
            last_time = pd.Timestamp(valid_times[-1])
            interval_times = valid_times
            if previous_time is not None:
                interval_times = np.concatenate(([previous_time], interval_times))
            if interval_times.size > 1:
                deltas = np.diff(interval_times).astype("timedelta64[m]").astype(np.int64)
                irregular_interval_count += int((deltas != 15).sum())
                min_delta = int(np.min(deltas))
                max_delta = int(np.max(deltas))
                min_delta_minutes = min_delta if min_delta_minutes is None else min(min_delta_minutes, min_delta)
                max_delta_minutes = max_delta if max_delta_minutes is None else max(max_delta_minutes, max_delta)
            previous_time = valid_times[-1]

        nonzero = values > 0
        any_nonzero = nonzero.any(axis=0)
        unresolved = np.isnat(first_nonzero) & any_nonzero
        for col_idx in np.flatnonzero(unresolved):
            first_pos = int(np.argmax(nonzero[:, col_idx]))
            first_nonzero[col_idx] = times[first_pos]
        for col_idx in np.flatnonzero(any_nonzero):
            last_pos = values.shape[0] - 1 - int(np.argmax(nonzero[::-1, col_idx]))
            last_nonzero[col_idx] = times[last_pos]

        row_count += values.shape[0]
        zero_count_all += np.equal(values, 0).sum(axis=0)

        study_mask = (times >= study_start) & valid_time_mask
        if study_mask.any():
            study_values = values[study_mask]
            study_count += study_values.shape[0]
            zero_matrix = np.equal(study_values, 0)
            zero_count_study += zero_matrix.sum(axis=0)
            sum_study += np.nansum(study_values, axis=0)
            sumsq_study += np.nansum(study_values * study_values, axis=0)
            chunk_max = np.nanmax(study_values, axis=0)
            max_study = np.where(np.isnan(max_study), chunk_max, np.maximum(max_study, chunk_max))
            for zero_row in zero_matrix:
                current_zero_run = np.where(zero_row, current_zero_run + 1, 0)
                max_zero_run = np.maximum(max_zero_run, current_zero_run)

    mean_study = np.divide(sum_study, study_count, out=np.full(n_clients, np.nan), where=study_count > 0)
    variance = np.divide(sumsq_study, study_count, out=np.full(n_clients, np.nan), where=study_count > 0)
    std_study = np.sqrt(np.maximum(variance - mean_study * mean_study, 0))

    summary = pd.DataFrame(
        {
            "client_id": clients,
            "first_nonzero_at": pd.to_datetime(first_nonzero),
            "last_nonzero_at": pd.to_datetime(last_nonzero),
            "zero_ratio_all": zero_count_all / max(row_count, 1),
            "zero_ratio_after_start": zero_count_study / max(study_count, 1),
            "mean_after_start": mean_study,
            "std_after_start": std_study,
            "max_after_start": max_study,
            "max_consecutive_zero_hours": max_zero_run / 4.0,
        }
    )

    selected = select_fixed_clients(summary, config)
    profile = {
        "raw_path": str(raw_path),
        "row_count": int(row_count),
        "client_count": int(n_clients),
        "selected_client_count": int(len(selected)),
        "first_timestamp": first_time.isoformat() if first_time is not None else None,
        "last_timestamp": last_time.isoformat() if last_time is not None else None,
        "min_delta_minutes": min_delta_minutes,
        "max_delta_minutes": max_delta_minutes,
        "irregular_interval_count": int(irregular_interval_count),
        "study_start": config.data.study_start,
        "train_end": config.data.train_end,
        "val_end": config.data.val_end,
        "test_end": config.data.test_end,
        "max_zero_ratio_after_start": config.data.max_zero_ratio_after_start,
        "max_consecutive_zero_hours": config.data.max_consecutive_zero_hours,
    }
    return summary, selected, profile


def select_fixed_clients(summary: pd.DataFrame, config: Config) -> pd.DataFrame:
    study_start = pd.Timestamp(config.data.study_start)
    eligible = (
        summary["first_nonzero_at"].notna()
        & (summary["first_nonzero_at"] <= study_start)
        & (summary["zero_ratio_after_start"] <= config.data.max_zero_ratio_after_start)
        & (summary["max_consecutive_zero_hours"] <= config.data.max_consecutive_zero_hours)
        & (summary["max_after_start"] > 0)
    )
    return summary.loc[eligible].copy().sort_values("client_id").reset_index(drop=True)


def save_audit_outputs(
    summary: pd.DataFrame,
    selected: pd.DataFrame,
    profile: dict[str, object],
    config: Config,
) -> None:
    summary_path = ensure_parent(config.data.client_summary_path)
    selected_path = ensure_parent(config.data.selected_clients_path)
    profile_path = ensure_parent(config.data.profile_path)
    summary.to_csv(summary_path, index=False, encoding="utf-8")
    selected.to_csv(selected_path, index=False, encoding="utf-8")
    with profile_path.open("w", encoding="utf-8") as fh:
        json.dump(profile, fh, ensure_ascii=False, indent=2)


def load_selected_clients(config: Config) -> list[str]:
    selected_path = resolve_project_path(config.data.selected_clients_path)
    if not selected_path.exists():
        raise FileNotFoundError(
            f"Selected client file not found: {selected_path}. Run the audit step first."
        )
    selected = pd.read_csv(selected_path)
    return selected["client_id"].astype(str).tolist()


def aggregate_hourly_load(config: Config, clients: Iterable[str]) -> pd.DataFrame:
    raw_path = resolve_project_path(config.data.raw_path)
    clients = list(clients)
    if not clients:
        raise ValueError("No clients were selected for hourly aggregation.")

    parts: list[pd.DataFrame] = []
    usecols = [TIMESTAMP_COLUMN, *clients]
    for chunk in read_raw_chunks(raw_path, chunksize=config.data.chunksize, usecols=usecols):
        timestamps = chunk[TIMESTAMP_COLUMN]
        hour_start = (timestamps - pd.Timedelta(minutes=15)).dt.floor("h")
        power_sum_kw = chunk[clients].sum(axis=1).astype("float64")
        part = pd.DataFrame(
            {
                "timestamp": hour_start,
                "interval_energy_kwh": power_sum_kw / 4.0,
                "power_sum_kw": power_sum_kw,
                "n_intervals": 1,
            }
        )
        part = part.dropna(subset=["timestamp"]).groupby("timestamp", as_index=True).sum()
        parts.append(part)

    hourly = pd.concat(parts).groupby(level=0).sum().sort_index()
    if config.data.aggregate_mode == "hourly_total_kwh":
        hourly["load"] = hourly["interval_energy_kwh"]
        hourly["unit"] = "kWh"
    elif config.data.aggregate_mode == "hourly_mean_kw":
        hourly["load"] = hourly["power_sum_kw"] / hourly["n_intervals"].replace(0, np.nan)
        hourly["unit"] = "kW"
    else:
        raise ValueError(f"Unknown aggregate_mode: {config.data.aggregate_mode}")

    full_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    hourly = hourly.reindex(full_index)
    hourly.index.name = "timestamp"
    hourly["n_intervals"] = hourly["n_intervals"].fillna(0).astype(int)
    hourly["dst_or_missing_flag"] = hourly["n_intervals"].ne(4).astype(int)
    hourly["unit"] = hourly["unit"].ffill().bfill()
    hourly = hourly.reset_index()
    return hourly[["timestamp", "load", "unit", "n_intervals", "dst_or_missing_flag"]]


def save_hourly_load(hourly: pd.DataFrame, config: Config) -> Path:
    output_path = ensure_parent(config.data.hourly_aggregate_path)
    hourly.to_csv(output_path, index=False, encoding="utf-8")
    return output_path

