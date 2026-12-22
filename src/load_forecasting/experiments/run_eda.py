from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf

from load_forecasting.config import ensure_parent, load_config, resolve_project_path


def run(config_path: str | None = None) -> None:
    config = load_config(config_path)
    hourly_path = resolve_project_path(config.data.hourly_aggregate_path)
    summary_path = resolve_project_path(config.data.client_summary_path)
    selected_path = resolve_project_path(config.data.selected_clients_path)

    hourly = pd.read_csv(hourly_path, parse_dates=["timestamp"])
    summary = pd.read_csv(summary_path, parse_dates=["first_nonzero_at", "last_nonzero_at"])
    selected = pd.read_csv(selected_path, parse_dates=["first_nonzero_at", "last_nonzero_at"])

    figure_dir = resolve_project_path("outputs/figures")
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    _plot_hourly_overview(hourly, figure_dir / "hourly_load_overview.png")
    _plot_daily_profile(hourly, figure_dir / "average_daily_profile.png")
    _plot_weekly_profile(hourly, figure_dir / "average_weekly_profile.png")
    _plot_client_start_hist(summary, selected, figure_dir / "client_first_nonzero_hist.png")
    _plot_zero_ratio_hist(summary, selected, figure_dir / "client_zero_ratio_hist.png")
    _plot_acf(hourly, figure_dir / "acf_14_days.png")
    print(f"EDA figures saved to {figure_dir}")


def _plot_hourly_overview(hourly: pd.DataFrame, path: Path) -> None:
    frame = hourly.dropna(subset=["load"]).copy()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(frame["timestamp"], frame["load"], linewidth=0.6)
    ax.set_title("Hourly Aggregate Load")
    ax.set_xlabel("Time")
    ax.set_ylabel("Load")
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_daily_profile(hourly: pd.DataFrame, path: Path) -> None:
    frame = hourly.dropna(subset=["load"]).copy()
    frame["hour"] = frame["timestamp"].dt.hour
    profile = frame.groupby("hour", as_index=False)["load"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.lineplot(data=profile, x="hour", y="load", marker="o", ax=ax)
    ax.set_title("Average Intraday Load")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Mean load")
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_weekly_profile(hourly: pd.DataFrame, path: Path) -> None:
    frame = hourly.dropna(subset=["load"]).copy()
    frame["hour_of_week"] = frame["timestamp"].dt.dayofweek * 24 + frame["timestamp"].dt.hour
    profile = frame.groupby("hour_of_week", as_index=False)["load"].mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=profile, x="hour_of_week", y="load", ax=ax)
    ax.set_title("Average Weekly Load")
    ax.set_xlabel("Hour of week")
    ax.set_ylabel("Mean load")
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_client_start_hist(summary: pd.DataFrame, selected: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(summary["first_nonzero_at"].dropna(), bins=40, alpha=0.55, label="all clients")
    ax.hist(selected["first_nonzero_at"].dropna(), bins=40, alpha=0.75, label="selected clients")
    ax.set_title("Client First Nonzero Timestamp")
    ax.set_xlabel("First nonzero time")
    ax.set_ylabel("Client count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_zero_ratio_hist(summary: pd.DataFrame, selected: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(summary["zero_ratio_after_start"].dropna(), bins=40, alpha=0.55, label="all clients")
    ax.hist(selected["zero_ratio_after_start"].dropna(), bins=40, alpha=0.75, label="selected clients")
    ax.set_title("Zero Ratio After Study Start")
    ax.set_xlabel("Zero ratio")
    ax.set_ylabel("Client count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_acf(hourly: pd.DataFrame, path: Path) -> None:
    series = hourly.set_index("timestamp")["load"].asfreq("h").dropna()
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_acf(series, lags=24 * 14, ax=ax, zero=False)
    ax.set_title("Autocorrelation up to 14 Days")
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
