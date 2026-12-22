from __future__ import annotations

import argparse

import pandas as pd

from load_forecasting.config import load_config, resolve_project_path
from load_forecasting.data.preprocess import (
    aggregate_hourly_load,
    audit_raw_data,
    load_selected_clients,
    save_audit_outputs,
    save_hourly_load,
)
from load_forecasting.features.build_features import build_direct_model_dataset, save_model_dataset


def run(config_path: str | None = None) -> None:
    config = load_config(config_path)
    selected_path = resolve_project_path(config.data.selected_clients_path)
    if not selected_path.exists():
        summary, selected, profile = audit_raw_data(config)
        save_audit_outputs(summary, selected, profile, config)

    clients = load_selected_clients(config)
    hourly = aggregate_hourly_load(config, clients)
    hourly_path = save_hourly_load(hourly, config)
    dataset = build_direct_model_dataset(hourly, config)
    save_model_dataset(dataset, config)

    print(f"Hourly rows: {len(hourly)} -> {hourly_path}")
    print(f"Model rows: {len(dataset)}")
    if not dataset.empty:
        print(pd.DataFrame(dataset['split'].value_counts()).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()

