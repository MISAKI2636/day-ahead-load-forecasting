from __future__ import annotations

import argparse

from load_forecasting.config import load_config
from load_forecasting.data.preprocess import audit_raw_data, save_audit_outputs


def run(config_path: str | None = None) -> None:
    config = load_config(config_path)
    summary, selected, profile = audit_raw_data(config)
    save_audit_outputs(summary, selected, profile, config)
    print(f"Raw rows: {profile['row_count']}")
    print(f"Raw clients: {profile['client_count']}")
    print(f"Selected clients: {profile['selected_client_count']}")
    print(f"Time range: {profile['first_timestamp']} -> {profile['last_timestamp']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()

