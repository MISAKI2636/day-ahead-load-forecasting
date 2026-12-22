from __future__ import annotations

import argparse

from load_forecasting.experiments import (
    run_ablations,
    run_baseline,
    run_data_audit,
    run_deep,
    run_dm_test,
    run_eda,
    run_gbm,
    run_intervals,
    run_preprocessing,
    run_statistical,
    run_visualizations,
)


def run_all(config_path: str | None = None) -> None:
    run_data_audit.run(config_path)
    run_preprocessing.run(config_path)
    run_baseline.run(config_path)
    run_eda.run(config_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step",
        nargs="?",
        default="all",
        choices=[
            "all",
            "audit",
            "preprocess",
            "baseline",
            "eda",
            "gbm",
            "intervals",
            "statistical",
            "lstm",
            "transformer",
            "deep",
            "dm",
            "ablations",
            "viz",
            "full",
        ],
    )
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    if args.step == "all":
        run_all(args.config)
    elif args.step == "audit":
        run_data_audit.run(args.config)
    elif args.step == "preprocess":
        run_preprocessing.run(args.config)
    elif args.step == "baseline":
        run_baseline.run(args.config)
    elif args.step == "eda":
        run_eda.run(args.config)
    elif args.step == "gbm":
        run_gbm.run(args.config)
    elif args.step == "intervals":
        run_intervals.run(args.config)
    elif args.step == "statistical":
        run_statistical.run(args.config)
    elif args.step == "lstm":
        run_deep.run(args.config, model_type="lstm")
    elif args.step == "transformer":
        run_deep.run(args.config, model_type="transformer")
    elif args.step == "deep":
        run_deep.run(args.config, model_type="lstm")
        run_deep.run(args.config, model_type="transformer")
    elif args.step == "dm":
        run_dm_test.run(args.config)
    elif args.step == "ablations":
        run_ablations.run(args.config)
    elif args.step == "viz":
        run_visualizations.run(args.config)
    elif args.step == "full":
        run_all(args.config)
        run_statistical.run(args.config)
        run_gbm.run(args.config)
        run_deep.run(args.config, model_type="lstm")
        run_deep.run(args.config, model_type="transformer")
        run_intervals.run(args.config)
        run_ablations.run(args.config)
        run_dm_test.run(args.config)
        run_visualizations.run(args.config)


if __name__ == "__main__":
    main()
