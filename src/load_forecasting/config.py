from __future__ import annotations

import json
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    raw_path: str = "electricityloaddiagrams20112014/LD2011_2014.txt"
    client_summary_path: str = "data/processed/client_summary.csv"
    selected_clients_path: str = "data/processed/selected_clients.csv"
    hourly_aggregate_path: str = "data/processed/hourly_aggregate.csv"
    model_dataset_path: str = "data/processed/model_dataset.csv"
    profile_path: str = "outputs/tables/data_profile.json"
    study_start: str = "2012-01-01 00:00:00"
    train_end: str = "2013-12-31 23:00:00"
    val_end: str = "2014-06-30 23:00:00"
    test_end: str = "2014-12-31 23:00:00"
    chunksize: int = 5000
    max_zero_ratio_after_start: float = 0.2
    max_consecutive_zero_hours: int = 720
    aggregate_mode: str = "hourly_total_kwh"


@dataclass
class FeatureConfig:
    forecast_hour: int = 0
    input_window_hours: int = 168
    horizon_hours: int = 24
    lags: list[int] = field(default_factory=lambda: [1, 2, 3, 24, 48, 72, 168, 336])
    rolling_windows: list[int] = field(default_factory=lambda: [6, 24, 168])


@dataclass
class ModelConfig:
    random_seed: int = 2026
    gbm_engine: str = "auto"
    use_train_val_for_final: bool = True
    statistical_alpha: float = 1.0
    deep_epochs: int = 40
    deep_batch_size: int = 64
    deep_learning_rate: float = 0.001
    deep_patience: int = 6
    deep_hidden_dim: int = 64
    lstm_layers: int = 1
    transformer_d_model: int = 64
    transformer_heads: int = 4
    transformer_layers: int = 2
    dropout: float = 0.1
    device: str = "auto"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    models: ModelConfig = field(default_factory=ModelConfig)


def resolve_project_path(path: str | Path, root: Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (root or PROJECT_ROOT) / candidate


def load_config(path: str | Path | None = None) -> Config:
    config = Config()
    config_path = resolve_project_path(path or "configs/default.json")
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as fh:
            values = json.load(fh)
        _update_dataclass(config, values)
    return config


def _update_dataclass(target: Any, values: dict[str, Any]) -> None:
    for key, value in values.items():
        current = getattr(target, key)
        if is_dataclass(current) and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            setattr(target, key, value)


def ensure_parent(path: str | Path) -> Path:
    resolved = resolve_project_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved
