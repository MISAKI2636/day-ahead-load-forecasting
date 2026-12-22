from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

from load_forecasting.config import Config
from load_forecasting.features.sequence_dataset import SequenceData, build_sequence_data
from load_forecasting.models.lstm_model import LoadLSTM, require_torch as require_lstm_torch
from load_forecasting.models.transformer_model import LoadTransformer, require_torch as require_transformer_torch


@dataclass
class DeepTrainResult:
    predictions: pd.DataFrame
    history: pd.DataFrame
    feature_names: list[str]
    model_name: str


def train_deep_forecaster(
    hourly: pd.DataFrame,
    config: Config,
    model_type: str,
    input_window_hours: int | None = None,
) -> DeepTrainResult:
    torch, nn, DataLoader, TensorDataset = _require_torch(model_type)
    _set_random_seed(config.models.random_seed, torch)
    torch.set_num_threads(1)
    device = _select_device(config.models.device, torch)
    sequence_data = build_sequence_data(hourly, config, input_window_hours=input_window_hours)
    model_name = f"{model_type}_{input_window_hours or config.features.input_window_hours}h"

    train_idx = sequence_data.metadata.index[sequence_data.metadata["split"].eq("train")].to_numpy()
    val_idx = sequence_data.metadata.index[sequence_data.metadata["split"].eq("val")].to_numpy()
    test_idx = sequence_data.metadata.index[sequence_data.metadata["split"].eq("test")].to_numpy()

    train_loader = _make_loader(sequence_data, train_idx, config.models.deep_batch_size, True, torch, DataLoader, TensorDataset)
    val_loader = _make_loader(sequence_data, val_idx, config.models.deep_batch_size, False, torch, DataLoader, TensorDataset)

    input_dim = sequence_data.x.shape[-1]
    horizon = sequence_data.y_scaled.shape[-1]
    model = _make_deep_model(model_type, input_dim, horizon, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.models.deep_learning_rate)
    criterion = nn.MSELoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    patience_left = config.models.deep_patience
    history_rows: list[dict[str, float]] = []

    for epoch in range(1, config.models.deep_epochs + 1):
        train_loss = _train_one_epoch(model, train_loader, optimizer, criterion, device, torch)
        val_loss = _evaluate_loss(model, val_loader, criterion, device, torch)
        history_rows.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_left = config.models.deep_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    eval_idx = np.concatenate([val_idx, test_idx])
    predictions = _predict_long(model, sequence_data, eval_idx, model_name, device, torch)
    history = pd.DataFrame(history_rows)
    return DeepTrainResult(
        predictions=predictions,
        history=history,
        feature_names=sequence_data.feature_names,
        model_name=model_name,
    )


def _require_torch(model_type: str):
    if model_type == "lstm":
        require_lstm_torch()
    elif model_type == "transformer":
        require_transformer_torch()
    else:
        raise ValueError(f"Unknown deep model type: {model_type}")

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    return torch, nn, DataLoader, TensorDataset


def _set_random_seed(seed: int, torch) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(device_setting: str, torch):
    if device_setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_setting)


def _make_deep_model(model_type: str, input_dim: int, horizon: int, config: Config):
    if model_type == "lstm":
        return LoadLSTM(
            input_dim=input_dim,
            hidden_dim=config.models.deep_hidden_dim,
            num_layers=config.models.lstm_layers,
            horizon=horizon,
            dropout=config.models.dropout,
        )
    return LoadTransformer(
        input_dim=input_dim,
        d_model=config.models.transformer_d_model,
        nhead=config.models.transformer_heads,
        num_layers=config.models.transformer_layers,
        horizon=horizon,
        dropout=config.models.dropout,
    )


def _make_loader(
    data: SequenceData,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    torch,
    DataLoader,
    TensorDataset,
):
    dataset = TensorDataset(
        torch.tensor(data.x[indices], dtype=torch.float32),
        torch.tensor(data.y_scaled[indices], dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _train_one_epoch(model, loader, optimizer, criterion, device, torch) -> float:
    model.train()
    losses = []
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x_batch), y_batch)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def _evaluate_loss(model, loader, criterion, device, torch) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            loss = criterion(model(x_batch), y_batch)
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def _predict_long(model, data: SequenceData, indices: np.ndarray, model_name: str, device, torch) -> pd.DataFrame:
    model.eval()
    x_tensor = torch.tensor(data.x[indices], dtype=torch.float32).to(device)
    with torch.no_grad():
        pred_scaled = model(x_tensor).detach().cpu().numpy()
    pred_raw = data.inverse_transform(pred_scaled)
    rows: list[dict[str, object]] = []
    for local_pos, sample_idx in enumerate(indices):
        origin = pd.Timestamp(data.metadata.loc[sample_idx, "forecast_origin"])
        split = data.metadata.loc[sample_idx, "split"]
        for horizon, target_ts in enumerate(pd.date_range(origin, periods=data.y_raw.shape[1], freq="h"), start=1):
            rows.append(
                {
                    "forecast_origin": origin,
                    "target_timestamp": target_ts,
                    "horizon": horizon,
                    "split": split,
                    "y": float(data.y_raw[sample_idx, horizon - 1]),
                    "y_pred": float(pred_raw[local_pos, horizon - 1]),
                    "model": model_name,
                }
            )
    return pd.DataFrame(rows)

