from __future__ import annotations


try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


def require_torch() -> None:
    if torch is None:
        raise ImportError("torch is not installed. Install requirements-optional.txt before training LSTM models.")


if torch is not None:

    class LoadLSTM(nn.Module):
        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            num_layers: int = 1,
            horizon: int = 24,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            lstm_dropout = dropout if num_layers > 1 else 0.0
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=lstm_dropout,
                batch_first=True,
            )
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(hidden_dim, horizon)

        def forward(self, x):
            output, _ = self.lstm(x)
            last_state = output[:, -1, :]
            return self.head(self.dropout(last_state))

else:

    class LoadLSTM:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            require_torch()

