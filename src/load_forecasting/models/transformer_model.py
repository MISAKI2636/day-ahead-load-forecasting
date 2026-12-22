from __future__ import annotations

import math


try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


def require_torch() -> None:
    if torch is None:
        raise ImportError("torch is not installed. Install requirements-optional.txt before training Transformer models.")


if torch is not None:

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 512) -> None:
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x):
            return x + self.pe[:, : x.size(1), :]


    class LoadTransformer(nn.Module):
        def __init__(
            self,
            input_dim: int,
            d_model: int = 64,
            nhead: int = 4,
            num_layers: int = 2,
            horizon: int = 24,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.input_projection = nn.Linear(input_dim, d_model)
            self.position = PositionalEncoding(d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.head = nn.Linear(d_model, horizon)

        def forward(self, x):
            encoded = self.encoder(self.position(self.input_projection(x)))
            pooled = encoded.mean(dim=1)
            return self.head(pooled)

else:

    class LoadTransformer:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            require_torch()

