from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype


TIMESTAMP_COLUMN = "timestamp"


def read_raw_columns(raw_path: str | Path) -> list[str]:
    columns = pd.read_csv(raw_path, sep=";", nrows=0, encoding="utf-8").columns.tolist()
    columns[0] = TIMESTAMP_COLUMN
    return columns


def read_client_columns(raw_path: str | Path) -> list[str]:
    return read_raw_columns(raw_path)[1:]


def read_raw_chunks(
    raw_path: str | Path,
    chunksize: int = 5000,
    usecols: Sequence[str] | None = None,
) -> Iterator[pd.DataFrame]:
    raw_columns = pd.read_csv(raw_path, sep=";", nrows=0, encoding="utf-8").columns.tolist()
    timestamp_name = raw_columns[0]
    if usecols is not None:
        pandas_usecols = [timestamp_name if col == TIMESTAMP_COLUMN else col for col in usecols]
    else:
        pandas_usecols = None

    reader = pd.read_csv(
        raw_path,
        sep=";",
        decimal=",",
        quotechar='"',
        encoding="utf-8",
        chunksize=chunksize,
        usecols=pandas_usecols,
        low_memory=False,
    )

    for chunk in reader:
        chunk = chunk.rename(columns={chunk.columns[0]: TIMESTAMP_COLUMN})
        chunk[TIMESTAMP_COLUMN] = pd.to_datetime(chunk[TIMESTAMP_COLUMN], errors="coerce")
        value_cols = [col for col in chunk.columns if col != TIMESTAMP_COLUMN]
        for col in value_cols:
            if not is_numeric_dtype(chunk[col]):
                chunk[col] = pd.to_numeric(
                    chunk[col].astype(str).str.replace(",", ".", regex=False),
                    errors="coerce",
                )
        if value_cols:
            chunk[value_cols] = chunk[value_cols].astype("float32")
        yield chunk

