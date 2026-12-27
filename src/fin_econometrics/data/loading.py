"""Read local files into :class:`~fin_econometrics.data.Dataset` objects."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from fin_econometrics.data.dataset import Dataset, Provenance, _now, file_sha256
from fin_econometrics.utils.exceptions import DataError

_READERS: dict[str, Callable[..., Any]] = {
    ".csv": pd.read_csv,
    ".xlsx": pd.read_excel,
    ".parquet": pd.read_parquet,
    ".json": pd.read_json,
}


def load(
    path: str | Path,
    *,
    date_columns: Sequence[str] = (),
    date_format: str | None = None,
    index: str | Sequence[str] | None = None,
    description: str = "",
    **reader_options: Any,
) -> Dataset:
    """Load a CSV, Excel (.xlsx), Parquet or JSON file with its provenance.

    Parameters
    ----------
    path
        Local file. The format follows from the suffix.
    date_columns
        Columns to convert to datetime. Conversion is strict: an unparseable date is an
        error rather than a silent missing value. Numbers such as 20240131 need
        ``date_format``, because pandas would read them as nanoseconds since 1970.
    date_format
        ``strftime`` format, for example ``"%Y%m%d"``. Recommended whenever the format
        is ambiguous, such as 01/02/2020.
    index
        Column(s) to use as the index.
    description
        Free text stored in the provenance record (vendor, licence, extraction date).
    **reader_options
        Passed to the pandas reader, for example ``sheet_name`` or ``encoding``.
        Identifier columns with leading zeros need ``dtype={"stkcd": str}``.
    """
    source = Path(path)
    if not source.is_file():
        raise DataError(f"file not found: {source}")
    reader = _READERS.get(source.suffix.lower())
    if reader is None:
        raise DataError(f"unsupported file type {source.suffix!r}; supported: {sorted(_READERS)}")
    frame = reader(source, **reader_options)
    if not isinstance(frame, pd.DataFrame):
        raise DataError(
            f"{source.name} was read as {type(frame).__name__}. For Excel files select one "
            "sheet with sheet_name."
        )
    for column in date_columns:
        if column not in frame.columns:
            raise DataError(f"date column {column!r} not found; available: {list(frame.columns)}")
        try:
            values = frame[column]
            if pd.api.types.is_numeric_dtype(values):
                if date_format is None:
                    raise DataError(
                        f"{column!r} holds numbers such as {values.dropna().iloc[:1].tolist()}; "
                        "state their meaning with date_format, for example '%Y%m%d' or '%Y'"
                    )
                values = values.astype("Int64").astype("string")
            frame[column] = pd.to_datetime(values, format=date_format)
        except (ValueError, TypeError) as error:
            raise DataError(f"cannot parse dates in {column!r}: {error}") from error
    provenance = Provenance(
        source=str(source),
        loaded_at=_now(),
        n_rows=len(frame),
        n_columns=frame.shape[1],
        sha256=file_sha256(source),
        description=description,
    )
    if index is not None:
        frame = frame.set_index([index] if isinstance(index, str) else list(index))
        if frame.index.nlevels == 1:
            frame = frame.sort_index()
    return Dataset(frame, provenance)
