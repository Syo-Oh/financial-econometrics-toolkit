"""Datasets that remember where they came from and what was done to them."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Concatenate, Literal, ParamSpec

import pandas as pd

from fin_econometrics.utils.exceptions import DataError

P = ParamSpec("P")
Stage = Literal["raw", "interim", "processed", "final"]
STAGES: tuple[Stage, ...] = ("raw", "interim", "processed", "final")


@dataclass(frozen=True)
class Provenance:
    """Origin of a dataset."""

    source: str
    loaded_at: str
    n_rows: int
    n_columns: int
    sha256: str | None = None
    description: str = ""


@dataclass(frozen=True)
class TransformationStep:
    """One recorded operation, with its effect on the number of rows."""

    operation: str
    parameters: Mapping[str, Any]
    rows_before: int
    rows_after: int


@dataclass(frozen=True)
class Dataset:
    """A DataFrame plus its provenance and transformation history.

    The class is immutable: :meth:`apply` returns a new dataset, and the function
    receives a copy, so the data you started from cannot change behind your back.
    """

    frame: pd.DataFrame
    provenance: Provenance
    steps: tuple[TransformationStep, ...] = ()

    @classmethod
    def from_frame(
        cls, frame: pd.DataFrame, *, source: str = "in-memory DataFrame", description: str = ""
    ) -> Dataset:
        """Wrap an existing DataFrame. The frame is copied."""
        if not isinstance(frame, pd.DataFrame):
            raise DataError(f"expected a pandas DataFrame, got {type(frame).__name__}")
        provenance = Provenance(source, _now(), *frame.shape, description=description)
        return cls(frame.copy(), provenance)

    def apply(
        self,
        function: Callable[Concatenate[pd.DataFrame, P], pd.DataFrame],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> Dataset:
        """Run ``function(frame, *args, **kwargs)`` and record it as a step."""
        result = function(self.frame.copy(), *args, **kwargs)
        name = getattr(function, "__name__", repr(function))
        if not isinstance(result, pd.DataFrame):
            raise DataError(f"{name} returned {type(result).__name__}, not a DataFrame")
        parameters: dict[str, Any] = dict(kwargs)
        if args:
            parameters["args"] = list(args)
        step = TransformationStep(name, parameters, len(self.frame), len(result))
        return replace(self, frame=result, steps=(*self.steps, step))

    def history(self) -> pd.DataFrame:
        """Return the transformation log as a table."""
        columns = ["operation", "parameters", "rows_before", "rows_after"]
        return pd.DataFrame([asdict(step) for step in self.steps], columns=columns)

    def metadata(self) -> dict[str, Any]:
        """Return provenance and history as plain JSON-compatible data."""
        return {
            "provenance": asdict(self.provenance),
            "steps": [asdict(step) for step in self.steps],
            "columns": {str(name): str(dtype) for name, dtype in self.frame.dtypes.items()},
        }


@dataclass(frozen=True)
class DataStore:
    """Folder layout that keeps raw, interim, processed and final data apart."""

    root: Path

    def __init__(self, root: str | Path) -> None:
        object.__setattr__(self, "root", Path(root))

    def path(self, stage: Stage, name: str) -> Path:
        """Location of a dataset called ``name`` in ``stage``."""
        if stage not in STAGES:
            raise DataError(f"unknown stage {stage!r}; choose one of {STAGES}")
        if Path(name).name != name:
            raise DataError(f"name must be a plain file name, got {name!r}")
        return self.root / stage / name

    def save(self, dataset: Dataset, stage: Stage, name: str, *, overwrite: bool = False) -> Path:
        """Write ``name.parquet`` and ``name.meta.json``.

        Raw data are what you received from the source, so this method refuses to write
        there. Existing files are only replaced with ``overwrite=True``.
        """
        if stage == "raw":
            raise DataError("the raw stage is read-only: copy source files there by hand")
        target = self.path(stage, f"{name}.parquet")
        if target.exists() and not overwrite:
            raise DataError(f"{target} exists; pass overwrite=True to replace it")
        target.parent.mkdir(parents=True, exist_ok=True)
        dataset.frame.to_parquet(target)
        metadata = dataset.metadata() | {"saved_at": _now(), "sha256": file_sha256(target)}
        target.with_suffix(".meta.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        return target

    def load(self, stage: Stage, name: str) -> Dataset:
        """Read a dataset saved by :meth:`save`, including its history."""
        target = self.path(stage, f"{name}.parquet")
        if not target.exists():
            raise DataError(f"{target} does not exist")
        metadata = json.loads(target.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if metadata["sha256"] != file_sha256(target):
            raise DataError(f"{target} was modified after it was saved (checksum mismatch)")
        return Dataset(
            pd.read_parquet(target),
            Provenance(**metadata["provenance"]),
            tuple(TransformationStep(**step) for step in metadata["steps"]),
        )


def file_sha256(path: Path) -> str:
    """Checksum of a file, used to detect silent changes in source data."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
