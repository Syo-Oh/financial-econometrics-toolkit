"""Record what is needed to reproduce a numerical experiment."""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

_TRACKED_PACKAGES = (
    "fin-econometrics",
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "linearmodels",
    "arch",
    "diff-diff",
    "rdrobust",
    "rddensity",
)


def _package_versions() -> dict[str, str]:
    versions = {}
    for package in _TRACKED_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def _git_state() -> dict[str, Any]:
    """Return the commit of the working directory, or an empty dict outside Git."""

    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=10
        )
        return completed.stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {}


def _to_json(value: Any) -> Any:
    """Keep numbers from NumPy as numbers; anything else unknown to JSON becomes text."""
    if isinstance(value, np.generic):
        return value.item()
    return value.tolist() if isinstance(value, np.ndarray) else str(value)


@dataclass(frozen=True)
class ExperimentRecord:
    """Seed, settings and software environment of one experiment."""

    name: str
    seed: int
    settings: Mapping[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    python: str = field(default_factory=platform.python_version)
    platform: str = field(default_factory=platform.platform)
    packages: Mapping[str, str] = field(default_factory=_package_versions)
    git: Mapping[str, Any] = field(default_factory=_git_state)

    def rng(self) -> np.random.Generator:
        """Return a fresh generator started from the recorded seed."""
        return np.random.default_rng(self.seed)

    def save(self, path: str | Path) -> Path:
        """Write the record as JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False, default=_to_json),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> ExperimentRecord:
        """Read a record written by :meth:`save`."""
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
