"""Append-only record of every specification that was run, successful or not.

Selective reporting is hard to notice, even for the person doing it. The log makes it
possible to say how many specifications stand behind a reported table.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fin_econometrics.utils.experiment import _package_versions, _to_json
from fin_econometrics.utils.results import significance_stars

FOLDER_VARIABLE = "FINECON_APP_FOLDER"


@dataclass(frozen=True)
class RunLog:
    """One JSON object per line in ``runs.jsonl``. Lines are added and never changed."""

    path: Path

    @classmethod
    def default(cls) -> RunLog:
        """Log in ``reports/workbench``, or in the folder named by FINECON_APP_FOLDER."""
        folder = os.environ.get(FOLDER_VARIABLE) or Path("reports") / "workbench"
        return cls(Path(folder) / "runs.jsonl")

    def read(self) -> tuple[list[dict[str, Any]], int]:
        """Return all runs and the number of lines that cannot be read."""
        if not self.path.exists():
            return [], 0
        runs, damaged = [], 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                run = json.loads(line)
                runs.append(run | {"number": int(run["number"])})
            except (ValueError, KeyError, TypeError):
                damaged += 1
        return runs, damaged

    def append(self, record: Mapping[str, Any]) -> int:
        """Add a run, stamped with its number, the time and the software versions."""
        runs, _ = self.read()
        number = max((run["number"] for run in runs), default=0) + 1
        entry = {
            "number": number,
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            **record,
            "packages": _package_versions(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, default=_to_json) + "\n")
        return number

    def count_specifications(self, sha256: str) -> int:
        """Number of different specifications run on one data file, failures included."""
        runs, _ = self.read()
        return len(
            {
                json.dumps([run["preparation"], run["settings"]], sort_keys=True)
                for run in runs
                if run["data"]["sha256"] == sha256
            }
        )


def overview(runs: list[dict[str, Any]], method_names: Mapping[str, str]) -> pd.DataFrame:
    """One row per run, the latest first."""
    rows = []
    for run in reversed(runs):
        settings, coefficients = run["settings"], run.get("coefficients") or []
        first = coefficients[0] if coefficients else None
        rows.append(
            {
                "编号": run["number"],
                "方法": method_names.get(settings["method"], settings["method"]),
                "被解释变量": settings["outcome"],
                "解释变量或处理": "、".join(_explanatory(settings)),
                "第一个系数": _coefficient(first) if first else "",
                "观测数": run.get("nobs"),
                "状态": "完成" if run["status"] == "ok" else "失败",
                "时间": run["time"][:16].replace("T", " "),
                "数据": run["data"]["name"],
                "说明": run.get("error") or "；".join(run.get("preparation_steps", [])),
            }
        )
    return pd.DataFrame(rows)


def _explanatory(settings: Mapping[str, Any]) -> list[str]:
    names = [settings["treatment"]] if settings.get("treatment") else []
    if settings.get("group"):
        names.append(f"{settings['group']} × {settings['post']}")
    return [*names, *settings.get("regressors", [])]


def _coefficient(entry: Mapping[str, Any]) -> str:
    pvalue = entry["pvalue"]
    stars = significance_stars(float("nan") if pvalue is None else pvalue)
    return f"{entry['term']} = {entry['coef']:.4g}{stars}"
