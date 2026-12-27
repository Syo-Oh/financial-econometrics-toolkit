"""数据管理工作流：从原始 CSV 到可复现的分析样本。

演示内容：原始数据只读保存、读入时记录来源与校验和、数据检验、
按年份缩尾、按日历（而非按行）取滞后，以及保存完整的处理记录。

运行： uv run python examples/data_management/prepare_firm_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from fin_econometrics.data import (
    Dataset,
    DataStore,
    load,
    missing_summary,
    panel_shift,
    panel_structure,
    synthetic,
    validate,
    winsorize,
)
from fin_econometrics.utils import ExperimentRecord

OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "data_management"
SEED = 20
PANEL = {"entity": "firm", "time": "year"}


def write_messy_csv(path: Path) -> None:
    """Simulate a raw export with the usual defects: gaps, duplicates, an outlier."""
    frame = synthetic.corporate_panel(80, 10, missing_share=0.05, seed=SEED).frame
    frame = frame.drop(columns=["epu", "exposure", "epu_exposure"])
    rng = np.random.default_rng(SEED)
    frame.loc[rng.choice(len(frame), 15, replace=False), "tobin_q"] = np.nan
    frame.loc[3, "cash_flow"] = 25.0
    frame = pd.concat([frame, frame.iloc[[10]]])
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def winsorize_by_year(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Winsorize within years, so that no information from later years is used."""
    return frame.assign(**{c: winsorize(frame[c], 0.01, 0.99, by=frame["year"]) for c in columns})


def add_lags(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Add last year's values; a missing year gives a missing lag, not an older value."""
    return frame.join(panel_shift(frame, columns, **PANEL))


def main(output: Path = OUTPUT) -> Path:
    # Raw files are placed in the raw folder by hand and never changed afterwards.
    store = DataStore(output / "data")
    raw_file = store.path("raw", "firms.csv")
    write_messy_csv(raw_file)

    raw = load(raw_file, description="Simulated firm-year accounting data")
    print("Source checksum:", raw.provenance.sha256[:12], "| rows:", len(raw.frame))

    report = validate(
        raw.frame, required=["firm", "year", "investment"], outlier_method="mad", **PANEL
    )
    print("\nProblems found in the raw file:")
    print(report.to_frame().to_string(index=False))
    print("\nMissing values:")
    print(missing_summary(raw.frame).to_string())

    columns = ["investment", "tobin_q", "cash_flow"]
    clean = (
        raw.apply(pd.DataFrame.drop_duplicates)
        .apply(pd.DataFrame.reset_index, drop=True)
        .apply(winsorize_by_year, columns)
        .apply(add_lags, ["tobin_q", "cash_flow"])
    )
    print("\nEvery step is recorded with its effect on the sample size:")
    print(clean.history().to_string(index=False))
    print("\nPanel structure:")
    print(panel_structure(clean.frame, **PANEL).to_series().to_string())
    validate(clean.frame, unique_keys=["firm", "year"]).raise_if_errors()

    # Overwriting has to be requested, and loading verifies the checksum.
    path = store.save(clean, "final", "firms", overwrite=True)
    reloaded: Dataset = store.load("final", "firms")
    assert len(reloaded.frame) == len(clean.frame)
    ExperimentRecord("data_management", SEED, {"winsorize": [0.01, 0.99]}).save(
        output / "experiment.json"
    )
    print("\nSaved:", path)
    return path


if __name__ == "__main__":
    main()
