"""Files for download: Word, Excel and LaTeX."""

from __future__ import annotations

import io
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from fin_econometrics.app.analysis import METHOD_NAMES, Outcome
from fin_econometrics.app.datafile import Prepared, Source
from fin_econometrics.reporting import Report, ResearchTable, table_from_frame

# Label, suffix and MIME type of every format offered for download.
FORMATS: dict[str, tuple[str, str]] = {
    "Word": (".docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "Excel": (".xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    "LaTeX": (".zip", "application/zip"),
}


def to_bytes(report: Report, format_name: str) -> bytes:
    """Render a report. LaTeX comes as a ZIP file, because figures are separate files."""
    suffix, _ = FORMATS[format_name]
    with tempfile.TemporaryDirectory() as folder:
        if suffix != ".zip":
            return report.save(Path(folder) / f"report{suffix}").read_bytes()
        report.save(Path(folder) / "report.tex")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(Path(folder).rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(folder).as_posix())
        return buffer.getvalue()


def _pairs(pairs: Sequence[tuple[str, str]]) -> ResearchTable:
    frame = pd.DataFrame({"内容": [text for _, text in pairs]}, index=[label for label, _ in pairs])
    return table_from_frame(frame, index_name="项目")


def _data_facts(source: Source, prepared: Prepared) -> list[tuple[str, str]]:
    return [
        ("数据文件", source.name),
        ("文件校验和（SHA-256 前 16 位）", source.sha256[:16]),
        *((f"数据处理 {position}", step) for position, step in enumerate(prepared.steps, start=1)),
    ]


def outcome_report(
    outcome: Outcome, source: Source, prepared: Prepared, *, number: int, n_specifications: int
) -> Report:
    """Everything about one run: results, settings, sample, warnings and their limits."""
    spec = outcome.spec
    report = Report(f"{METHOD_NAMES[spec.method]}：{spec.outcome}")
    report.heading("结果").table(outcome.table)
    if outcome.figure is not None:
        report.figure(outcome.figure, outcome.caption)
    facts = [
        *spec.describe(),
        ("样本", f"输入 {outcome.n_input} 行，使用 {outcome.n_used} 行"),
        *_data_facts(source, prepared),
        ("运行编号", f"第 {number} 次；对这份数据共运行过 {n_specifications} 个不同设定"),
    ]
    report.heading("设定与样本").table(_pairs(facts))
    if outcome.messages:
        report.heading("需要注意")
        for message in outcome.messages:
            report.text(f"• {message.chinese}")
    report.heading("怎样解读")
    for text in (*outcome.readings, *outcome.caveats):
        report.text(f"• {text}")
    return report


def tables_report(
    title: str, tables: Sequence[ResearchTable], source: Source, prepared: Prepared
) -> Report:
    """Several tables about the same data, such as descriptive statistics."""
    report = Report(title)
    for table in tables:
        report.table(table)
    return report.heading("数据来源与处理").table(_pairs(_data_facts(source, prepared)))
