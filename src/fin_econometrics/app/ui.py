"""Parts shared by the pages: the data in use, running a specification, showing results."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, TypeVar

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from fin_econometrics.app.analysis import (
    METHOD_NAMES,
    Outcome,
    Specification,
    check_specification,
    run,
)
from fin_econometrics.app.datafile import (
    Preparation,
    Prepared,
    Source,
    preparation_code,
    safe_name,
)
from fin_econometrics.app.export import FORMATS, outcome_report, to_bytes
from fin_econometrics.app.messages import in_chinese
from fin_econometrics.app.runlog import RunLog
from fin_econometrics.reporting import Report, ResearchTable
from fin_econometrics.utils.exceptions import FinEconError

# Results hold a copy of the regression data, so only the latest stay in memory.
KEPT_RUNS = 30
_T = TypeVar("_T")
_COEFFICIENT_COLUMNS = {
    "coef": "系数",
    "std_error": "标准误",
    "statistic": "t 值",
    "pvalue": "p 值",
    "lower": "95% 下限",
    "upper": "95% 上限",
    "n_treated": "处理组观测",
}


@dataclass(frozen=True)
class Workspace:
    """The table in use together with everything that was done to it."""

    source: Source
    choices: Preparation
    prepared: Prepared
    entity: str
    time: str

    @property
    def frame(self) -> pd.DataFrame:
        """Table after preparation."""
        return self.prepared.frame

    @property
    def numeric(self) -> list[str]:
        """Numeric columns, identifiers last because they are rarely meant."""
        names = [str(name) for name in self.frame.select_dtypes(["number", "bool"]).columns]
        return sorted(names, key=lambda name: name in (self.entity, self.time))

    @property
    def variables(self) -> list[str]:
        """Numeric columns that are not identifiers."""
        used = (self.entity, self.time, self.choices.time)
        return [name for name in self.numeric if name not in used]


@dataclass(frozen=True)
class Run:
    """A result with its number in the log and the data it came from."""

    number: int
    workspace: Workspace
    outcome: Outcome


def source_key(source: Source) -> str:
    """Key for widgets, different for every file and every way of reading it."""
    return hashlib.sha256(f"{source.sha256}{source.code}".encode()).hexdigest()[:12]


def plain(text: object) -> str:
    """Escape Markdown, so that column names are shown as they are."""
    return re.sub(r"([\\`*_$\[\]~<>#|])", r"\\\1", str(text))


def remember(slot: str, key: object, compute: Callable[[], _T]) -> _T:
    """Return the stored result of a slow step while its inputs stay the same."""
    stored = st.session_state.get(slot)
    if stored is None or stored[0] != key:
        stored = st.session_state[slot] = (key, compute())
    result: _T = stored[1]
    return result


def show_error(error: Exception, title: str) -> None:
    """Explain an expected error."""
    st.error(plain(in_chinese(str(error))), title=title)


def bullets(lines: Iterable[str]) -> str:
    """Markdown list of plain sentences."""
    return "\n".join(f"- {plain(line)}" for line in lines)


def require_workspace() -> Workspace:
    """Return the data in use, or send the user to the data page."""
    workspace: Workspace | None = st.session_state.get("workspace")
    if workspace is None:
        st.info("请先在“数据”页面上传文件，或载入一份模拟数据。")
        st.page_link("app_pages/data.py", label="前往“数据”页面", icon=":material/arrow_back:")
        st.stop()
    rows, columns = workspace.frame.shape
    parts = [plain(workspace.source.name), f"{rows:,} 行 × {columns} 列"]
    if workspace.entity:
        parts.append(f"个体：{plain(workspace.entity)}")
    if workspace.time:
        parts.append(f"时间：{plain(workspace.time)}")
    st.caption("当前数据：" + " · ".join(parts))
    return workspace


def choose(label: str, options: list[str], *, key: str, guess: str = "", **more: Any) -> str:
    """Drop-down menu with an empty first entry, so that nothing is chosen by accident."""
    value = st.selectbox(
        label,
        ["", *options],
        index=options.index(guess) + 1 if guess in options else 0,
        format_func=lambda name: name or "（未选择）",
        key=key,
        persist_state="session",
        **more,
    )
    return value or ""


def switch(label: str, options: Mapping[str, str], *, key: str, **more: Any) -> str:
    """Buttons for a few alternatives, the first of which is the default."""
    names = dict(options)
    return st.segmented_control(
        label,
        list(names),
        format_func=lambda option: names[option],
        default=next(iter(names)),
        required=True,
        key=key,
        persist_state="session",
        **more,
    )


def choose_many(
    label: str, options: list[str], *, key: str, default: Iterable[str] = (), **more: Any
) -> tuple[str, ...]:
    """Menu for several columns."""
    chosen = st.multiselect(
        label,
        options,
        default=[name for name in default if name in options],
        placeholder="选择变量",
        key=key,
        persist_state="session",
        **more,
    )
    return tuple(chosen)


def estimate(workspace: Workspace, spec: Specification, page: str) -> None:
    """Run a specification, write it to the log whatever happens and keep the result."""
    st.session_state.pop(f"latest_{page}", None)
    try:
        check_specification(workspace.frame, spec)
    except FinEconError as error:
        show_error(error, "还不能运行")
        return
    log = RunLog.default()
    source, choices = workspace.source, workspace.choices
    record = {
        "data": {"name": source.name, "sha256": source.sha256, "code": source.code},
        "preparation": choices.settings(),
        "preparation_steps": list(workspace.prepared.steps),
        "settings": spec.settings(),
    }
    try:
        with st.spinner("正在估计……"):
            outcome = run(workspace.frame, spec)
    except Exception as error:
        number = log.append(record | {"status": "failed", "error": str(error)})
        if not isinstance(error, FinEconError):
            raise
        show_error(error, f"第 {number} 次运行没有得到结果")
        return
    number = log.append(record | {"status": "ok"} | outcome.record())
    runs: dict[int, Run] = st.session_state.setdefault("runs", {})
    runs[number] = Run(number, workspace, outcome)
    while len(runs) > KEPT_RUNS:
        del runs[min(runs)]
    st.session_state[f"latest_{page}"] = runs[number]


def show_latest(workspace: Workspace, spec: Specification, page: str) -> None:
    """Show the latest result of a page and say whether it still matches the choices."""
    latest: Run | None = st.session_state.get(f"latest_{page}")
    if latest is None:
        return
    old = latest.workspace
    same_data = (old.source, old.choices) == (workspace.source, workspace.choices)
    st.divider()
    if not same_data or latest.outcome.spec != spec:
        st.info("上面的选择或数据在运行之后改过，下面仍是修改之前的结果。请重新点击“运行”。")
    show_run(latest)


def show_run(run: Run) -> None:
    """Show warnings first, then the numbers, the paper table and the settings."""
    outcome, source = run.outcome, run.workspace.source
    spec = outcome.spec
    tried = RunLog.default().count_specifications(source.sha256)
    st.subheader(f"第 {run.number} 次运行：{METHOD_NAMES[spec.method]}")
    st.caption(
        f"输入 {outcome.n_input:,} 行，使用 {outcome.n_used:,} 行。"
        f"对这份数据共运行过 {tried} 个不同设定。"
    )
    boxes = (
        (st.warning, "识别上的疑问", ("identification",)),
        (st.warning, "需要注意", ("data", "estimation")),
        (st.info, "说明", ("note",)),
    )
    for box, title, kinds in boxes:
        messages = [message.chinese for message in outcome.messages if message.kind in kinds]
        if messages:
            box(bullets(messages), title=title)

    numbers, paper, settings = st.tabs(["系数和图", "论文表格", "设定与代码"])
    with numbers:
        show_numbers(
            outcome.estimates.rename(columns=_COEFFICIENT_COLUMNS), "估计系数", index="变量"
        )
        if outcome.figure is not None:
            show_figure(outcome.figure, outcome.caption)
            st.caption(plain(outcome.caption))
    with paper:
        show_paper_table(outcome.table)
    with settings:
        facts = [*spec.describe(), *(("数据处理", step) for step in run.workspace.prepared.steps)]
        st.markdown(bullets(f"{label}：{text}" for label, text in facts))
        st.caption("不打开网页也能用下面的代码得到同样的结果：")
        st.code(
            f"{preparation_code(source, run.workspace.choices)}\n\n{outcome.code}",
            language="python",
        )
    st.markdown("**怎样解读**\n" + bullets((*outcome.readings, *outcome.caveats)))
    offer_downloads(
        outcome_report(
            outcome,
            source,
            run.workspace.prepared,
            number=run.number,
            n_specifications=tried,
        ),
        f"{run.number:03d}_{spec.method}_{safe_name(spec.outcome)}",
    )


def show_numbers(frame: pd.DataFrame, alt: str, *, index: str = "") -> None:
    """Table of numbers with four decimals; counts stay whole numbers."""
    formats: dict[str, Any] = {
        str(name): st.column_config.NumberColumn(
            format="localized" if pd.api.types.is_integer_dtype(frame[name]) else "%.4f"
        )
        for name in frame.select_dtypes("number").columns
    }
    named = frame.rename_axis(index=index) if index else frame
    st.dataframe(named, column_config=formats, alt=alt, placeholder="")


def show_figure(figure: Any, alt: str) -> None:
    """Draw a figure in its own size and release it from pyplot."""
    plt.close(figure)
    st.pyplot(figure, width="content", alt=alt)


def show_paper_table(table: ResearchTable) -> None:
    """Table as it will be printed."""
    st.markdown(table.to_markdown().replace("$", r"\$"))


def offer_downloads(report: Report, name: str) -> None:
    """One button per file format. Files are produced when a button is clicked."""
    st.markdown("**导出**")
    with st.container(horizontal=True):
        for label, (suffix, mime) in FORMATS.items():
            st.download_button(
                label,
                data=partial(to_bytes, report, label),
                file_name=f"{name}{suffix}",
                mime=mime,
                icon=":material/download:",
                on_click="ignore",
                key=f"download_{name}_{label}",
            )
    st.caption("LaTeX 是包含 .tex 文件和图形的压缩包；Excel 不含图形。导出的表格和图形使用英文。")
