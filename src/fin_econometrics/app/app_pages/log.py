"""Log page: every specification that was run, and comparisons of the kept results."""

import streamlit as st

from fin_econometrics.app.analysis import METHOD_NAMES, comparison_table
from fin_econometrics.app.export import tables_report
from fin_econometrics.app.runlog import RunLog, overview
from fin_econometrics.app.ui import KEPT_RUNS, offer_downloads, show_paper_table, show_run

log = RunLog.default()
runs, damaged = log.read()
st.markdown(
    "这里保留每一次运行，包括失败和不显著的结果。写论文时请说明一共试过多少个设定，"
    "而不是只报告其中最好看的一个。"
)
if damaged:
    st.warning(f"记录文件中有 {damaged} 行无法读取，已跳过；文件本身没有改动。")
if not runs:
    st.info("还没有运行过任何设定。")
    st.stop()

workspace = st.session_state.get("workspace")
if workspace is not None:
    only_current = st.checkbox("只显示当前数据的运行", key="log_current", persist_state="session")
    if only_current:
        runs = [run for run in runs if run["data"]["sha256"] == workspace.source.sha256]
table = overview(runs, METHOD_NAMES)
st.dataframe(
    table,
    hide_index=True,
    column_config={"观测数": st.column_config.NumberColumn(format="localized")},
    alt="所有运行的列表，最新的在最前面",
)
with st.container(horizontal=True, vertical_alignment="center"):
    st.download_button(
        "下载这个列表（CSV）",
        table.to_csv(index=False).encode("utf-8-sig"),
        "runs.csv",
        "text/csv",
        icon=":material/download:",
        on_click="ignore",
    )
    st.caption(f"完整记录：`{log.path.resolve()}`")

kept = st.session_state.get("runs", {})
st.subheader("查看和比较")
if not kept:
    st.info("这次打开网页后还没有运行过。以前的运行只保留数字，要看完整结果请重新运行。")
    st.stop()
st.caption(f"可以查看本次打开网页后最近 {KEPT_RUNS} 次成功的运行。")


def label(number: int) -> str:
    """Name of a run in the menus."""
    spec = kept[number].outcome.spec
    return f"第 {number} 次：{METHOD_NAMES[spec.method]}，{spec.outcome}"


numbers = sorted(kept, reverse=True)
view, compare = st.tabs(["并排比较", "查看一次运行"])
with view:
    comparable = [number for number in numbers if kept[number].outcome.model is not None]
    chosen = st.multiselect(
        "选择要并排的运行",
        comparable,
        format_func=label,
        placeholder="选择运行",
        max_selections=8,
        key="log_compare",
        help="Callaway–Sant'Anna 的结果不是单个回归，不能放进回归表。",
    )
    files = {kept[number].workspace.source.sha256 for number in chosen}
    if len(files) > 1:
        st.warning("只能比较同一份数据的运行。")
    elif chosen:
        source = kept[chosen[0]].workspace.source
        result = comparison_table(
            {number: kept[number].outcome for number in sorted(chosen)},
            log.count_specifications(source.sha256),
        )
        show_paper_table(result)
        st.caption("表格下方的说明会一起导出，读者可以看到一共试过多少个设定。")
        prepared = {kept[number].workspace.choices for number in chosen}
        if len(prepared) > 1:
            st.warning("这些运行使用了不同的数据处理，差异可能来自处理而不是设定。")
        offer_downloads(
            tables_report("设定比较", [result], source, kept[chosen[0]].workspace.prepared),
            "comparison",
        )
with compare:
    number = st.selectbox(
        "运行", [None, *numbers], format_func=lambda n: "（未选择）" if n is None else label(n)
    )
    if number is not None:
        show_run(kept[number])
