"""Data page: load a table, check it and choose how to prepare it."""

from functools import partial
from pathlib import Path
from typing import cast

import streamlit as st

from fin_econometrics.app.datafile import (
    ENCODINGS,
    EXTREME_DISTANCE,
    SAMPLES,
    Frequency,
    Preparation,
    Source,
    check_data,
    guess_identifiers,
    needs_conversion,
    numbers_as_text,
    prepare,
    read_table,
    sample_source,
    sheet_names,
)
from fin_econometrics.app.messages import in_chinese
from fin_econometrics.app.ui import (
    Workspace,
    bullets,
    choose,
    choose_many,
    plain,
    remember,
    show_error,
    source_key,
    switch,
)
from fin_econometrics.utils.exceptions import FinEconError

FREQUENCIES = {"": "不换算", "year": "年", "quarter": "季度", "month": "月"}
state = st.session_state

# 1. Load --------------------------------------------------------------------------------
kind = switch("数据来源", {"upload": "上传文件", "sample": "模拟数据"}, key="source_kind")
if kind == "sample":
    sample = st.selectbox(
        "模拟数据（用来试用功能，不是真实数据）",
        list(SAMPLES),
        format_func=lambda key: SAMPLES[key][0],
        key="sample",
        persist_state="session",
    )
    if st.button("载入", type="primary", key="load_sample"):
        state.source = sample_source(sample)
        state.pop("upload", None)
else:
    file = st.file_uploader(
        "CSV 或 Excel 文件",
        type=["csv", "xlsx"],
        key="file",
        help="第一行应为列名。文件只在这台电脑上读取，不会发送到其他地方，也不会另外保存。",
    )
    if file is not None and state.get("file_id") != file.file_id:
        state.file_id, state.upload = file.file_id, (file.name, file.getvalue())
    if "upload" in state:
        name, content = state.upload
        try:
            with st.expander("读取选项（内容显示不正确时使用）"):
                sheet, encoding = "", ""
                if Path(name).suffix.lower() == ".xlsx":
                    sheet = st.selectbox(
                        "工作表",
                        remember("sheets", state.file_id, lambda: sheet_names(content)),
                        key=f"sheet_{name}",
                    )
                else:
                    encoding = st.selectbox(
                        "文字编码",
                        ["", *ENCODINGS],
                        format_func=lambda value: value or "自动识别",
                        key=f"encoding_{name}",
                    )
                skip_rows = st.number_input(
                    "表头下面的说明行数",
                    0,
                    20,
                    key=f"skip_{name}",
                    help="有些数据库在列名下面还有中文名称和单位，这些行不是数据。",
                )
            state.source = remember(
                "read",
                (state.file_id, encoding, sheet, skip_rows),
                lambda: read_table(
                    name, content, encoding=encoding, sheet=sheet, skip_rows=int(skip_rows)
                ),
            )
        except FinEconError as error:
            state.pop("source", None)
            state.pop("workspace", None)
            show_error(error, "没有读入数据")
            st.stop()

source: Source | None = state.get("source")
if source is None:
    st.info("上传文件，或选择“模拟数据”试用。之后在上方依次打开“描述统计”“回归”“双重差分”。")
    st.stop()

key = source_key(source)
rows, width = source.frame.shape
st.success(
    bullets(source.notes) if source.notes else "",
    title=f"已读入 {plain(source.name)}：{rows:,} 行 × {width} 列",
)
with st.expander("查看前 200 行"):
    st.dataframe(source.frame.head(200), alt="原始数据的前 200 行")

# 2. Identifiers --------------------------------------------------------------------------
st.subheader("个体和时间")
columns = [str(name) for name in source.frame.columns]
guessed_entity, guessed_time = guess_identifiers(source.frame)
left, middle, right = st.columns([3, 3, 4])
with left:
    entity = choose(
        "个体变量",
        columns,
        key=f"entity_{key}",
        guess=guessed_entity,
        help="例如企业或证券代码。没有面板结构时留空。",
    )
with middle:
    time = choose("时间变量", columns, key=f"time_{key}", guess=guessed_time)
with right:
    frequency = switch(
        "时间换算",
        FREQUENCIES,
        key=f"frequency_{key}",
        disabled=not time,
        help="把 2020-12-31 或 202012 这样的日期换算成逐期加 1 的整数，面板和 DID 方法需要它。",
    )
if time and not frequency and needs_conversion(source.frame[time]):
    st.warning(
        f"{plain(time)} 是日期或文本，不是逐期加 1 的整数。请按数据的频率选择年、季度或月。",
        title="时间变量需要换算",
    )
if entity and entity == time:
    st.error("个体变量和时间变量不能是同一列。")
    st.stop()

checks = st.container()

# 3. Preparation --------------------------------------------------------------------------
st.subheader("数据处理")
st.caption("所有处理都从原始文件重新开始，不会叠加；每一步都会写进运行记录和导出文件。")
as_text = [name for name in numbers_as_text(source.frame) if name not in (entity, time)]
drop_duplicates = st.checkbox("删除完全重复的行", key=f"duplicates_{key}", persist_state="session")
to_numeric: tuple[str, ...] = ()
if as_text:
    to_numeric = choose_many(
        "把文本转换为数字",
        as_text,
        key=f"numeric_{key}",
        help="无法识别的内容会变为缺失，数量会列在下面。",
    )
numeric = [str(name) for name in source.frame.select_dtypes("number").columns]
winsorized = choose_many(
    "缩尾处理",
    [name for name in [*numeric, *to_numeric] if name not in (entity, time)],
    key=f"winsorize_{key}",
    help="把超出分位数的值改成分位数本身，减少极端值的影响。0/1 变量不需要缩尾。",
)
percent, by_period = 1.0, False
if winsorized:
    first, second = st.columns(2, vertical_alignment="bottom")
    percent = first.number_input(
        "每一端缩尾的比例（%）", 0.1, 10.0, 1.0, 0.5, key=f"percent_{key}", persist_state="session"
    )
    by_period = second.checkbox(
        "在每一期内分别缩尾", key=f"by_period_{key}", disabled=not time, persist_state="session"
    )
choices = Preparation(
    drop_duplicate_rows=drop_duplicates,
    to_numeric=to_numeric,
    time=time,
    frequency=cast(Frequency, frequency),
    winsorize=winsorized,
    lower=round(percent / 100, 6),
    upper=round(1 - percent / 100, 6),
    winsorize_by_period=by_period and bool(time),
)
try:
    prepared = remember("prepared", (key, choices), partial(prepare, source, choices))
    check = remember(
        "check",
        (key, choices, entity),
        lambda: check_data(prepared.frame, entity, prepared.time),
    )
except FinEconError as error:
    state.pop("workspace", None)
    show_error(error, "处理没有完成")
    st.stop()
if prepared.steps:
    st.markdown("**已应用的处理**\n" + bullets(prepared.steps))
state.workspace = Workspace(source, choices, prepared, entity, prepared.time)

# The checks describe the table after preparation, but are shown before it.
with checks:
    st.subheader("数据检查")
    boxes = {
        "error": (st.error, "必须先解决"),
        "warning": (st.warning, "请确认"),
        "info": (st.info, "数据结构"),
    }
    for severity, (box, title) in boxes.items():
        found = [in_chinese(message) for level, message in check.findings if level == severity]
        if found:
            box(bullets(found), title=title)
    if not check.findings:
        st.success("没有发现重复行、无穷大的值或只有一个取值的列。")
    st.dataframe(
        check.variables,
        hide_index=True,
        column_config={
            "缺失比例": st.column_config.NumberColumn(format="percent"),
            "最小值": st.column_config.NumberColumn(format="%.4g"),
            "最大值": st.column_config.NumberColumn(format="%.4g"),
        },
        placeholder="",
        alt="每个变量的类型、缺失和极端值",
    )
    st.caption(
        f"极端值：距离上下四分位数超过 {EXTREME_DISTANCE:g} 倍四分位距的观测数。"
        "它们不一定是错误，请先核对来源再决定是否处理。"
    )

st.page_link("app_pages/descriptive.py", label="下一步：描述统计", icon=":material/arrow_forward:")
