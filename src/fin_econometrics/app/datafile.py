"""Read an uploaded table, check it and apply the preparation chosen by the user."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from fin_econometrics.data import detect_outliers, validate, winsorize
from fin_econometrics.data.synthetic import corporate_panel, did_data
from fin_econometrics.utils.design import require_columns
from fin_econometrics.utils.exceptions import DataError
from fin_econometrics.utils.periods import calendar_code

Frequency = Literal["", "year", "quarter", "month"]
ENCODINGS = ("utf-8-sig", "gb18030", "cp932", "big5")
# Quartile distances beyond which a value is called extreme; 1.5 flags too much in finance.
EXTREME_DISTANCE = 3.0
_ENTITY_NAMES = (
    "firm", "stkcd", "symbol", "permno", "gvkey", "ticker", "company", "code", "unit", "id",
    "证券代码", "股票代码", "公司代码", "企业代码", "公司", "企业", "个体",
)  # fmt: skip
_TIME_NAMES = (
    "year", "accper", "period", "date", "quarter", "month", "time",
    "年份", "年度", "会计期间", "统计截止日期", "日期", "时间", "年",
)  # fmt: skip


@dataclass(frozen=True)
class Source:
    """A table as it was read, with what is needed to recognise and read it again."""

    name: str
    sha256: str
    frame: pd.DataFrame
    notes: tuple[str, ...]
    code: str


@dataclass(frozen=True)
class Preparation:
    """Changes to the data chosen by the user, always applied to the original table."""

    drop_duplicate_rows: bool = False
    to_numeric: tuple[str, ...] = ()
    time: str = ""
    frequency: Frequency = ""
    winsorize: tuple[str, ...] = ()
    lower: float = 0.01
    upper: float = 0.99
    winsorize_by_period: bool = False

    def settings(self) -> dict[str, Any]:
        """Return the choices that differ from doing nothing."""
        values = {field.name: getattr(self, field.name) for field in fields(self)}
        chosen = {f.name: values[f.name] for f in fields(self) if values[f.name] != f.default}
        if self.winsorize:
            chosen |= {"lower": self.lower, "upper": self.upper}
        else:
            for name in ("lower", "upper", "winsorize_by_period"):
                chosen.pop(name, None)
        if not self.frequency and not (self.winsorize and self.winsorize_by_period):
            chosen.pop("time", None)
        return chosen


@dataclass(frozen=True)
class Prepared:
    """The table used for estimation and a sentence for every change."""

    frame: pd.DataFrame
    time: str
    steps: tuple[str, ...]


@dataclass(frozen=True)
class DataCheck:
    """Findings about the table as a whole and one row of facts per variable."""

    findings: tuple[tuple[str, str], ...]
    variables: pd.DataFrame


def sheet_names(content: bytes) -> list[str]:
    """Names of the sheets of an Excel file."""
    try:
        with pd.ExcelFile(io.BytesIO(content), engine="openpyxl") as book:
            return [str(name) for name in book.sheet_names]
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as error:
        raise DataError(f"无法作为 .xlsx 文件打开：{error}") from error


def read_table(
    name: str, content: bytes, *, encoding: str = "", sheet: str = "", skip_rows: int = 0
) -> Source:
    """Read an uploaded CSV or Excel file.

    Parameters
    ----------
    name, content
        File name and bytes.
    encoding
        Encoding of a CSV file. By default UTF-8 is tried first and then GB18030.
    sheet
        Sheet of an Excel file, by default the first.
    skip_rows
        Rows between the header and the data, such as labels and units.
    """
    suffix = Path(name).suffix.lower()
    notes: list[str] = []
    options: dict[str, Any] = {}
    if skip_rows:
        options["skiprows"] = range(1, 1 + skip_rows)
        notes.append(f"跳过了表头下面的 {skip_rows} 行")

    def read(**more: Any) -> pd.DataFrame:
        if suffix == ".xlsx":
            return pd.read_excel(io.BytesIO(content), engine="openpyxl", **options, **more)
        return pd.read_csv(io.BytesIO(content), **options, **more)

    if suffix == ".csv":
        used = encoding or _guess_encoding(content)
        options["encoding"] = used
        options["sep"] = _separator(content, used)
        options["low_memory"] = False  # types are decided from the whole column
        notes.append(f"文字编码：{'UTF-8' if used == 'utf-8-sig' else used.upper()}")
    elif suffix == ".xlsx":
        options["sheet_name"] = sheet or sheet_names(content)[0]
        notes.append(f"工作表：{options['sheet_name']}")
    else:
        raise DataError(f"不支持 {suffix or '没有后缀的'} 文件，请使用 .csv 或 .xlsx")

    try:
        text = read(dtype=str)
        padded = [column for column in text.columns if _has_leading_zeros(text[column].dropna())]
        frame = read(dtype=dict.fromkeys(padded, str))
    except UnicodeDecodeError as error:
        raise DataError(f"文件不是 {used} 编码，请在“文字编码”中换一种") from error
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        raise DataError(f"无法读取文件：{error}") from error
    if frame.empty:
        raise DataError("文件里没有数据行")
    frame.columns = pd.Index([str(column).strip() for column in frame.columns])
    if not frame.columns.is_unique:
        repeated = frame.columns[frame.columns.duplicated()].unique().tolist()
        raise DataError(f"列名重复：{repeated}")
    if padded:
        notes.append(f"按文本读取，以保留开头的 0：{'、'.join(str(c).strip() for c in padded)}")
    arguments = "".join(
        f", {key}={value!r}"
        for key, value in (("encoding", encoding), ("sheet", sheet), ("skip_rows", skip_rows))
        if value
    )
    code = (
        "from pathlib import Path\n\n"
        "from fin_econometrics.app.datafile import read_table\n\n"
        f"file = Path({name!r})\n"
        f"source = read_table(file.name, file.read_bytes(){arguments})"
    )
    return Source(name, hashlib.sha256(content).hexdigest(), frame, tuple(notes), code)


def _guess_encoding(content: bytes) -> str:
    try:
        content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return "gb18030"
    return "utf-8-sig"


def _separator(content: bytes, encoding: str) -> str:
    """Return the separator that the header line uses most."""
    header = content.split(b"\n", 1)[0].decode(encoding, errors="replace")
    return max((",", ";", "\t"), key=header.count)


def _has_leading_zeros(text: pd.Series) -> bool:
    return bool(
        len(text) and text.str.fullmatch(r"\d+").all() and text.str.fullmatch(r"0\d+").any()
    )


SAMPLES: dict[str, tuple[str, Callable[[], pd.DataFrame]]] = {
    "corporate_investment": (
        "企业投资（企业—年度面板，适合描述统计、OLS 和固定效应）",
        lambda: corporate_panel(200, 10, missing_share=0.03, seed=1).frame,
    ),
    "policy_common": (
        "政策评估：同时实施（适合 2×2 与双向固定效应 DID）",
        lambda: _with_post(did_data(200, 10, effect=0.5, seed=2).frame),
    ),
    "policy_staggered": (
        "政策评估：分批实施（适合事件研究与 Callaway–Sant'Anna）",
        lambda: did_data(
            300, 12, cohorts={5: 0.35, 9: 0.35}, effect=0.5, effect_growth=0.25, seed=5
        ).frame.drop(columns=["true_effect", "first_treated"]),
    ),
}


def _with_post(frame: pd.DataFrame) -> pd.DataFrame:
    adoption = frame.loc[frame["treated"] == 1, "period"].min()
    frame = frame.assign(post=(frame["period"] >= adoption).astype(int))
    return frame.drop(columns=["true_effect", "first_treated"])


def sample_source(key: str) -> Source:
    """One of the simulated tables in :data:`SAMPLES`."""
    frame = SAMPLES[key][1]()
    digest = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
    code = (
        "from fin_econometrics.app.datafile import sample_source\n\n"
        f"source = sample_source({key!r})"
    )
    return Source(f"{key}（模拟数据）", digest, frame, ("模拟数据，只用来试用功能",), code)


def guess_identifiers(frame: pd.DataFrame) -> tuple[str, str]:
    """Suggest the unit and time columns from their names; empty when nothing fits."""
    by_name = {str(column).lower(): str(column) for column in frame.columns}

    def first(names: tuple[str, ...]) -> str:
        return next((by_name[name] for name in names if name in by_name), "")

    return first(_ENTITY_NAMES), first(_TIME_NAMES)


def binary_columns(frame: pd.DataFrame) -> list[str]:
    """Columns that contain both 0 and 1 and nothing else besides missing values."""
    numeric = frame.select_dtypes(["number", "bool"])
    return [str(name) for name in numeric if set(numeric[name].dropna().unique()) == {0, 1}]


def numbers_as_text(frame: pd.DataFrame) -> dict[str, str]:
    """Text columns that are mostly numbers, with an example of what is not one."""
    found = {}
    for name in frame.columns:
        values = frame[name].dropna()
        if pd.api.types.is_numeric_dtype(values) or not len(values):
            continue
        if not values.map(lambda value: isinstance(value, str)).all():
            continue
        if _has_leading_zeros(values):
            continue
        parsed = _parse_numbers(values)
        if parsed.notna().mean() >= 0.5:
            failed = values[parsed.isna()]
            found[str(name)] = str(failed.iloc[0] if len(failed) else values.iloc[0])
    return found


def _parse_numbers(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip().str.replace(",", "", regex=False)
    return pd.to_numeric(text, errors="coerce").astype(float)


def needs_conversion(values: pd.Series) -> bool:
    """Whether a time column is no counter that grows by one from period to period."""
    if not pd.api.types.is_numeric_dtype(values):
        return True
    known = values.dropna()
    if (known % 1 != 0).any():
        return True
    return calendar_code(known.astype("int64").to_numpy()) in ("month", "day")


def convert_time(values: pd.Series, frequency: Frequency) -> pd.Series:
    """Turn dates into whole numbers that grow by one from period to period.

    Years stay years, quarters become ``4 * year + quarter`` and months ``12 * year +
    month``. Dates may be real dates, text such as 2020-12-31 or codes such as 20201231.
    """
    name = str(values.name)
    if values.isna().any():
        raise DataError(f"时间列 {name!r} 有 {int(values.isna().sum())} 个缺失值，无法换算")
    if pd.api.types.is_datetime64_any_dtype(values):
        dates = values
    elif pd.api.types.is_numeric_dtype(values):
        if (values % 1 != 0).any():
            raise DataError(f"时间列 {name!r} 含有小数，无法换算成日期")
        codes = values.astype("int64")
        kind = calendar_code(codes.to_numpy())
        if kind == "year" and frequency == "year":
            return codes
        if kind not in ("month", "day"):
            raise DataError(
                f"时间列 {name!r} 的数值（例如 {codes.iloc[0]}）不是 202012 或 20201231 "
                "这样的日期，请选择“不换算”"
            )
        dates = _to_dates(codes.astype(str), "%Y%m" if kind == "month" else "%Y%m%d", name)
    else:
        text = values.astype(str).str.strip()
        unclear = text.str.fullmatch(r"\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}")
        if unclear.any():
            raise DataError(
                f"时间列 {name!r} 中 {text[unclear].iloc[0]!r} 的日、月顺序不明确，"
                "请先改成 2020-12-31 的形式"
            )
        text = text.str.replace(r"[年月]", "-", regex=True).str.replace("日", "").str.rstrip("-")
        dates = _to_dates(text, None, name)
    if frequency == "year":
        return dates.dt.year.astype("int64")
    if frequency == "quarter":
        return (dates.dt.year * 4 + dates.dt.quarter).astype("int64")
    if frequency == "month":
        return (dates.dt.year * 12 + dates.dt.month).astype("int64")
    raise DataError(f"unknown frequency {frequency!r}")


def _to_dates(text: pd.Series, layout: str | None, name: str) -> pd.Series:
    try:
        return pd.to_datetime(text, format=layout)
    except (ValueError, TypeError) as error:
        raise DataError(f"时间列 {name!r} 中有无法识别的日期：{error}") from error


def prepare(source: Source, choices: Preparation) -> Prepared:
    """Apply the choices to a copy of the original table and describe every change."""
    frame, steps = source.frame.copy(), []
    chosen = [*choices.to_numeric, *choices.winsorize, *([choices.time] if choices.time else [])]
    require_columns(frame, chosen)
    if choices.drop_duplicate_rows:
        before = len(frame)
        frame = frame.drop_duplicates()
        steps.append(f"删除完全重复的行：{before - len(frame)} 行")
    for name in choices.to_numeric:
        numbers = _parse_numbers(frame[name])
        lost = int((numbers.isna() & frame[name].notna()).sum())
        frame[name] = numbers
        steps.append(f"把 {name} 转换为数字：{lost} 个无法识别的内容变为缺失")
    for name in frame.columns:
        if pd.api.types.is_bool_dtype(frame[name]) and frame[name].notna().all():
            frame[name] = frame[name].astype(int)
            steps.append(f"把 {name} 的 False/True 写成 0/1")
    time = choices.time
    if choices.time and choices.frequency:
        time = f"{choices.time}_{choices.frequency}"
        while time in frame.columns:
            time += "_"
        frame[time] = convert_time(frame[choices.time], choices.frequency)
        rule = {"year": "年份", "quarter": "年 × 4 + 季度", "month": "年 × 12 + 月"}
        steps.append(f"由 {choices.time} 生成期数 {time}（{rule[choices.frequency]}）")
    if choices.winsorize:
        columns = list(choices.winsorize)
        if choices.winsorize_by_period and not time:
            raise DataError("按期缩尾需要先选择时间变量")
        by = frame[time] if choices.winsorize_by_period else None
        original = frame[columns].astype(float)
        clipped = winsorize(original, choices.lower, choices.upper, by=by)
        changed = (clipped != original) & original.notna()
        frame[columns] = clipped
        where = "每期内" if choices.winsorize_by_period else "全样本"
        counts = "，".join(f"{name} {int(changed[name].sum())} 个值" for name in columns)
        steps.append(
            f"缩尾（{where} {choices.lower:.1%} 与 {choices.upper:.1%} 分位数）：改动 {counts}"
        )
    return Prepared(frame, time, tuple(steps))


def preparation_code(source: Source, choices: Preparation) -> str:
    """Python code that rebuilds the table used for estimation."""
    arguments = ", ".join(f"{key}={value!r}" for key, value in choices.settings().items())
    return (
        f"{source.code}\n\n"
        "from fin_econometrics.app.datafile import Preparation, prepare\n\n"
        f"data = prepare(source, Preparation({arguments})).frame"
    )


def check_data(frame: pd.DataFrame, entity: str = "", time: str = "") -> DataCheck:
    """Look for problems without changing anything.

    Findings are pairs of severity (``error``, ``warning`` or ``info``) and message.
    """
    findings: list[tuple[str, str]] = []
    exact = int(frame.duplicated().sum())
    if exact:
        findings.append(("warning", f"有 {exact} 行与前面的行完全重复"))
    for name, example in numbers_as_text(frame).items():
        findings.append(
            ("warning", f"{name} 看起来是数字，但被当作文本读取，例如 {example!r}；可以在下面转换")
        )
    absent = 0
    if entity and time:
        absent = int(frame[[entity, time]].isna().any(axis=1).sum())
        if absent:
            findings.append(("error", f"有 {absent} 行缺少 {entity} 或 {time}"))
    is_panel = bool(entity and time and not absent)
    report = validate(frame, entity=entity if is_panel else None, time=time if is_panel else None)
    shown = {"infinite", "constant", "panel"} | ({"duplicates"} if is_panel else set())
    findings += [(issue.severity, issue.message) for issue in report.issues if issue.check in shown]
    return DataCheck(tuple(findings), _describe_variables(frame))


def _describe_variables(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = [name for name in frame.columns if pd.api.types.is_numeric_dtype(frame[name])]
    values = frame[numeric].astype(float).replace([np.inf, -np.inf], np.nan)
    extreme = detect_outliers(values, threshold=EXTREME_DISTANCE).sum() if numeric else pd.Series()
    rows = []
    for name in frame.columns:
        is_number = name in numeric
        rows.append(
            {
                "变量": name,
                "类型": "数字" if is_number else _kind(frame[name]),
                "不同取值": int(frame[name].nunique()),
                "缺失": int(frame[name].isna().sum()),
                "缺失比例": float(frame[name].isna().mean()),
                "最小值": float(values[name].min()) if is_number else np.nan,
                "最大值": float(values[name].max()) if is_number else np.nan,
                "极端值": int(extreme[name]) if is_number else 0,
            }
        )
    return pd.DataFrame(rows)


def _kind(column: pd.Series) -> str:
    return "日期" if pd.api.types.is_datetime64_any_dtype(column) else "文本"


def safe_name(text: str) -> str:
    """Text that can be used in a file name on every system."""
    return re.sub(r"[^\w-]+", "_", text).strip("_") or "result"
