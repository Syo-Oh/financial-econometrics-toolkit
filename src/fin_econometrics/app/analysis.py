"""Turn the choices made in the app into one call of the toolkit and collect the results.

Every specification is translated into a function name and arguments. The app executes
exactly this call and shows it as Python code, so results can be reproduced without the app.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from importlib import import_module
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from fin_econometrics.app.messages import in_chinese
from fin_econometrics.causal import (
    EventStudyResult,
    StaggeredResult,
    describe_treatment,
    first_treatment_period,
)
from fin_econometrics.panel.transform import within_transform
from fin_econometrics.reporting import ResearchTable, regression_table, table_from_frame
from fin_econometrics.utils.design import quote_name, require_columns
from fin_econometrics.utils.exceptions import (
    DataError,
    DataHandlingWarning,
    IdentificationWarning,
    SpecificationError,
)
from fin_econometrics.utils.results import EstimationResult
from fin_econometrics.visualization import plot_coefficients, plot_event_time, plot_time_series

Method = Literal["ols", "fixed_effects", "did_2x2", "twfe", "event_study", "callaway_santanna"]
METHOD_NAMES: dict[str, str] = {
    "ols": "OLS",
    "fixed_effects": "面板固定效应",
    "did_2x2": "2×2 DID",
    "twfe": "双向固定效应 DID",
    "event_study": "事件研究（动态 DID）",
    "callaway_santanna": "Callaway–Sant'Anna",
}
COVARIANCES: dict[str, str] = {
    "cluster": "聚类稳健",
    "HC1": "异方差稳健（HC1）",
    "HC3": "异方差稳健（HC3，小样本更保守）",
    "robust": "只对异方差稳健",
    "driscoll-kraay": "Driscoll–Kraay（截面与序列相关，需要较多时期）",
    "conventional": "普通（假设同方差且互不相关）",
}
# More dummies than this belong in the fixed-effects estimator, which absorbs them.
MAX_LEVELS = 200
_MAX_READINGS = 6
_INTERVAL_NOTE = "CI: 95% confidence interval, pointwise."
_ENGLISH_HEADERS = {
    "coef": "Estimate",
    "std_error": "Std. error",
    "statistic": "t",
    "pvalue": "p-value",
    "lower": "CI lower",
    "upper": "CI upper",
    "n_treated": "Treated",
}
_CAVEATS: dict[str, tuple[str, ...]] = {
    "ols": (
        "OLS 给出的是条件相关。只有在遗漏变量、反向因果和测量误差都不成问题时，系数才能解释为"
        "因果效应，而回归结果本身无法检验这一点。",
    ),
    "fixed_effects": (
        "固定效应排除了不随时间变化的个体差异（以及选中时间效应时所有个体共同的冲击），"
        "但随时间变化的遗漏变量和反向因果仍然可能存在。",
        "系数只由个体内部的变化识别，变化很少的变量估计得不准确。",
    ),
    "did_2x2": (
        "因果解释依赖平行趋势：如果没有政策，处理组与对照组的平均变化相同。这一点只能论证，不能证明。",
    ),
    "twfe": (
        "因果解释依赖平行趋势、没有预期效应和没有溢出效应。",
        "处理时间不同时，请以 Callaway–Sant'Anna 等稳健估计量为准。",
    ),
    "event_study": (
        "处理前的系数接近 0 使平行趋势更可信，但不能证明它；这一检验的功效往往较低（Roth, 2022）。",
        "请先看图形和置信区间的宽度，再看单个系数是否显著。",
    ),
    "callaway_santanna": (
        "因果解释依赖平行趋势和没有预期效应；它解决的是分批处理的偏误，不是识别假设本身。",
        "处理前的估计比较相邻两期，与事件研究回归中的处理前系数不能直接比较。",
    ),
}


@dataclass(frozen=True)
class Specification:
    """Everything the user chose for one estimation."""

    method: Method
    outcome: str
    regressors: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    entity: str = ""
    time: str = ""
    effects: tuple[str, ...] = ()
    covariance: str = ""
    cluster: tuple[str, ...] = ()
    treatment: str = ""
    group: str = ""
    post: str = ""
    window: tuple[int, int] | None = None
    control_group: str = ""

    def settings(self) -> dict[str, Any]:
        """Return the choices that were made, without the empty ones."""
        return {key: value for key, value in asdict(self).items() if value}

    @property
    def columns(self) -> list[str]:
        """Every column of the data that the specification refers to."""
        names = [
            self.outcome, self.treatment, self.group, self.post, *self.regressors,
            *self.categories, self.entity, self.time, *self.cluster,
        ]  # fmt: skip
        return list(dict.fromkeys(name for name in names if name))

    def describe(self) -> list[tuple[str, str]]:
        """Settings as pairs of label and text, for reports."""
        effects = {"entity": f"个体（{self.entity}）", "time": f"时间（{self.time}）"}
        covariance = COVARIANCES.get(self.covariance, "")
        if self.covariance == "cluster":
            covariance = f"按 {' 和 '.join(self.cluster)} 聚类"
        window = f"{self.window[0]} 至 {self.window[1]}" if self.window else ""
        groups = {"never_treated": "从未受到处理的个体", "not_yet_treated": "尚未受到处理的个体"}
        controls = self.method in ("ols", "fixed_effects")
        pairs = [
            ("方法", METHOD_NAMES[self.method]),
            ("被解释变量", self.outcome),
            ("处理变量", self.treatment),
            ("处理组", self.group),
            ("政策后", self.post),
            ("解释变量" if controls else "控制变量", "、".join(self.regressors)),
            ("虚拟变量", "、".join(self.categories)),
            ("固定效应", "、".join(effects[effect] for effect in self.effects)),
            ("事件窗口", window),
            ("对照组", groups.get(self.control_group, "")),
            ("标准误", covariance),
        ]
        return [(label, text) for label, text in pairs if text]


@dataclass(frozen=True)
class Message:
    """A warning about a result, or a note on how it was obtained."""

    kind: Literal["data", "identification", "estimation", "note"]
    text: str

    @property
    def chinese(self) -> str:
        """Text for display: a Chinese sentence, or the original if there is no translation."""
        translated = in_chinese(self.text)
        return translated if translated == self.text else translated.rstrip("。") + "。"


@dataclass(frozen=True)
class Outcome:
    """Results of one specification, ready to be shown, exported and logged."""

    spec: Specification
    code: str
    model: EstimationResult | None
    estimates: pd.DataFrame
    table: ResearchTable
    figure: Figure | None
    caption: str
    messages: tuple[Message, ...]
    readings: tuple[str, ...]
    caveats: tuple[str, ...]
    n_input: int
    n_used: int
    extra_rows: Mapping[str, str]

    def record(self) -> dict[str, Any]:
        """Return the numbers and messages kept in the run log."""
        table = self.estimates.astype(object).where(self.estimates.notna(), None)
        return {
            "nobs": self.n_used,
            "n_input": self.n_input,
            "coefficients": [
                {"term": str(term)} | {key: row[key] for key in ("coef", "std_error", "pvalue")}
                for term, row in table.iterrows()
            ],
            "messages": [message.text for message in self.messages],
        }


@dataclass(frozen=True)
class _Call:
    """One toolkit function with its arguments, preceded by steps that prepare the data."""

    module: str
    function: str
    arguments: tuple[Any, ...]
    options: Mapping[str, Any]
    needs_start: bool = False
    complete: tuple[str, ...] = ()

    def code(self, spec: Specification) -> str:
        lines = [f"from {self.module} import {self.function}"]
        if self.needs_start:
            lines.insert(0, "from fin_econometrics.causal import first_treatment_period")
            lines += [
                "",
                "data = data.assign(",
                f"    first_treated=first_treatment_period(data, {spec.treatment!r}, "
                f"entity={spec.entity!r}, time={spec.time!r})",
                ")",
            ]
        if self.complete:
            lines.append(f"data = data.dropna(subset={list(self.complete)!r})")
        arguments = [repr(value) for value in self.arguments]
        arguments += [f"{key}={value!r}" for key, value in self.options.items()]
        body = "".join(f"    {argument},\n" for argument in ["data", *arguments])
        return "\n".join([*lines, "", f"result = {self.function}(\n{body})", "print(result)"])

    def run(self, data: pd.DataFrame, spec: Specification) -> Any:
        if self.needs_start:
            start = first_treatment_period(data, spec.treatment, entity=spec.entity, time=spec.time)
            data = data.assign(first_treated=start)
        if self.complete:
            rows = len(data)
            data = data.dropna(subset=list(self.complete))
            if len(data) < rows:
                counts = f"{rows - len(data)} of {rows} rows have missing values"
                names = ", ".join(self.complete)
                warnings.warn(f"dropped {counts} ({names})", DataHandlingWarning, stacklevel=2)
        return getattr(import_module(self.module), self.function)(
            data, *self.arguments, **self.options
        )


def _formula(spec: Specification) -> str:
    terms = [quote_name(name) for name in spec.regressors]
    terms += [f"C({quote_name(name)})" for name in spec.categories]
    return f"{quote_name(spec.outcome)} ~ {' + '.join(terms)}"


def _call(spec: Specification) -> _Call:
    """Translate the choices into a function call."""
    panel = {"entity": spec.entity, "time": spec.time}
    clusters = {"cluster": list(spec.cluster)} if spec.cluster else {}
    controls = {"controls": list(spec.regressors)} if spec.regressors else {}
    errors: dict[str, Any] = clusters or {"cov_type": spec.covariance}
    if spec.method == "ols":
        return _Call("fin_econometrics.regression", "ols", (_formula(spec),), errors)
    if spec.method == "fixed_effects":
        effects = {f"{name}_effects": name in spec.effects for name in ("entity", "time")}
        options = {**panel, **effects, **errors}
        return _Call("fin_econometrics.panel", "fixed_effects", (_formula(spec),), options)
    causal = "fin_econometrics.causal"
    if spec.method == "did_2x2":
        options = {"group": spec.group, "post": spec.post, **controls, **clusters}
        return _Call(causal, "did_two_by_two", (spec.outcome,), options)
    if spec.method == "twfe":
        options = {**panel, **controls, **clusters}
        return _Call(causal, "twfe_did", (spec.outcome, spec.treatment), options)
    arguments = (spec.outcome, "first_treated")
    if spec.method == "event_study":
        options = {**panel, "window": spec.window, **controls, **clusters}
        return _Call(causal, "event_study", arguments, options, needs_start=True)
    options = {**panel, "control_group": spec.control_group, **controls}
    complete = (spec.outcome, *spec.regressors)
    return _Call(causal, "callaway_santanna", arguments, options, True, complete)


def check_specification(data: pd.DataFrame, spec: Specification) -> None:
    """Refuse incomplete or contradictory choices before anything is estimated."""
    required = {"被解释变量": spec.outcome}
    if spec.method in ("fixed_effects", "twfe", "event_study", "callaway_santanna"):
        required |= {"个体变量": spec.entity, "时间变量": spec.time}
    if spec.method in ("twfe", "event_study", "callaway_santanna"):
        required["处理变量"] = spec.treatment
    if spec.method == "did_2x2":
        required |= {"处理组变量": spec.group, "政策后变量": spec.post}
    missing = [label for label, value in required.items() if not value]
    if spec.method in ("ols", "fixed_effects") and not (spec.regressors or spec.categories):
        missing.append("解释变量")
    if spec.method == "fixed_effects" and not spec.effects:
        missing.append("固定效应（至少一个）")
    if spec.covariance == "cluster" and not spec.cluster:
        missing.append("聚类变量")
    if missing:
        raise SpecificationError(f"还没有选择：{'、'.join(missing)}")
    require_columns(data, spec.columns)
    special = [spec.outcome, spec.treatment, spec.group, spec.post]
    used = [name for name in [*special, *spec.regressors, *spec.categories] if name]
    repeated = sorted({name for name in used if used.count(name) > 1})
    if repeated:
        raise SpecificationError(f"同一个变量被选了两次：{'、'.join(repeated)}")
    # The estimators add columns with these names and would overwrite the user's.
    added = {"did_2x2": "did", "event_study": "first_treated", "callaway_santanna": "first_treated"}
    if added.get(spec.method) in spec.columns:
        raise SpecificationError(
            f"列名 {added[spec.method]} 由这种方法内部使用，请先在数据文件中给这一列改名"
        )
    for name in spec.categories:
        levels = data[name].nunique()
        if levels > MAX_LEVELS:
            raise SpecificationError(
                f"{name} 有 {levels} 个取值，不适合逐个加入虚拟变量；请使用面板固定效应"
            )


@dataclass(frozen=True)
class Rollout:
    """How a policy spreads over the units, which decides the suitable estimator."""

    text: str
    staggered: bool
    leads: int
    lags: int


def describe_rollout(data: pd.DataFrame, treatment: str, *, entity: str, time: str) -> Rollout:
    """Count treated units and starting dates, and the periods seen before and after."""
    start = first_treatment_period(data, treatment, entity=entity, time=time)
    design = describe_treatment(
        data.assign(first_treated=start), "first_treated", entity=entity, time=time
    )
    if design.cohorts.empty:
        raise DataError("no unit switches into treatment during the sample")
    dates = design.cohorts.index.astype(int).tolist()
    sizes = zip(dates, design.cohorts, strict=True)
    shown = "、".join(f"{date}（{count} 个）" for date, count in list(sizes)[:8])
    more = f" 等 {len(dates)} 批" if len(dates) > 8 else ""
    text = f"开始受到处理的时期：{shown}{more}；从未受到处理：{design.n_never_treated} 个个体"
    if design.n_always_treated:
        text += f"；从样本第一期就受到处理：{design.n_always_treated} 个个体"
    return Rollout(
        text=text,
        staggered=design.staggered,
        leads=int(max(dates) - data[time].min()),
        lags=int(data[time].max() - min(dates)),
    )


def run(data: pd.DataFrame, spec: Specification) -> Outcome:
    """Estimate one specification and collect everything a reader needs to judge it."""
    check_specification(data, spec)
    call = _call(spec)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call.run(data, spec)
    messages = [
        Message(_kind(item.category), str(item.message))
        for item in caught
        if not issubclass(item.category, DeprecationWarning | FutureWarning)
    ]
    if isinstance(result, StaggeredResult):
        outcome = _staggered(data, spec, result)
    elif isinstance(result, EventStudyResult):
        outcome = _event_study(data, spec, result)
    else:
        outcome = _regression(data, spec, result)
    # Notes repeat most warnings; each text is shown once, with its most specific kind.
    unique: dict[str, Message] = {}
    for message in [*messages, *outcome.messages]:
        unique.setdefault(message.chinese, message)
    return replace(outcome, code=call.code(spec), messages=tuple(unique.values()))


def _kind(category: type[Warning]) -> Literal["data", "identification", "estimation"]:
    if issubclass(category, DataHandlingWarning):
        return "data"
    return "identification" if issubclass(category, IdentificationWarning) else "estimation"


def _labels(spec: Specification) -> dict[str, str]:
    """Printed names of terms whose name in the formula is not the column name."""
    labels = {quote_name(name): name for name in spec.columns if quote_name(name) != name}
    if spec.method == "did_2x2":
        labels["did"] = f"{spec.group} x {spec.post}"
    return labels


def _extra_rows(spec: Specification) -> dict[str, str]:
    names = {"entity": spec.entity, "time": spec.time}
    effects = spec.effects
    if spec.method in ("twfe", "event_study"):
        effects = ("entity", "time")
    rows = {f"{names[effect]} fixed effects": "Yes" for effect in effects}
    return rows | {f"{name} dummies": "Yes" for name in spec.categories}


def _is_dummy(name: str) -> bool:
    return name.startswith("C(")


def _regression(data: pd.DataFrame, spec: Specification, model: EstimationResult) -> Outcome:
    labels, extra = _labels(spec), _extra_rows(spec)
    dummies = [name for name in model.params.index if _is_dummy(name)]
    table = regression_table(
        {"(1)": model},
        labels=labels,
        drop=dummies,
        extra_rows={label: [value] for label, value in extra.items()},
        title=f"{model.estimator}: {spec.outcome}",
    )
    figure: Figure | None
    if spec.method in ("ols", "fixed_effects"):
        figure, caption = (
            _magnitudes(spec, model, labels),
            (
                f"解释变量变动一个标准差时 {spec.outcome} 的平均差异，横线为 95% 置信区间。"
                + ("标准差按去除固定效应后的变化计算。" if spec.effects else "")
            ),
        )
        key = [quote_name(name) for name in spec.regressors]
    else:
        figure, caption = (
            _group_means(data, spec),
            (f"处理组与对照组 {spec.outcome} 的平均值；阴影为政策之后。"),
        )
        key = ["did"] if spec.method == "did_2x2" else [quote_name(spec.treatment)]
    estimates = model.coef_table()
    estimates = estimates.loc[[name for name in estimates.index if not _is_dummy(name)]]
    estimates = estimates.loc[sorted(estimates.index, key=lambda name: name not in key)]
    causal = spec.method not in ("ols", "fixed_effects")
    held_fixed = "其他变量和固定效应" if spec.effects else "其他变量"
    readings = [
        _reading(
            labels.get(name, name),
            spec.outcome,
            estimates.T[name],
            effect=causal,
            held_fixed=held_fixed,
        )
        for name in key[:_MAX_READINGS]
        if name in estimates.index
    ]
    return Outcome(
        spec=spec,
        code="",
        model=model,
        estimates=estimates.rename(index=labels),
        table=table,
        figure=figure,
        caption=caption if figure is not None else "",
        messages=tuple(Message("note", note) for note in model.notes),
        readings=tuple(readings),
        caveats=_CAVEATS[spec.method],
        n_input=len(data),
        n_used=model.nobs,
        extra_rows=extra,
    )


def _event_study(data: pd.DataFrame, spec: Specification, result: EventStudyResult) -> Outcome:
    model = result.regression
    names = {time: f"Event time {time}" for time in result.estimates.index}
    names[result.reference] += " (reference)"
    if result.binned:
        first, last = result.binned
        names |= {first: f"Event time <= {first}", last: f"Event time >= {last}"}
    readings = []
    notes = [f"Standard errors: {model.cov_description}.", f"Sample: {model.sample.describe()}."]
    try:
        test = result.pretrend_test()
    except SpecificationError as error:
        readings.append(f"没有做处理前趋势的联合检验：{in_chinese(str(error))}。")
    else:
        numbers = f"{test.distribution} = {test.statistic:.2f}, p = {test.pvalue:.3f}"
        notes.append(f"Joint pre-trend test: {numbers}.")
        verdict = "拒绝" if test.rejects() else "没有拒绝"
        readings.append(
            f"处理前各期系数联合为 0 的检验：p = {test.pvalue:.3f}，在 5% 水平上{verdict}原假设。"
            + ("处理组与对照组在处理前的走势已经不同，平行趋势值得怀疑。" if test.rejects() else "")
        )
    # The end points pool several horizons, so they are left to the figure and the table.
    pooled = result.binned or ()
    for time, row in result.estimates.iterrows():
        if int(str(time)) >= 0 and time not in pooled and len(readings) < _MAX_READINGS:
            readings.append(_reading(f"处理后第 {time} 期", spec.outcome, row, effect=True))
    estimates = result.estimates.rename(index=names)
    table = table_from_frame(
        estimates.drop(columns="statistic").rename(columns=_ENGLISH_HEADERS),
        title=f"Event study: {spec.outcome}",
        notes=[_INTERVAL_NOTE, *notes, *map(_sentence, model.notes)],
    )
    figure = plot_event_time(
        result.estimates, reference_period=result.reference, ylabel=f"Effect on {spec.outcome}"
    )
    return Outcome(
        spec=spec,
        code="",
        model=model,
        estimates=estimates,
        table=table,
        figure=_detached(figure),
        caption=(
            f"相对于处理前一期，处理对 {spec.outcome} 的动态效应；竖线为 95% 置信区间，"
            "虚线左侧为处理之前。"
        ),
        messages=tuple(Message("note", note) for note in model.notes),
        readings=tuple(readings),
        caveats=_CAVEATS[spec.method],
        n_input=len(data),
        n_used=model.nobs,
        extra_rows=_extra_rows(spec),
    )


def _staggered(data: pd.DataFrame, spec: Specification, result: StaggeredResult) -> Outcome:
    events = result.by_event_time
    events = events.rename(index={time: f"Event time {time}" for time in events.index})
    estimates = pd.concat([result.overall.to_frame("Overall ATT").T, events])
    used = data[spec.columns].dropna()
    table = table_from_frame(
        estimates.rename(columns=_ENGLISH_HEADERS),
        title=f"Callaway-Sant'Anna: {spec.outcome}",
        notes=[_INTERVAL_NOTE, f"{result.n_units} units.", *map(_sentence, result.notes)],
    )
    figure = plot_event_time(
        result.by_event_time, reference_period=None, ylabel=f"Effect on {spec.outcome}"
    )
    return Outcome(
        spec=spec,
        code="",
        model=None,
        estimates=estimates,
        table=table,
        figure=_detached(figure),
        caption=f"处理对 {spec.outcome} 的动态效应；竖线为 95% 置信区间，虚线左侧为处理之前。",
        messages=tuple(Message("note", note) for note in result.notes),
        readings=(_reading("处理组的总体平均效应", spec.outcome, result.overall, effect=True),),
        caveats=_CAVEATS[spec.method],
        n_input=len(data),
        n_used=len(used),
        extra_rows={},
    )


def _sentence(note: str) -> str:
    return f"{note[0].upper()}{note[1:]}."


def _reading(
    name: str, outcome: str, row: pd.Series, *, effect: bool, held_fixed: str = "其他变量"
) -> str:
    """Put one coefficient into words without claiming more than it shows."""
    estimate, lower, upper = (float(row[key]) for key in ("coef", "lower", "upper"))
    if not np.isfinite([estimate, lower, upper]).all():
        return f"{name}：估计值 {estimate:.4g}，没有可用的标准误。"
    interval = f"95% 置信区间 [{lower:.4g}, {upper:.4g}]"
    if effect:
        text = f"{name}：{outcome} 的估计效应为 {estimate:.4g}，{interval}。"
    else:
        difference = f"{outcome} 平均相差 {estimate:.4g}（{held_fixed}相同）"
        text = f"{name} 每高 1 个单位，{difference}，{interval}。"
    if lower <= 0 <= upper:
        text += "区间包含 0：数据不能区分正负，但这不等于证明没有影响。"
    return text


def one_sd_effects(spec: Specification, model: EstimationResult) -> EstimationResult:
    """Rescale slopes to a change of one standard deviation, so they can share an axis.

    With fixed effects the deviation of what the effects leave over is used: a change of
    one overall standard deviation may never happen within a firm.
    """
    names = [quote_name(name) for name in spec.regressors]
    exog = model.native.model.exog
    if spec.effects:
        owner = model.native.model.dependent
        groups = {"entity": owner.entity_ids, "time": owner.time_ids}
        values = pd.DataFrame(exog.values2d, columns=model.params.index)[names]
        values = within_transform(values, [np.ravel(groups[effect]) for effect in spec.effects])
    else:
        values = pd.DataFrame(np.asarray(exog), columns=model.params.index)[names]
    deviation = values.std().to_numpy()
    return replace(
        model,
        params=model.params[names] * deviation,
        cov=model.cov.loc[names, names] * np.outer(deviation, deviation),
    )


def _magnitudes(
    spec: Specification, model: EstimationResult, labels: Mapping[str, str]
) -> Figure | None:
    if not spec.regressors:
        return None
    scaled = one_sd_effects(spec, model)
    label = f"Change in {spec.outcome} for a one-SD increase"
    return _detached(plot_coefficients(scaled, labels=labels, xlabel=label))


def _group_means(data: pd.DataFrame, spec: Specification) -> Figure | None:
    """Mean outcomes of treated and control units over time, if there is one policy date."""
    if not spec.time or not pd.api.types.is_numeric_dtype(data[spec.time]):
        return None
    if spec.method == "did_2x2":
        treated, after = data[spec.group] == 1, data.loc[data[spec.post] == 1, spec.time]
        if (data.loc[data[spec.post] == 0, spec.time] >= after.min()).any():
            return None  # the policy date differs between units
        start = after.min()
    else:
        starts = data[data[spec.treatment] == 1].groupby(spec.entity)[spec.time].min()
        if starts.min() != starts.max() or starts.iloc[0] <= data[spec.time].min():
            return None
        treated, start = data[spec.entity].isin(starts.index), starts.iloc[0]
    group = treated.map({True: "Treated", False: "Control"})
    means = data.pivot_table(spec.outcome, index=spec.time, columns=group, aggfunc="mean")
    if len(means) < 2 or means.shape[1] < 2:
        return None
    return _detached(
        plot_time_series(
            means[["Treated", "Control"]],
            shade={"After": (start, means.index.max())},
            xlabel=spec.time,
            ylabel=f"Mean of {spec.outcome}",
        )
    )


def _detached(figure: Any) -> Figure:
    """Release a figure from pyplot, which otherwise keeps every figure in memory."""
    if not isinstance(figure, Figure):
        raise DataError("expected a complete figure")
    plt.close(figure)
    return figure


def comparison_table(outcomes: Mapping[int, Outcome], n_specifications: int) -> ResearchTable:
    """Put several runs side by side and say how many specifications were tried."""
    models = {number: o.model for number, o in outcomes.items() if o.model is not None}
    if not models:
        raise SpecificationError("请至少选择一个可以并排比较的结果")
    chosen = [outcomes[number] for number in models]
    labels: dict[str, str] = {}
    for outcome in chosen:
        labels |= _labels(outcome.spec)
    rows = list(dict.fromkeys(label for outcome in chosen for label in outcome.extra_rows))
    dummies = {name for model in models.values() for name in model.params.index if _is_dummy(name)}
    runs = ", ".join(map(str, models))
    return regression_table(
        list(models.values()),
        labels=labels,
        drop=sorted(dummies),
        extra_rows={row: [o.extra_rows.get(row, "No") for o in chosen] for row in rows},
        title="Comparison of specifications",
        notes=[
            f"Columns show runs {runs} of the log; {n_specifications} different specifications "
            "were run on these data."
        ],
    )
