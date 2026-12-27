"""The parts of the browser workbench that do not depend on the browser."""

import io
import json
import re
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fin_econometrics
from fin_econometrics.app import describe, messages
from fin_econometrics.app.analysis import (
    Specification,
    check_specification,
    comparison_table,
    describe_rollout,
    one_sd_effects,
    run,
)
from fin_econometrics.app.datafile import (
    SAMPLES,
    Preparation,
    binary_columns,
    check_data,
    convert_time,
    guess_identifiers,
    needs_conversion,
    numbers_as_text,
    preparation_code,
    prepare,
    read_table,
    sample_source,
)
from fin_econometrics.app.export import FORMATS, outcome_report, tables_report, to_bytes
from fin_econometrics.app.messages import in_chinese
from fin_econometrics.app.runlog import FOLDER_VARIABLE, RunLog, overview
from fin_econometrics.regression import ols
from fin_econometrics.utils.exceptions import DataError, FinEconError, SpecificationError

FIRMS = "股票代码,年份,投资率\n000001,2020,0.1\n000001,2021,0.2\n600000,2020,\n"
CLUSTER = {"covariance": "cluster", "cluster": ("unit",)}
PANEL = {"entity": "unit", "time": "period"}
FIRM = {"covariance": "cluster", "cluster": ("firm",)}
SPECIFICATIONS = {
    "ols": (
        "corporate_investment",
        Specification("ols", "investment", ("tobin_q", "size"), ("industry",), **FIRM),
    ),
    "ols_robust": (
        "corporate_investment",
        Specification("ols", "investment", ("tobin_q",), covariance="HC3"),
    ),
    "fixed_effects": (
        "corporate_investment",
        Specification(
            "fixed_effects",
            "investment",
            ("tobin_q", "cash_flow"),
            entity="firm",
            time="year",
            effects=("entity", "time"),
            covariance="driscoll-kraay",
        ),
    ),
    "did_2x2": (
        "policy_common",
        Specification("did_2x2", "y", group="ever_treated", post="post", time="period", **CLUSTER),
    ),
    "twfe": ("policy_common", Specification("twfe", "y", treatment="treated", **PANEL, **CLUSTER)),
    "event_study": (
        "policy_staggered",
        Specification("event_study", "y", treatment="treated", window=(-3, 4), **PANEL, **CLUSTER),
    ),
    "callaway_santanna": (
        "policy_staggered",
        Specification(
            "callaway_santanna", "y", treatment="treated", control_group="never_treated", **PANEL
        ),
    ),
}


@pytest.fixture(scope="module")
def samples():
    return {key: sample_source(key) for key in SAMPLES}


@pytest.fixture(scope="module")
def outcomes(samples):
    return {name: run(samples[key].frame, spec) for name, (key, spec) in SPECIFICATIONS.items()}


# Reading ---------------------------------------------------------------------------------
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gb18030"])
def test_chinese_csv_keeps_names_and_leading_zeros(encoding):
    source = read_table("公司.csv", FIRMS.encode(encoding))
    assert source.frame.columns.tolist() == ["股票代码", "年份", "投资率"]
    assert source.frame["股票代码"].tolist() == ["000001", "000001", "600000"]
    assert source.frame["投资率"].isna().sum() == 1
    assert guess_identifiers(source.frame) == ("股票代码", "年份")


def test_separator_is_recognised():
    frame = read_table("a.csv", b"a;b\n1;2\n3;4\n").frame
    assert frame.to_dict("list") == {"a": [1, 3], "b": [2, 4]}


def test_excel_with_labels_and_units_below_the_header():
    buffer = io.BytesIO()
    rows = [["证券代码", "营业收入"], ["", "元"], ["000001", 5.5], ["000002", 6.5]]
    with pd.ExcelWriter(buffer) as writer:
        pd.DataFrame({"x": [1]}).to_excel(writer, sheet_name="first", index=False)
        pd.DataFrame(rows, columns=["Stkcd", "Revenue"]).to_excel(
            writer, sheet_name="data", index=False
        )
    source = read_table("a.xlsx", buffer.getvalue(), sheet="data", skip_rows=2)
    assert source.frame["Revenue"].tolist() == [5.5, 6.5]
    assert source.frame["Stkcd"].tolist() == ["000001", "000002"]
    assert read_table("a.xlsx", buffer.getvalue()).frame.columns.tolist() == ["x"]


@pytest.mark.parametrize(
    ("name", "content", "options", "message"),
    [
        ("a.dta", b"x", {}, "不支持"),
        ("a.csv", b"", {}, "无法读取"),
        ("a.csv", b"a,b\n", {}, "没有数据行"),
        ("a.csv", b"a, a\n1,2\n", {}, "列名重复"),
        ("a.xlsx", b"not a workbook", {}, "无法作为 .xlsx"),
        ("a.csv", "公司\n甲\n".encode("gb18030"), {"encoding": "utf-8-sig"}, "不是 utf-8-sig"),
    ],
)
def test_unreadable_files_are_explained(name, content, options, message):
    with pytest.raises(DataError, match=message):
        read_table(name, content, **options)


# Time ------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("values", "frequency", "expected"),
    [
        (["2020-12-31", "2021-12-31"], "year", [2020, 2021]),
        (["2020年12月31日", "2021年1月31日"], "month", [2020 * 12 + 12, 2021 * 12 + 1]),
        (["2020/9/30", "2020/12/31"], "quarter", [2020 * 4 + 3, 2020 * 4 + 4]),
        ([202011, 202101], "month", [2020 * 12 + 11, 2021 * 12 + 1]),
        ([20201231, 20210331], "quarter", [2020 * 4 + 4, 2021 * 4 + 1]),
        (pd.to_datetime(["2020-01-31", "2020-02-29"]), "month", [24241, 24242]),
        ([2019, 2020], "year", [2019, 2020]),
    ],
)
def test_time_becomes_a_counter(values, frequency, expected):
    result = convert_time(pd.Series(values, name="t"), frequency)
    assert result.tolist() == expected
    assert not needs_conversion(result)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (["01/02/2020"], "不明确"),
        (["2020-12-31", None], "缺失值"),
        ([1.5], "小数"),
        ([1, 2], "不换算"),
        (["第一期"], "无法识别"),
    ],
)
def test_unclear_dates_are_refused(values, message):
    with pytest.raises(DataError, match=message):
        convert_time(pd.Series(values, name="t"), "year")


def test_dates_need_conversion_and_counters_do_not():
    for values in (["2020-12-31"], [20201231], [202012], pd.to_datetime(["2020-01-01"]), [1.5]):
        assert needs_conversion(pd.Series(values))
    for values in ([2020, 2021], [1, 2, 3], [1.0, np.nan]):
        assert not needs_conversion(pd.Series(values))


# Preparation -----------------------------------------------------------------------------
@pytest.fixture
def messy():
    lines = [f"{firm},{year}-12-31,{firm + year % 7},{firm * 10}" for firm in range(1, 21)
             for year in (2019, 2020, 2021)]  # fmt: skip
    lines[4] = lines[4].rsplit(",", 1)[0] + ",--"
    lines[8] = "3,2021-12-31,99999,30"
    text = "\n".join(["firm,date,x,sales", *lines, lines[-1]])
    return read_table("messy.csv", text.encode())


def test_preparation_reports_every_change_and_keeps_the_original(messy):
    before = messy.frame.copy()
    choices = Preparation(
        drop_duplicate_rows=True,
        to_numeric=("sales",),
        time="date",
        frequency="year",
        winsorize=("x",),
        lower=0.02,
        upper=0.98,
    )
    prepared = prepare(messy, choices)
    pd.testing.assert_frame_equal(messy.frame, before)
    assert len(prepared.frame) == len(before) - 1
    assert prepared.frame["sales"].isna().sum() == 1
    assert prepared.time == "date_year"
    assert prepared.frame["x"].max() < 99999
    text = "\n".join(prepared.steps)
    assert "删除完全重复的行：1 行" in text
    assert "1 个无法识别" in text
    assert "date_year" in text
    changed = (prepared.frame["x"] != before.drop_duplicates()["x"]).sum()
    assert f"x {changed} 个值" in text


def test_preparation_without_choices_changes_nothing(messy):
    prepared = prepare(messy, Preparation())
    pd.testing.assert_frame_equal(prepared.frame, messy.frame)
    assert prepared.steps == ()
    assert Preparation(time="date", lower=0.05).settings() == {}


def test_preparation_code_rebuilds_the_table(messy, tmp_path, monkeypatch):
    lines = messy.frame.to_csv(index=False).encode()
    (tmp_path / "messy.csv").write_bytes(lines)
    monkeypatch.chdir(tmp_path)
    source = read_table("messy.csv", lines)
    choices = Preparation(True, ("sales",), "date", "month", ("x",), 0.05, 0.95, True)
    scope: dict = {}
    exec(preparation_code(source, choices), scope)
    pd.testing.assert_frame_equal(scope["data"], prepare(source, choices).frame)


def test_checks_find_what_was_planted(messy):
    check = check_data(messy.frame)
    text = " ".join(in_chinese(message) for _, message in check.findings)
    assert "有 1 行与前面的行完全重复" in text
    assert "sales 看起来是数字" in text
    assert numbers_as_text(messy.frame) == {"sales": "--"}
    assert check.variables.set_index("变量").loc["x", "极端值"] == 1

    prepared = prepare(messy, Preparation(time="date", frequency="year"))
    check = check_data(prepared.frame, "firm", "date_year")
    assert any("组合重复" in in_chinese(message) for _, message in check.findings)
    incomplete = prepared.frame.assign(firm=prepared.frame["firm"].where(lambda s: s > 1))
    assert ("error", "有 3 行缺少 firm 或 date_year") in check_data(
        incomplete, "firm", "date_year"
    ).findings


def test_binary_columns_need_both_values():
    frame = pd.DataFrame(
        {"a": [0, 1], "b": [1, 1], "c": [0, 2], "d": [True, False], "e": ["0", "1"]}
    )
    assert binary_columns(frame) == ["a", "d"]


# Estimation ------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(SPECIFICATIONS))
def test_displayed_code_reproduces_the_result(name, samples, outcomes, capsys):
    key, _ = SPECIFICATIONS[name]
    scope: dict = {}
    exec(f"{preparation_code(samples[key], Preparation())}\n\n{outcomes[name].code}", scope)
    result, shown = scope["result"], outcomes[name].estimates["coef"].to_numpy()
    if name == "callaway_santanna":
        expected = [result.overall["coef"], *result.by_event_time["coef"]]
    elif name == "event_study":
        expected = result.estimates["coef"]
    else:
        terms = [term for term in result.params.index if not term.startswith("C(")]
        assert sorted(result.params[terms]) == pytest.approx(sorted(shown))
        return
    assert np.asarray(expected) == pytest.approx(shown)


def test_results_are_complete(outcomes):
    for name, outcome in outcomes.items():
        assert outcome.figure is not None, name
        assert outcome.readings, name
        assert outcome.caveats, name
        assert outcome.n_used <= outcome.n_input
        record = json.loads(json.dumps(outcome.record()))
        assert record["coefficients"], name


def test_did_recovers_the_simulated_effect(outcomes):
    for name in ("did_2x2", "twfe"):
        row = outcomes[name].estimates.iloc[0]
        assert row["lower"] < 0.5 < row["upper"] or abs(row["coef"] - 0.5) < 3 * row["std_error"]


def test_categories_are_not_listed_but_mentioned(outcomes):
    outcome = outcomes["ols"]
    assert not [term for term in outcome.estimates.index if term.startswith("C(")]
    text = str(outcome.table)
    assert "industry dummies" in text
    assert "Coefficients not shown" in text


def test_one_sd_effects_equal_a_regression_on_standardised_variables(samples, outcomes):
    data = samples["corporate_investment"].frame
    outcome = outcomes["ols_robust"]
    scaled = one_sd_effects(outcome.spec, outcome.model)
    z = data.assign(tobin_q=(data["tobin_q"] - data["tobin_q"].mean()) / data["tobin_q"].std())
    direct = ols(z, "investment ~ tobin_q", cov_type="HC3")
    assert scaled.params["tobin_q"] == pytest.approx(direct.params["tobin_q"])
    assert scaled.std_errors["tobin_q"] == pytest.approx(direct.std_errors["tobin_q"])


def test_missing_values_are_reported_in_every_method(samples):
    for key, spec in SPECIFICATIONS.values():
        data = samples[key].frame.copy()
        data[spec.outcome] = data[spec.outcome].mask(np.arange(len(data)) % 50 == 7)
        outcome = run(data, spec)
        assert outcome.n_used < outcome.n_input
        texts = [message.chinese for message in outcome.messages if message.kind == "data"]
        assert any("缺失值没有进入估计" in text for text in texts), spec.method


def test_names_with_spaces_and_chinese_names(samples):
    data = samples["corporate_investment"].frame.rename(
        columns={"tobin_q": "Tobin Q", "investment": "投资率"}
    )
    spec = Specification("ols", "投资率", ("Tobin Q",), covariance="HC1")
    outcome = run(data, spec)
    assert outcome.estimates.index[0] == "Tobin Q"
    assert "Q(" not in str(outcome.table)


def test_intervals_with_zero_are_not_called_no_effect(samples):
    data = samples["corporate_investment"].frame
    noise = np.random.default_rng(0).normal(size=len(data))
    outcome = run(data.assign(noise=noise), Specification("ols", "investment", ("noise",),
                                                          covariance="HC1"))  # fmt: skip
    assert "不等于证明没有影响" in outcome.readings[0]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"outcome": ""}, "被解释变量"),
        ({"regressors": (), "categories": ()}, "解释变量"),
        ({"cluster": ()}, "聚类变量"),
        ({"regressors": ("investment",)}, "选了两次"),
        ({"categories": ("tobin_q",)}, "选了两次"),
        ({"categories": ("size_group",)}, "不适合"),
    ],
)
def test_incomplete_choices_are_refused(samples, changes, message):
    data = samples["corporate_investment"].frame
    data = data.assign(size_group=np.arange(len(data)))
    spec = replace(SPECIFICATIONS["ols"][1], **changes)
    with pytest.raises(SpecificationError, match=message):
        check_specification(data, spec)


def test_columns_used_internally_are_not_overwritten(samples):
    data = samples["policy_common"].frame.assign(did=1.0, first_treated=2.0)
    spec = replace(SPECIFICATIONS["did_2x2"][1], regressors=("did",))
    with pytest.raises(SpecificationError, match="did"):
        check_specification(data, spec)
    spec = replace(SPECIFICATIONS["event_study"][1], regressors=("first_treated",))
    with pytest.raises(SpecificationError, match="first_treated"):
        check_specification(data, spec)


def test_rollout_describes_the_timing(samples):
    panel = {"entity": "unit", "time": "period"}
    staggered = describe_rollout(samples["policy_staggered"].frame, "treated", **panel)
    assert staggered.staggered
    assert "5（105 个）" in staggered.text
    assert (staggered.leads, staggered.lags) == (8, 7)
    assert not describe_rollout(samples["policy_common"].frame, "treated", **panel).staggered
    with pytest.raises(DataError):
        describe_rollout(samples["policy_common"].frame, "ever_treated", **panel)


def test_comparison_says_how_many_specifications_were_tried(outcomes):
    chosen = {3: outcomes["ols"], 7: outcomes["fixed_effects"]}
    table = comparison_table(chosen, 12)
    text = str(table)
    assert "runs 3, 7" in text
    assert "12 different specifications" in text
    assert "Yes" in text
    assert "No" in text
    with pytest.raises(SpecificationError):
        comparison_table({1: outcomes["callaway_santanna"]}, 1)


# Messages --------------------------------------------------------------------------------
def test_errors_of_the_estimators_are_translated(samples):
    firms, policy = samples["corporate_investment"].frame, samples["policy_common"].frame
    staggered = samples["policy_staggered"].frame
    _, ols_spec = SPECIFICATIONS["ols_robust"]
    _, fe_spec = SPECIFICATIONS["fixed_effects"]
    _, twfe_spec = SPECIFICATIONS["twfe"]
    _, cs_spec = SPECIFICATIONS["callaway_santanna"]
    everyone = staggered[staggered["ever_treated"] == 1]
    cases = [
        (
            firms.assign(twice=2 * firms["tobin_q"]),
            replace(ols_spec, regressors=("tobin_q", "twice")),
        ),
        (firms.assign(tobin_q=np.inf), ols_spec),
        (firms.assign(tobin_q=np.nan), ols_spec),
        (firms.head(2), ols_spec),
        (firms, replace(fe_spec, regressors=("exposure",))),
        (pd.concat([firms, firms.head(3)]), fe_spec),
        (firms.assign(year=firms["year"].astype(str)), fe_spec),
        (policy.assign(treated=policy["treated"] * 2), twfe_spec),
        (policy.assign(treated=1 - policy["treated"]), twfe_spec),
        (staggered.assign(period=20200000 + staggered["period"] * 100 + 1), cs_spec),
        (everyone, cs_spec),
    ]
    for data, spec in cases:
        with pytest.raises(FinEconError) as caught:
            run(data, spec)
        assert re.search(r"[\u4e00-\u9fff]", in_chinese(str(caught.value))), caught.value


def test_warnings_and_notes_are_translated(samples, outcomes):
    few = samples["policy_staggered"].frame.query("unit % 30 == 0")
    warned = run(few, replace(SPECIFICATIONS["twfe"][1]))
    for outcome in [*outcomes.values(), warned]:
        for message in outcome.messages:
            assert re.search(r"[\u4e00-\u9fff]", message.chinese), message.text
    assert {"identification", "estimation"} <= {message.kind for message in warned.messages}


def test_every_translation_still_has_its_original():
    """A reworded English message would silently lose its translation."""
    folder = Path(fin_econometrics.__file__).parent
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in folder.rglob("*.py")
        if path.name != "messages.py"
    )
    joined = re.sub(r"\"\s*\n\s*f?\"", "", source)
    # Issued by diff-diff or put together at run time; they occur in the results tested above.
    elsewhere = (
        "Unbalanced panel",
        "control group",
        "standard errors: analytic",
        r"(\d+) rows share",
    )
    lost = []
    for pattern, _ in messages._TRANSLATIONS:
        parts = re.split(r"\\[dS]\+?|\(.*?\)|[\\()\[\].*+?{}'|]+", pattern)
        if max(parts, key=len).strip() not in joined and not pattern.startswith(elsewhere):
            lost.append(pattern)
    assert not lost


def test_unknown_messages_are_shown_unchanged():
    assert in_chinese("Something new.") == "Something new."


# Log -------------------------------------------------------------------------------------
def _record(outcome="y", sha="a", **more):
    settings = {"method": "ols", "outcome": outcome, "regressors": ["x"]}
    data = {"name": "file.csv", "sha256": sha}
    return {"data": data, "preparation": {}, "settings": settings, "status": "ok", **more}


def test_log_keeps_every_run(tmp_path):
    log = RunLog(tmp_path / "deep" / "runs.jsonl")
    assert log.read() == ([], 0)
    coefficients = [{"term": "x", "coef": 0.5, "std_error": 0.1, "pvalue": 0.001}]
    assert log.append(_record(coefficients=coefficients, nobs=10)) == 1
    assert log.append(_record(status="failed", error="失败原因")) == 2
    assert log.append(_record("z")) == 3
    assert log.append(_record("z", sha="b")) == 4
    with log.path.open("a", encoding="utf-8") as handle:
        handle.write("damaged\n")
    runs, damaged = log.read()
    assert [run["number"] for run in runs] == [1, 2, 3, 4]
    assert damaged == 1
    assert "pandas" in runs[0]["packages"]
    # Runs 1 and 2 are the same specification.
    assert log.count_specifications("a") == 2
    assert log.append(_record()) == 5

    table = overview(runs, {"ols": "OLS"}).set_index("编号")
    assert table.index.tolist() == [4, 3, 2, 1]
    assert table.loc[1, "第一个系数"] == "x = 0.5***"
    assert table.loc[2, "状态"] == "失败"
    assert table.loc[2, "说明"] == "失败原因"


def test_log_folder_can_be_moved(tmp_path, monkeypatch):
    monkeypatch.setenv(FOLDER_VARIABLE, str(tmp_path))
    assert RunLog.default().path == tmp_path / "runs.jsonl"
    monkeypatch.delenv(FOLDER_VARIABLE)
    assert RunLog.default().path == Path("reports/workbench/runs.jsonl")


# Descriptive tables and files ------------------------------------------------------------
def test_descriptive_tables(samples):
    data = samples["corporate_investment"].frame.copy()
    data.loc[data.index[:5], "size"] = np.nan
    data["large"] = (data["size"] > data["size"].median()).astype(int)
    result = describe.summary(data, ["size", "tobin_q"])
    assert result.frame.loc["size", "Mean"] == pytest.approx(data["size"].mean())
    assert "N differs" in str(result.table)
    related = describe.correlations(data, ["size", "tobin_q"], "spearman")
    expected = data["size"].corr(data["tobin_q"], method="spearman")
    assert related.frame.loc["size", "tobin_q"] == pytest.approx(expected)
    two = describe.by_group(data, "large", ["tobin_q"])
    assert "Welch" in str(two.table)
    many = describe.by_group(data, "industry", ["tobin_q", "size"])
    assert many.frame.loc[("size", 3), "Mean"] == pytest.approx(
        data.loc[data["industry"] == 3, "size"].mean()
    )
    for call in (
        lambda: describe.correlations(data, ["size"], "pearson"),
        lambda: describe.by_group(data, "firm", ["size"]),
        lambda: describe.by_group(data, "large", ["large"]),
    ):
        with pytest.raises(SpecificationError):
            call()


def test_files_contain_results_settings_and_warnings(samples, outcomes):
    docx = pytest.importorskip("docx")
    source = samples["policy_staggered"]
    prepared = prepare(source, Preparation(winsorize=("y",)))
    report = outcome_report(outcomes["event_study"], source, prepared, number=4, n_specifications=9)
    document = docx.Document(io.BytesIO(to_bytes(report, "Word")))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    cells = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
    assert "处理分批开始" in text
    assert "Joint pre-trend test" in text
    assert "第 4 次；对这份数据共运行过 9 个不同设定" in cells
    assert any(cell.startswith("缩尾") for cell in cells)
    assert f"{outcomes['event_study'].estimates.loc['Event time 0', 'coef']:.3f}" in cells
    assert len(document.inline_shapes) == 1

    sheets = pd.read_excel(io.BytesIO(to_bytes(report, "Excel")), sheet_name=None, header=None)
    assert any("Event time 0" in frame.to_string() for frame in sheets.values())
    assert "处理分批开始" in "".join(sheets["Text"][0])

    with zipfile.ZipFile(io.BytesIO(to_bytes(report, "LaTeX"))) as archive:
        names = archive.namelist()
        assert "report.tex" in names
        assert any(name.endswith(".pdf") for name in names)
        assert "Event time 0" in archive.read("report.tex").decode("utf-8")
    assert set(FORMATS) == {"Word", "Excel", "LaTeX"}


def test_descriptive_report(samples):
    source = samples["corporate_investment"]
    table = describe.summary(source.frame, ["size"]).table
    report = tables_report("描述统计", [table], source, prepare(source, Preparation()))
    text = zipfile.ZipFile(io.BytesIO(to_bytes(report, "LaTeX"))).read("report.tex").decode("utf-8")
    assert "Descriptive statistics" in text
    assert source.sha256[:16] in text
