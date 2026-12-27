"""Use every page of the workbench the way a visitor would, without a browser."""

import json
from pathlib import Path

import numpy as np
import pytest

import fin_econometrics
from fin_econometrics.data.synthetic import corporate_panel

testing = pytest.importorskip("streamlit.testing.v1")
SCRIPT = Path(fin_econometrics.__file__).parent / "app" / "streamlit_app.py"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("FINECON_APP_FOLDER", str(tmp_path))
    return testing.AppTest.from_file(str(SCRIPT), default_timeout=60).run()


def runs(tmp_path):
    text = (tmp_path / "runs.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def check(app):
    assert not app.exception, [error.value for error in app.exception]
    return app


def go(app, page):
    return check(app.switch_page(f"app_pages/{page}.py").run())


def click(app, key):
    return check(app.button(key=key).click().run())


def menu(app, label):
    """The menu whose label starts with the given text."""
    return next(
        widget for widget in [*app.selectbox, *app.multiselect] if widget.label.startswith(label)
    )


def load_sample(app, key):
    go(app, "data")
    check(app.segmented_control(key="source_kind").set_value("sample").run())
    check(app.selectbox(key="sample").set_value(key).run())
    return click(app, "load_sample")


def alerts(app):
    return "\n".join(box.value for box in [*app.error, *app.warning, *app.info])


def test_pages_without_data_lead_to_the_data_page(app):
    for page in ("descriptive", "regression", "did"):
        assert "请先在“数据”页面" in alerts(go(app, page))
    assert "还没有运行过" in alerts(go(app, "log"))


def test_upload_check_convert_and_estimate(app, tmp_path):
    panel = corporate_panel(60, 6, seed=3).frame
    table = panel[["firm", "year", "investment", "tobin_q"]].copy()
    table["firm"] = table["firm"].map("{:06d}".format)
    table["year"] = table["year"].astype(str) + "-12-31"
    table.loc[5, "tobin_q"] = np.nan
    table.columns = ["证券代码", "统计截止日期", "投资率", "托宾Q"]
    content = table.to_csv(index=False).encode("gb18030")
    check(app.file_uploader[0].upload("样本.csv", content).run())
    assert "GB18030" in app.success[0].value
    assert menu(app, "个体变量").value == "证券代码"
    assert menu(app, "时间变量").value == "统计截止日期"
    assert any("请按数据的频率选择" in box.value for box in app.warning)

    frequency = next(w for w in app.segmented_control if w.label == "时间换算")
    check(frequency.set_value("year").run())
    assert "请按数据的频率选择" not in alerts(app)
    check(menu(app, "缩尾").select("投资率").run())
    assert any("缩尾（全样本 1.0% 与 99.0% 分位数）" in text.value for text in app.markdown)

    go(app, "regression")
    check(app.segmented_control(key="regression_method").set_value("fixed_effects").run())
    check(menu(app, "被解释变量").select("投资率").run())
    check(menu(app, "解释变量").select("托宾Q").run())
    click(app, "run_regression")
    assert "360 行中有 1 行因缺失值没有进入估计" in alerts(app)
    assert app.dataframe[0].value.index.tolist() == ["托宾Q"]
    (run,) = runs(tmp_path)
    assert run["status"] == "ok"
    assert run["settings"]["effects"] == ["entity", "time"]
    assert run["settings"]["time"] == "统计截止日期_year"
    assert run["preparation"]["winsorize"] == ["投资率"]
    assert run["nobs"] == 359

    # The data and all choices are still there after visiting other pages.
    go(app, "data")
    assert menu(app, "缩尾").value == ["投资率"]
    go(app, "regression")
    assert menu(app, "解释变量").value == ["托宾Q"]
    assert app.subheader[0].value.startswith("第 1 次运行")
    assert "修改之前的结果" not in alerts(app)


def test_unreadable_upload_does_not_leave_old_data_in_use(app):
    load_sample(app, "corporate_investment")
    check(app.segmented_control(key="source_kind").set_value("upload").run())
    check(app.file_uploader[0].upload("empty.csv", b"a,b\n").run())
    assert "没有数据行" in alerts(app)
    assert "请先在“数据”页面" in alerts(go(app, "regression"))


def test_descriptive_page(app):
    load_sample(app, "corporate_investment")
    go(app, "descriptive")
    assert "investment" in app.dataframe[0].value.index
    check(app.segmented_control(key="correlation_method").set_value("spearman").run())
    assert any("Spearman correlations" in text.value for text in app.markdown)
    check(menu(app, "分组变量").select("industry").run())
    assert "Mean" in app.dataframe[1].value.columns
    check(menu(app, "变量").set_value([]).run())
    assert "至少选择一个变量" in alerts(app)


def test_every_run_is_logged_and_can_be_compared(app, tmp_path):
    load_sample(app, "corporate_investment")
    go(app, "regression")
    click(app, "run_regression")
    assert "还没有选择：被解释变量、解释变量" in alerts(app)
    assert not (tmp_path / "runs.jsonl").exists()

    check(menu(app, "被解释变量").select("investment").run())
    check(menu(app, "解释变量").select("tobin_q").run())
    click(app, "run_regression")
    check(app.segmented_control(key="regression_method").set_value("fixed_effects").run())
    assert "修改之前的结果" in alerts(app)
    click(app, "run_regression")
    assert "修改之前的结果" not in alerts(app)
    # Does not vary over time, so the firm effects absorb it.
    check(menu(app, "解释变量").set_value(["exposure"]).run())
    click(app, "run_regression")
    assert "被固定效应" in alerts(app)
    assert not app.subheader
    assert [run["status"] for run in runs(tmp_path)] == ["ok", "ok", "failed"]

    go(app, "log")
    assert app.dataframe[0].value["状态"].tolist() == ["失败", "完成", "完成"]
    check(app.multiselect(key="log_compare").set_value([1, 2]).run())
    table = next(text.value for text in app.markdown if "Comparison of" in text.value)
    assert "3 different specifications were run" in table
    check(menu(app, "运行").select(2).run())
    assert any("第 2 次运行" in title.value for title in app.subheader)


@pytest.mark.parametrize("method", ["twfe", "event_study", "callaway_santanna"])
def test_staggered_policy(app, tmp_path, method):
    pytest.importorskip("diff_diff")
    load_sample(app, "policy_staggered")
    go(app, "did")
    check(app.segmented_control(key="did_method").set_value(method).run())
    check(menu(app, "处理变量").select("treated").run())
    assert any("5（105 个）" in caption.value for caption in app.caption)
    check(menu(app, "被解释变量").select("y").run())
    click(app, "run_did")
    assert runs(tmp_path)[0]["settings"]["method"] == method
    assert ("分批开始，建议" in alerts(app)) == (method != "callaway_santanna")


def test_two_by_two(app, tmp_path):
    load_sample(app, "policy_common")
    go(app, "did")
    check(menu(app, "处理组").select("ever_treated").run())
    check(menu(app, "政策后").select("post").run())
    check(menu(app, "被解释变量").select("y").run())
    click(app, "run_did")
    (run,) = runs(tmp_path)
    first = run["coefficients"][0]
    assert first["term"] == "ever_treated x post"
    assert abs(first["coef"] - 0.5) < 4 * first["std_error"]
    # A treatment without a start cannot be used by the other methods.
    check(app.segmented_control(key="did_method").set_value("twfe").run())
    check(menu(app, "处理变量").select("ever_treated").run())
    assert "没有个体开始受到处理" in alerts(app)
