"""Tables and reports."""

import csv

import numpy as np
import openpyxl
import pandas as pd
import pytest

from fin_econometrics import reporting as rp
from fin_econometrics import visualization as viz
from fin_econometrics.data.synthetic import linear_data
from fin_econometrics.regression import ols
from fin_econometrics.utils import DataError, DataHandlingWarning, SpecificationError


@pytest.fixture(scope="module")
def models():
    frame = linear_data(300, seed=1).frame
    short = ols(frame, "y ~ x1", cov_type="conventional")
    long = ols(frame, "y ~ x1 + x2", cov_type="HC1")
    return {"(1)": short, "(2)": long}


@pytest.fixture(scope="module")
def table(models):
    return rp.regression_table(
        models,
        labels={"x1": "EPU_index & more"},
        title="投资 50%",
        extra_rows={"FE": ["No", "Yes"]},
    )


def test_numbers_in_the_table_are_the_estimates(models, table):
    frame = table.to_frame()
    long = models["(2)"]
    assert frame.loc["EPU_index & more", "(2)"] == f"{long.params['x1']:.3f}***"
    position = list(frame.index).index("EPU_index & more") + 1
    assert frame["(2)"].iloc[position] == f"({long.std_errors['x1']:.3f})"
    assert frame.loc["Observations"].tolist() == ["300", "300"]
    assert frame.loc["x2", "(1)"] == ""
    assert frame.index.tolist().index("Intercept") > frame.index.tolist().index("x2")


def test_notes_disclose_standard_errors_samples_and_hidden_rows():
    frame = linear_data(100, seed=2).frame
    frame.loc[0, "x1"] = np.nan
    with pytest.warns(DataHandlingWarning):
        model = ols(frame, "y ~ x1 + x2")
    notes = " ".join(rp.regression_table([model], drop=["x2"]).notes)
    assert "HC1" in notes
    assert "Coefficients not shown: x2" in notes
    assert "99 of 100 observations used" in notes
    assert "*** p < 0.01" in notes


def test_different_standard_errors_are_labelled_per_column(table):
    assert "(1): conventional" in table.notes[0]
    assert "(2): heteroskedasticity-robust" in table.notes[0]


@pytest.mark.parametrize("kind", ["std_error", "statistic", "conf_int"])
def test_uncertainty_options_and_no_stars(models, kind):
    table = rp.regression_table(models, uncertainty=kind, stars=None)
    assert "*" not in "".join(table.to_frame()["(2)"])


def test_invalid_requests(models):
    with pytest.raises(SpecificationError, match="not found"):
        rp.regression_table(models, keep=["zzz"])
    with pytest.raises(SpecificationError, match="needs 2 values"):
        rp.regression_table(models, extra_rows={"FE": ["Yes"]})
    with pytest.raises(DataError, match="needs 2 cells"):
        rp.ResearchTable(("a", "b"), ((("x",),),))


def test_latex_is_escaped(table):
    latex = table.to_latex()
    assert r"EPU\_index \& more" in latex
    assert r"投资 50\%" in latex
    assert "$^{***}$" in latex
    assert "$-$0." in latex
    assert r"\begin{tabular}{lrr}" in latex


def test_html_and_markdown_are_escaped():
    table = rp.table_from_frame(pd.DataFrame({"a|b": ["<x>", "1*"]}), title="T<1>")
    assert "&lt;x&gt;" in table.to_html()
    assert "T&lt;1&gt;" in table.to_html()
    assert r"a\|b" in table.to_markdown()
    assert r"1\*" in table.to_markdown()


def test_csv_and_excel_round_trip(tmp_path):
    frame = pd.DataFrame({"mean": [0.123456, np.nan], "n": [10, 2000], "s": ["=1+1", "中文"]})
    table = rp.table_from_frame(frame.set_axis(["甲", "乙"], axis=0), title="表", decimals=2)
    path = table.save(tmp_path / "out" / "t.csv")
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        assert list(csv.reader(handle))[2] == ["甲", "0.12", "10", "=1+1"]
    sheet = openpyxl.load_workbook(table.save(tmp_path / "t.xlsx")).active
    assert sheet["B3"].value == pytest.approx(0.123456)
    assert sheet["B3"].number_format == "#,##0.00"
    assert sheet["C4"].value == 2000
    assert sheet["D3"].data_type == "s", "text starting with '=' must not become a formula"


def test_integer_columns_stay_integers_next_to_floats():
    table = rp.table_from_frame(pd.DataFrame({"n": [5], "x": [1.5]}))
    assert table.to_frame().iloc[0].tolist() == ["5", "1.500"]


def test_report_exports(tmp_path, table, models):
    figure = viz.plot_coefficients(models["(2)"])
    report = rp.Report("研究报告 <1>").heading("结果").text("a < b & c").table(table)
    report.figure(figure, "系数")
    html = report.save(tmp_path / "r.html").read_text(encoding="utf-8")
    assert "a &lt; b &amp; c" in html
    assert "data:image/png;base64," in html
    markdown = report.save(tmp_path / "r.md").read_text(encoding="utf-8")
    assert "r_figures/figure_1.png" in markdown
    assert (tmp_path / "r_figures" / "figure_1.png").exists()
    latex = report.save(tmp_path / "r.tex").read_text(encoding="utf-8")
    assert r"\usepackage[UTF8]{ctex}" in latex
    assert (tmp_path / "r_figures" / "figure_1.pdf").exists()
    workbook = openpyxl.load_workbook(report.save(tmp_path / "r.xlsx"))
    assert workbook.sheetnames == ["Table 1", "Text"]
    assert [row[0].value for row in workbook["Text"]] == ["结果", "a < b & c"]
    with pytest.raises(DataError, match="unsupported"):
        report.save(tmp_path / "r.pptx")


def test_plain_text_is_aligned_and_unescaped(models):
    text = str(rp.regression_table(models, title="Results"))
    lines = text.splitlines()
    assert lines[0] == "Results"
    assert "\\*" not in text
    body = lines[lines.index(lines[1]) : [i for i, x in enumerate(lines) if x == lines[1]][-1]]
    assert max(len(line) for line in body) == len(lines[1])


def test_word_file_has_the_same_cells_and_three_rules(table, tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document(str(table.save(tmp_path / "table.docx")))
    (grid,) = document.tables
    cells = [[cell.text for cell in row.cells] for row in grid.rows]
    assert cells[0] == list(table.columns)
    assert cells[1] == list(table.subheader)
    assert [row[1:] for row in cells[2:]] == table.to_frame().iloc[1:].to_numpy().tolist()
    text = [paragraph.text for paragraph in document.paragraphs]
    assert text[0] == "投资 50%"
    assert list(table.notes) == text[1:]
    # Rules only above and below the table and between its sections, never between columns.
    xml = grid._tbl.xml
    assert xml.count("<w:top ") == 3 * len(table.columns)
    assert xml.count("<w:bottom ") == len(table.columns)
    assert "<w:left " not in xml


def test_word_report_keeps_the_order_of_its_parts(table, models, tmp_path):
    docx = pytest.importorskip("docx")
    report = rp.Report("报告").heading("结果").text("说明").table(table)
    report.figure(viz.plot_coefficients(models["(2)"]), "图注")
    document = docx.Document(str(report.save(tmp_path / "report.docx")))
    text = [paragraph.text for paragraph in document.paragraphs]
    assert text[:4] == ["报告", "结果", "说明", "投资 50%"]
    assert text[-1] == "图注"
    assert len(document.inline_shapes) == 1
    # Wide tables stay inside the margins.
    wide = rp.ResearchTable(columns=tuple("abc"), sections=((("x" * 80, "y" * 80, "1"),),))
    document = docx.Document(str(wide.save(tmp_path / "wide.docx")))
    assert sum(column.width.cm for column in document.tables[0].columns) <= 16.01


def test_dependent_variables_can_be_relabelled(models):
    table = rp.regression_table(models, labels={"y": "Investment"})
    assert table.subheader[1:] == ("Investment", "Investment")
