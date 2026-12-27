"""示例 A：政策不确定性与企业投资（面板数据）。

研究问题：经济政策不确定性 (EPU) 上升时，暴露程度更高的企业是否减少投资？

识别思路：EPU 只随时间变化，会被年份固定效应完全吸收，因此只能识别它与
企业暴露程度的交互项。即使如此，系数也只有在"没有其他随时间变化的因素
与暴露程度交互"时才能解释为因果效应。

运行： uv run python examples/panel/corporate_investment.py
"""

from pathlib import Path

from fin_econometrics.data import panel_structure, synthetic, winsorize
from fin_econometrics.descriptive import (
    correlation_matrix,
    format_correlations,
    summary_statistics,
)
from fin_econometrics.panel import (
    first_difference,
    fixed_effects,
    hausman_test,
    mundlak_test,
    pooled_ols,
    random_effects,
    variation,
)
from fin_econometrics.reporting import Report, regression_table, table_from_frame
from fin_econometrics.utils import SpecificationError
from fin_econometrics.visualization import plot_coefficients, plot_time_series

OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "corporate_investment"
IDS = {"entity": "firm", "time": "year"}
VARIABLES = ["investment", "tobin_q", "cash_flow", "size", "epu_exposure"]
LABELS = {
    "tobin_q": "Tobin's Q",
    "cash_flow": "Cash flow",
    "size": "Size",
    "epu_exposure": "EPU x exposure",
}
FORMULA = "investment ~ tobin_q + cash_flow + size + epu_exposure"


def main(output: Path = OUTPUT) -> Path:
    simulated = synthetic.corporate_panel(400, 14, missing_share=0.04, seed=7)
    data = simulated.frame
    print("True coefficients:", dict(simulated.truth))
    print(panel_structure(data, "firm", "year").to_series().to_string(), "\n")

    # 1. Cleaning: winsorize ratios within years.
    ratios = ["investment", "tobin_q", "cash_flow"]
    data = data.assign(**{c: winsorize(data[c], 0.01, 0.99, by=data["year"]) for c in ratios})

    # 2. Description. The within share shows how much variation fixed effects can use.
    description = summary_statistics(data, VARIABLES)
    correlations, pvalues, _ = correlation_matrix(data, VARIABLES)
    components = variation(data, "firm", VARIABLES)

    # 3. The level of EPU is not identified with year effects, and the toolkit says so.
    try:
        fixed_effects(data, "investment ~ tobin_q + epu", time_effects=True, **IDS)
    except SpecificationError as error:
        print("As expected, EPU itself cannot be estimated:\n ", error, "\n")

    # 4. Main results.
    models = {
        "Pooled": pooled_ols(data, FORMULA, **IDS),
        "Random": random_effects(data, FORMULA, **IDS),
        "Firm FE": fixed_effects(data, FORMULA, **IDS),
        "Firm+Year FE": fixed_effects(data, FORMULA, time_effects=True, **IDS),
    }
    main_table = regression_table(
        models,
        labels=LABELS,
        drop=["Intercept"],
        extra_rows={
            "Firm effects": ["No", "Random", "Yes", "Yes"],
            "Year effects": ["No"] * 3 + ["Yes"],
        },
        title="Policy uncertainty and corporate investment",
        label="tab:investment",
    )
    print(main_table)
    # The classical Hausman statistic assumes independent, homoskedastic errors and can be
    # undefined in a finite sample. The Mundlak test is its cluster-robust counterpart.
    conventional = {"cov_type": "conventional", **IDS}
    fixed = fixed_effects(data, FORMULA, **conventional)
    random = random_effects(data, FORMULA, **conventional)
    try:
        print("\n", hausman_test(fixed, random), sep="")
    except SpecificationError as error:
        print("\nClassical Hausman test:", error)
    print("\n", mundlak_test(data, FORMULA, **IDS), sep="")

    # 5. Robustness: other standard errors, samples and estimators.
    balanced = data[data.groupby("firm")["year"].transform("size") == data["year"].nunique()]
    two_way = {"time_effects": True, **IDS}
    robustness = {
        "Baseline": models["Firm+Year FE"],
        "Industry cl.": fixed_effects(data, FORMULA, cluster="industry", **two_way),
        "Balanced": fixed_effects(balanced, FORMULA, **two_way),
        # Year effects are needed here too: common shocks would otherwise load on EPU.
        "First diff.": first_difference(data, FORMULA + " + C(year)", **IDS),
    }
    robustness_table = regression_table(
        robustness,
        labels=LABELS,
        keep=list(LABELS),
        extra_rows={"Year effects": ["Yes"] * len(robustness)},
        title="Robustness",
    )
    print("\n", robustness_table, sep="")

    # 6. Report.
    report = Report("政策不确定性与企业投资")
    report.heading("数据")
    report.text("数据为模拟数据，真实系数已知，因此可以检查每个估计量是否找回真值。")
    report.table(table_from_frame(description, title="Summary statistics"))
    report.table(table_from_frame(format_correlations(correlations, pvalues), title="Correlations"))
    report.table(table_from_frame(components, title="Between and within variation"))
    epu = data.groupby("year")["epu"].first()
    report.figure(plot_time_series(epu, title="Policy uncertainty", ylabel="Index"), "EPU 指数")
    report.heading("主要结果")
    pooled, two_way_fe = models["Pooled"].params, models["Firm+Year FE"].params
    report.text(
        f"混合 OLS 中 Q 的系数为 {pooled['tobin_q']:.3f}，"
        f"双向固定效应为 {two_way_fe['tobin_q']:.3f}，"
        f"真值为 {simulated.truth['tobin_q']}。差异来自同时影响 Q 和投资的企业固定特征。"
        f"交互项的估计值为 {two_way_fe['epu_exposure']:.3f}"
        f"（真值 {simulated.truth['epu_exposure']}），"
        "它衡量暴露程度更高的企业相对于其他企业的反应，不能说明 EPU 对总投资的影响。"
    )
    report.table(main_table)
    report.figure(
        plot_coefficients(models["Firm+Year FE"], labels=LABELS, title="Two-way fixed effects"),
        "双向固定效应估计与 95% 置信区间",
    )
    report.heading("稳健性")
    report.text(
        "行业只有 8 个，按行业聚类的标准误不可靠，工具包会给出警告；此列仅用于对照。"
        "如果一阶差分与固定效应的估计相差很大，说明严格外生性可能不成立；"
        "二者接近也不能证明它成立。"
    )
    report.table(robustness_table)
    for suffix in ("tex", "xlsx", "csv"):
        main_table.save(output / f"main_results.{suffix}")
    path = report.save(output / "report.html")
    print("\nReport:", path)
    return path


if __name__ == "__main__":
    main()
