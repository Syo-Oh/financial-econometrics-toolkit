"""回归工作流：同一组系数，不同的标准误；以及诊断检验如何影响结论。

数据含有异方差和组内相关。点估计不受影响，但传统标准误会严重低估不确定性。

运行： uv run python examples/regression/ols_inference.py
"""

from pathlib import Path

from fin_econometrics.data.synthetic import linear_data
from fin_econometrics.diagnostics import regression_diagnostics, variance_inflation
from fin_econometrics.regression import f_test_nested, ols, wald_test
from fin_econometrics.reporting import Report, regression_table, table_from_frame
from fin_econometrics.visualization import plot_coefficients, plot_qq, plot_scatter

OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "regression"


def main(output: Path = OUTPUT) -> Path:
    simulated = linear_data(1200, (1.0, 0.5, -0.8), n_clusters=60, heteroskedastic=True, seed=2)
    data = simulated.frame
    print("True coefficients:", dict(simulated.truth))

    formula = "y ~ x1 + x2"
    models = {
        "Conventional": ols(data, formula, cov_type="conventional"),
        "HC1": ols(data, formula),
        "HC3": ols(data, formula, cov_type="HC3"),
        "Clustered": ols(data, formula, cluster="cluster"),
    }
    table = regression_table(models, title="Same coefficients, different standard errors")
    print(table)

    diagnostics = regression_diagnostics(models["Conventional"])
    print("\nDiagnostics:\n", diagnostics[["statistic", "pvalue"]].round(4).to_string())

    # Joint hypotheses use the covariance matrix of the chosen model.
    print("\n", wald_test(models["Clustered"], "x1 = 0.5, x2 = -0.8"))

    # The extra terms are irrelevant by construction. The classical F test assumes
    # uncorrelated errors, so with clustered data only the robust version is reliable.
    larger = "y ~ x1 + x2 + I(x1**2) + x1:x2"
    classical = f_test_nested(models["Conventional"], ols(data, larger, cov_type="conventional"))
    robust = wald_test(ols(data, larger, cluster="cluster"), ["I(x1 ** 2)", "x1:x2"])
    print(
        f"\nIrrelevant terms: classical F p = {classical.pvalue:.3f}, "
        f"clustered p = {robust.pvalue:.3f}"
    )

    report = Report("OLS 推断与诊断")
    report.heading("系数与标准误")
    report.text(
        "四列的点估计完全相同，差别只在标准误。误差在组内相关，因此只有按组聚类的标准误"
        "可信。选择标准误的依据应当是抽样与处理分配的层级，而不是哪一个更显著。"
    )
    report.table(table)
    report.figure(plot_scatter(data, "x1", "y", title="y against x1"), "散点图与拟合线")
    report.figure(
        plot_coefficients(models["Clustered"], ["x1", "x2"], title="Clustered 95% intervals"),
        "聚类稳健置信区间",
    )
    report.heading("诊断")
    report.text("检验拒绝同方差并不意味着 OLS 有偏，它意味着传统标准误不能使用。")
    report.table(table_from_frame(diagnostics, title="Specification tests"))
    report.table(table_from_frame(variance_inflation(models["HC1"]), title="Variance inflation"))
    report.figure(plot_qq(models["HC1"].residuals, title="Residuals"), "残差 Q-Q 图")
    path = report.save(output / "report.html")
    print("\nReport:", path)
    return path


if __name__ == "__main__":
    main()
