"""断点回归：清晰断点、模糊断点与有效性检验。

需要可选依赖（GPL-3 许可）： uv sync --extra rdd
运行： uv run python examples/causal/regression_discontinuity.py
"""

from pathlib import Path

import pandas as pd

from fin_econometrics.causal import (
    rdd,
    rdd_bandwidth_sensitivity,
    rdd_covariate_balance,
    rdd_density_test,
    rdd_donut,
    rdd_placebo_cutoffs,
)
from fin_econometrics.data.synthetic import rdd_data
from fin_econometrics.reporting import Report, table_from_frame
from fin_econometrics.visualization import plot_discontinuity

OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "regression_discontinuity"


def main(output: Path = OUTPUT) -> Path:
    data = rdd_data(4000, effect=0.4, seed=2).frame
    sharp = rdd(data, "y", "score")
    print("True effect 0.4. Sharp design:\n", sharp.to_series().round(3).to_string(), sep="")

    imperfect = rdd_data(6000, effect=0.4, compliance=0.7, seed=3).frame
    fuzzy = rdd(imperfect, "y", "score", treatment="treated")
    estimates = pd.DataFrame({"Sharp": sharp.to_series(), "Fuzzy": fuzzy.to_series()}).T
    print("\n", rdd_density_test(data, "score"))

    checks = {
        "Bandwidth, multiples of the optimum": rdd_bandwidth_sensitivity(data, "y", "score"),
        "Placebo cutoffs": rdd_placebo_cutoffs(
            data, "y", "score", cutoffs=[-0.5, -0.25, 0.25, 0.5]
        ),
        "Donut": rdd_donut(data, "y", "score", radii=[0.0, 0.01, 0.03]),
        "Covariate balance": rdd_covariate_balance(data, ["covariate"], "score"),
    }
    report = Report("断点回归")
    report.text("估计的是断点处个体的局部效应；远离断点的个体不在结论范围内。")
    report.figure(
        plot_discontinuity(
            data, "y", "score", 0.0, bandwidth=sharp.bandwidth[0], title="Outcome by score"
        ),
        "分箱均值与最优带宽内的局部线性拟合",
    )
    report.table(table_from_frame(estimates, title="Estimates with robust intervals"))
    report.heading("有效性检验")
    for title, table in checks.items():
        print(f"\n{title}:\n{table.round(3).to_string()}")
        report.table(table_from_frame(table, title=title))
    path = report.save(output / "report.html")
    print("\nReport:", path)
    return path


if __name__ == "__main__":
    main()
