"""示例 B：收益率波动率建模与预测。

流程：收益率描述 → ARCH 效应检验 → 模型比较 → 诊断 → 样本外预测评价。

运行： uv run python examples/volatility/garch_workflow.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from fin_econometrics.data import log_returns
from fin_econometrics.data.synthetic import garch_data
from fin_econometrics.descriptive import return_analysis
from fin_econometrics.diagnostics import arch_lm, ljung_box
from fin_econometrics.reporting import Report, table_from_frame
from fin_econometrics.utils import stack_tests
from fin_econometrics.visualization import (
    plot_return_distribution,
    plot_rolling_volatility,
    plot_time_series,
)
from fin_econometrics.volatility import (
    VolatilitySpec,
    compare_volatility_models,
    evaluate_volatility_forecasts,
    news_impact_curve,
    rolling_volatility_forecast,
    volatility_diagnostics,
)

OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "volatility"


def main(output: Path = OUTPUT) -> Path:
    # Bad news raises volatility more than good news (gamma > 0) and shocks have fat tails.
    simulated = garch_data(2500, alpha=0.02, gamma=0.13, beta=0.90, degrees_of_freedom=6, seed=11)
    prices = 100 * np.exp(simulated.frame["ret"].cumsum())
    returns = log_returns(prices).dropna().rename("ret")

    # 1. Volatility clusters although returns are nearly unpredictable.
    demeaned = returns - returns.mean()
    tests = stack_tests([ljung_box(returns, 10), ljung_box(demeaned**2, 10), arch_lm(demeaned, 10)])
    tests.index = ["Ljung-Box, returns", "Ljung-Box, squared returns", "ARCH-LM"]
    print(tests[["statistic", "pvalue"]].round(4).to_string())

    # 2. Compare specifications.
    specs = [
        VolatilitySpec("ARCH", p=5),
        VolatilitySpec("GARCH"),
        VolatilitySpec("GARCH", distribution="t"),
        VolatilitySpec("GJR", distribution="t"),
        VolatilitySpec("EGARCH", distribution="t"),
    ]
    comparison, results = compare_volatility_models(returns, specs)
    print("\n", comparison.round(3).to_string())
    best = results[str(comparison["bic"].astype(float).idxmin())]
    print("\n", best.summary())
    print(f"Persistence {best.persistence:.3f}, half-life {best.half_life:.0f} days")
    diagnostics = volatility_diagnostics(best)

    # 3. Out-of-sample forecasts use only past data.
    candidates = [specs[1], specs[2], specs[3]]
    forecasts = rolling_volatility_forecast(returns, candidates, initial=1750, refit_every=125)
    evaluation = evaluate_volatility_forecasts(forecasts, benchmark=candidates[0].name)
    evaluation = evaluation.drop(columns=["mse", "mae"])  # too small to read in decimals
    print("\nOut-of-sample evaluation:\n", evaluation.round(4).to_string())
    future = best.forecast(20)

    report = Report("波动率建模与预测")
    report.heading("收益率的性质")
    report.table(table_from_frame(return_analysis(returns, 252), title="Return statistics"))
    report.table(table_from_frame(tests, title="Serial dependence"))
    report.figure(plot_return_distribution(returns, title="Daily returns"), "收益率分布与正态分布")
    report.figure(
        plot_rolling_volatility(returns, 60, periods_per_year=252, title="60-day volatility"),
        "滚动波动率",
    )
    report.heading("模型")
    report.text(
        "数据由带杠杆效应和厚尾新息的 GJR-GARCH 过程生成。"
        f"BIC 选择的模型是 {best.model_spec.name}。"
        "标准化残差应当没有剩余的 ARCH 效应；这是模型充分性的最低要求，"
        "并不说明模型在样本外预测得更好。"
    )
    report.table(table_from_frame(comparison, title="Model comparison"))
    report.table(table_from_frame(diagnostics, title=f"Diagnostics of {best.model_spec.name}"))
    annual = (best.conditional_volatility * np.sqrt(252)).rename("Conditional volatility")
    report.figure(plot_time_series(annual, title="Annualised volatility"), "条件波动率")
    shocks = np.linspace(-0.04, 0.04, 81)  # a common grid makes the curves comparable
    impact = pd.DataFrame(
        {
            spec.name: news_impact_curve(results[spec.name], shocks).iloc[:, -1]
            for spec in (specs[2], specs[3])
        }
    )
    report.figure(
        plot_time_series(
            impact,
            title="News impact curve",
            xlabel="Yesterday's shock",
            ylabel="Next-day volatility",
        ),
        "新息冲击曲线：GARCH 对称，GJR 允许正负冲击的影响不同",
    )
    report.heading("预测")
    significant = evaluation.index[evaluation["dm_pvalue"] < 0.05].tolist()
    verdict = (
        f"在 5% 水平上与基准模型 {candidates[0].name} 有显著差异的模型：{'、'.join(significant)}。"
        if significant
        else f"没有模型与基准模型 {candidates[0].name} 有显著差异，因此不能声称某个模型预测更好。"
    )
    report.text(
        "平方残差是真实方差的无偏但噪声很大的代理变量，因此使用对代理噪声稳健的 QLIKE 损失。"
        + verdict
    )
    report.table(table_from_frame(evaluation, title="Out-of-sample forecasts", decimals=4))
    report.table(table_from_frame(pd.DataFrame(future), title="Next 20 days", decimals=5))
    path = report.save(output / "report.html")
    print("\nReport:", path)
    return path


if __name__ == "__main__":
    main()
