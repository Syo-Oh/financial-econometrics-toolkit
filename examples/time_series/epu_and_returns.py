"""示例 C：经济政策不确定性与股票收益（VAR）。

流程：水平值与变化率 → 平稳性检验 → 滞后阶数 → VAR → 格兰杰因果 → 脉冲响应。

注意：格兰杰因果是预测意义上的领先关系，不是因果效应。脉冲响应的识别来自
Cholesky 排序这一经济假设，数据无法检验它，因此报告两种排序。

运行： uv run python examples/time_series/epu_and_returns.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from fin_econometrics.data import log_returns
from fin_econometrics.data.synthetic import var_data
from fin_econometrics.reporting import Report, table_from_frame
from fin_econometrics.time_series import (
    fit_var,
    granger_causality,
    impulse_responses,
    stationarity_summary,
    var_diagnostics,
    variance_decomposition,
)
from fin_econometrics.utils import stack_tests
from fin_econometrics.visualization import plot_impulse_responses, plot_time_series

OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "epu_returns"


def simulate_levels(seed: int = 5) -> pd.DataFrame:
    """Monthly EPU index and stock price whose log changes follow a known VAR(1).

    An increase in uncertainty lowers returns in the same and in the next month.
    """
    changes = var_data(
        480, ((0.4, 0.0), (-0.25, 0.1)), ((1.0, -0.3), (-0.3, 1.0)), names=("epu", "ret"), seed=seed
    ).frame
    return pd.DataFrame(
        {
            "epu_index": 100 * np.exp((0.10 * changes["epu"]).cumsum()),
            "price": 1000 * np.exp((0.005 + 0.045 * changes["ret"]).cumsum()),
        }
    )


def main(output: Path = OUTPUT) -> Path:
    levels = simulate_levels()

    # 1. Levels behave like unit-root processes, log changes are stationary.
    logs = np.log(levels).add_prefix("log_")
    changes = 100 * log_returns(levels).dropna()
    changes.columns = ["d_epu", "return"]
    stationarity = pd.concat([stationarity_summary(logs), stationarity_summary(changes)])
    print(stationarity.round(3).to_string())

    # 2. VAR with the lag length chosen by BIC, then checked for remaining correlation.
    model = fit_var(changes, max_lags=8, criterion="bic")
    print(f"\nLags: {model.lags}, stable: {model.stable}, largest root {model.max_root:.2f}")
    diagnostics = var_diagnostics(model)
    print(diagnostics[["statistic", "pvalue"]].round(3).to_string())

    granger = stack_tests(
        [granger_causality(model, "return", "d_epu"), granger_causality(model, "d_epu", "return")]
    )
    print("\n", granger[["statistic", "pvalue"]].round(4).to_string())

    # 3. Impulse responses under both orderings.
    responses = impulse_responses(model, 12)
    swapped = fit_var(changes[["return", "d_epu"]], lags=model.lags)
    alternative = impulse_responses(swapped, 12)
    decomposition = variance_decomposition(model, 12)

    report = Report("经济政策不确定性与股票收益")
    report.heading("平稳性")
    report.text(
        "ADF 的原假设是单位根，KPSS 的原假设是平稳，两者结合使用。对非平稳的水平值直接回归"
        "可能得到虚假关系，因此 VAR 使用对数变化率。"
    )
    report.figure(plot_time_series(logs["log_epu_index"], title="Log EPU index"), "对数 EPU 指数")
    report.table(table_from_frame(stationarity, title="Unit-root and stationarity tests"))
    report.heading("VAR 与格兰杰因果")
    outcome = "有助于" if granger["pvalue"].iloc[0] < 0.05 else "没有显著地帮助"
    report.text(
        f"在 5% 水平上，EPU 的过去变化{outcome}预测收益 (p = {granger['pvalue'].iloc[0]:.3f})。"
        "即使拒绝原假设，原因也可能是二者都受第三个变量（例如经济前景）驱动。"
    )
    if granger["pvalue"].iloc[1] < 0.05:
        report.text(
            "反方向的检验也拒绝了原假设，但模拟数据中收益并不影响 EPU：这是第一类错误。"
            "5% 水平的检验平均每二十次就会错一次，因此不能只凭一个 p 值下结论。"
        )
    report.table(table_from_frame(diagnostics, title="VAR diagnostics"))
    report.table(table_from_frame(granger, title="Granger causality"))
    report.heading("脉冲响应")
    report.text("基准排序假设 EPU 在当月不受收益影响。第二张图采用相反的排序作为稳健性检验。")
    report.figure(plot_impulse_responses(responses, title="EPU ordered first"), "EPU 在前")
    report.figure(plot_impulse_responses(alternative, title="Returns ordered first"), "收益在前")
    report.table(table_from_frame(decomposition, title="Forecast error variance decomposition"))
    path = report.save(output / "report.html")
    print("\nReport:", path)
    return path


if __name__ == "__main__":
    main()
