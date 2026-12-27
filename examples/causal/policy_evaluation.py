"""示例 D：分批实施政策的效果评估（双重差分）。

模拟的政策分两批实施，效应随时间增强。这正是传统双向固定效应 (TWFE) 会出错的
情形。流程：处理时点 → TWFE 与 Bacon 分解 → 稳健估计 → 事件研究与平行趋势 → 安慰剂检验。

需要可选依赖： uv sync --extra did
运行： uv run python examples/causal/policy_evaluation.py
"""

import warnings
from pathlib import Path

import pandas as pd

from fin_econometrics.causal import (
    bacon_decomposition,
    callaway_santanna,
    describe_treatment,
    did_two_by_two,
    event_study,
    permutation_test,
    placebo_timing_test,
    twfe_did,
)
from fin_econometrics.data.synthetic import did_data
from fin_econometrics.reporting import Report, regression_table, table_from_frame
from fin_econometrics.utils import IdentificationWarning
from fin_econometrics.visualization import plot_event_time, plot_time_series

OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "policy_evaluation"
IDS = {"entity": "unit", "time": "period"}


def main(output: Path = OUTPUT) -> Path:
    simulated = did_data(
        300, 12, cohorts={5: 0.35, 9: 0.35}, effect=0.5, effect_growth=0.25, seed=5
    )
    data, truth = simulated.frame, simulated.truth["att"]
    design = describe_treatment(data, "first_treated", **IDS)
    print("Units per cohort:", design.cohorts.to_dict(), "never treated:", design.n_never_treated)
    print(f"True average effect on treated observations: {truth:.3f}\n")

    # 1. Two-way fixed effects. The toolkit warns because treatment is staggered.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IdentificationWarning)
        twfe = twfe_did(data, "y", "treated", **IDS)
    print("Warning:", caught[0].message)
    bacon = bacon_decomposition(data, "y", "first_treated", **IDS)
    print("\n", bacon.by_type.round(3).to_string())

    # 2. An estimator that never uses already treated units as controls.
    robust = callaway_santanna(data, "y", "first_treated", bootstrap=999, seed=1, **IDS)
    comparison = pd.DataFrame(
        {
            "TWFE": [twfe.params["treated"], twfe.std_errors["treated"]],
            "Callaway-Sant'Anna": robust.overall[["coef", "std_error"]].tolist(),
            "Truth": [truth, None],
        },
        index=["estimate", "std_error"],
    ).T
    print("\n", comparison.round(3).to_string())

    # 3. With a single cohort the classical design is fine.
    one = data[data["first_treated"].isin([0, 5])]
    one = one.assign(post=(one["period"] >= 5).astype(int))
    classical = did_two_by_two(one, "y", group="ever_treated", post="post", cluster="unit")
    dynamic = event_study(one, "y", "first_treated", window=(-4, 7), **IDS)
    pretrend = dynamic.pretrend_test()
    print("\n", pretrend)
    placebo = placebo_timing_test(one, "y", "first_treated", shift=2, **IDS)
    permutation = permutation_test(one, "y", "treated", repetitions=499, seed=1, **IDS)
    print(f"\nPlacebo effect two periods early: p = {placebo.pvalues['placebo']:.3f}")
    print(f"Randomisation inference: p = {permutation.pvalue:.3f}")

    report = Report("政策效果评估：双重差分")
    report.heading("处理组与对照组")
    groups = data.assign(
        group=data["first_treated"].map({0: "Never", 5: "Treated in 5", 9: "Treated in 9"})
    )
    means = groups.pivot_table(index="period", columns="group", values="y")
    report.figure(plot_time_series(means, title="Average outcome", xlabel="Period"), "各组平均结果")
    report.text("政策实施前各组走势平行是平行趋势假设的佐证，但不是证明。")
    report.heading("TWFE 的问题")
    report.text(
        f"真实平均效应为 {truth:.2f}，TWFE 估计为 {twfe.params['treated']:.2f}。Bacon 分解显示，"
        f"{bacon.forbidden_weight:.0%} 的权重来自以已处理单位作对照的比较；"
        "这些单位的效应仍在增长，增长部分被错误地扣除。"
    )
    report.table(table_from_frame(comparison, title="Estimates and truth"))
    report.table(table_from_frame(bacon.by_type, title="Goodman-Bacon decomposition"))
    report.heading("稳健估计")
    report.figure(
        plot_event_time(robust.by_event_time, reference_period=None, title="Callaway-Sant'Anna"),
        "各期效应、逐点置信区间与同时置信带",
    )
    report.table(table_from_frame(robust.by_event_time, title="Effects by event time"))
    report.heading("单一处理时点的事件研究")
    report.table(regression_table({"DID": classical, "Placebo": placebo}, title="DID and placebo"))
    report.figure(plot_event_time(dynamic.estimates, title="Event study"), "相对于处理前一期的效应")
    report.text(
        f"处理前系数的联合检验 p = {pretrend.pvalue:.2f}。即使未拒绝，也不等于平行趋势成立，"
        "因为该检验的功效往往不足 (Roth, 2022)。"
    )
    path = report.save(output / "report.html")
    print("\nReport:", path)
    return path


if __name__ == "__main__":
    main()
