"""金融事件研究：公告日附近的异常收益。

运行： uv run python examples/causal/earnings_event_study.py
"""

from pathlib import Path

from fin_econometrics.causal import abnormal_returns
from fin_econometrics.data.synthetic import event_study_returns
from fin_econometrics.reporting import Report, table_from_frame
from fin_econometrics.visualization import plot_event_time

OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "event_study"
WINDOWS = [(-10, -2), (-1, 1), (0, 0), (2, 10)]


def main(output: Path = OUTPUT) -> Path:
    # The event raises returns by 1.5% and also makes them more volatile on that day.
    returns, market, events, truth = event_study_returns(
        80, 500, abnormal_return=0.015, event_volatility=2.0, seed=6
    )
    print("True effect:", truth)
    result = abnormal_returns(returns, events, market=market)
    tests = result.test_table(WINDOWS)
    print(tests.round(4).to_string())
    print("\n", result.test((-1, 1), "bmp"))

    # The conclusion should not depend on the model of normal returns.
    rows = {
        "Market model": result,
        "Market adjusted": abnormal_returns(
            returns, events, model="market_adjusted", market=market
        ),
        "Constant mean": abnormal_returns(returns, events, model="mean"),
        "Short estimation": abnormal_returns(
            returns, events, market=market, estimation_window=(-140, -21)
        ),
    }
    robustness = tests.iloc[:0].copy()
    for name, alternative in rows.items():
        robustness.loc[name] = alternative.test_table([(-1, 1)]).iloc[0]
    print("\nCAR[-1,1] under different models:\n", robustness.round(4).to_string())

    report = Report("事件研究：公告日的异常收益")
    report.text(
        "模拟的事件同时提高了收益的方差。Patell 检验假设方差不变，在这种情况下会过度拒绝；"
        "BMP 检验允许事件引起的方差变化，应以它为准。"
    )
    report.table(table_from_frame(tests, title="Cumulative abnormal returns", decimals=4))
    average = {"xlabel": "Trading days relative to the event", "ylabel": "Return"}
    report.figure(
        plot_event_time(
            result.average(), reference_period=None, title="Average abnormal return", **average
        ),
        "平均异常收益 (AAR)",
    )
    report.figure(
        plot_event_time(
            result.average(cumulative=True),
            reference_period=None,
            title="Cumulative average abnormal return",
            **average,
        ),
        "累计平均异常收益 (CAAR)",
    )
    report.table(table_from_frame(robustness, title="CAR[-1,1] by model", decimals=4))
    path = report.save(output / "report.html")
    print("\nReport:", path)
    return path


if __name__ == "__main__":
    main()
