"""Descriptive statistics and figures."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fin_econometrics import descriptive as ds
from fin_econometrics import visualization as viz
from fin_econometrics.data.synthetic import corporate_panel, garch_data, linear_data
from fin_econometrics.regression import ols
from fin_econometrics.utils import DataError


@pytest.fixture(scope="module")
def panel():
    return corporate_panel(60, 6, seed=3).frame


@pytest.fixture(scope="module")
def returns():
    return garch_data(1500, degrees_of_freedom=5, seed=3).frame["ret"]


def test_summary_statistics_against_numpy(panel):
    frame = panel[["tobin_q", "size"]].copy()
    frame.loc[0, "size"] = np.nan
    table = ds.summary_statistics(frame)
    q = frame["tobin_q"].to_numpy()
    assert table.loc["tobin_q", "Mean"] == pytest.approx(q.mean())
    assert table.loc["tobin_q", "SD"] == pytest.approx(np.std(q, ddof=1))
    assert table.loc["tobin_q", "Kurtosis"] == pytest.approx(frame["tobin_q"].kurt())
    assert table.loc["tobin_q", "Skewness"] == pytest.approx(frame["tobin_q"].skew())
    assert table.loc["size", ["N", "Missing"]].tolist() == [359, 1]


def test_correlations_use_pairwise_samples_and_report_counts(panel):
    frame = panel[["tobin_q", "investment", "size"]].copy()
    frame.loc[:9, "size"] = np.nan
    correlation, pvalue, count = ds.correlation_matrix(frame)
    pd.testing.assert_frame_equal(correlation, frame.corr(), check_exact=False)
    assert count.loc["size", "tobin_q"] == 350
    assert count.loc["investment", "tobin_q"] == 360
    expected = stats.pearsonr(frame["tobin_q"], frame["investment"]).pvalue
    assert pvalue.loc["investment", "tobin_q"] == pytest.approx(expected)
    _, _, listwise = ds.correlation_matrix(frame, listwise=True)
    assert (listwise == 350).all(axis=None)
    text = ds.format_correlations(correlation, pvalue)
    assert text.iloc[0, 1] == ""
    assert text.iloc[1, 0].endswith("***")


def test_covariance_is_positive_semidefinite_with_missing_values(panel):
    frame = panel[["tobin_q", "investment", "size"]].mask(
        np.random.default_rng(0).uniform(size=(360, 3)) < 0.3
    )
    assert np.linalg.eigvalsh(ds.covariance_matrix(frame)).min() > 0


def test_grouped_and_two_group_comparison(panel):
    frame = panel.assign(high=(panel["exposure"] > 0.5).astype(int))
    grouped = ds.grouped_statistics(frame, "high", ["tobin_q"])
    assert grouped.loc[1, ("tobin_q", "mean")] == pytest.approx(
        frame.loc[frame["high"] == 1, "tobin_q"].mean()
    )
    comparison = ds.compare_groups(frame, "high", ["tobin_q"])
    welch = ols(frame, "tobin_q ~ high", cov_type="HC2")
    assert comparison.loc["tobin_q", "t"] == pytest.approx(welch.statistics["high"])
    with pytest.raises(DataError, match="exactly two values"):
        ds.compare_groups(frame, "industry", ["tobin_q"])


def test_distribution_and_return_analysis(returns):
    draws = pd.Series(np.random.default_rng(0).standard_t(5, 4000))
    result = ds.distribution_analysis(draws)
    assert 4 < result["t_df"] < 6.5
    assert result["jarque_bera_p"] < 0.01
    table = ds.return_analysis(returns, 252)["ret"]
    wealth = np.concatenate([[1], np.cumprod(1 + returns)])
    drawdown = min(wealth[t] / wealth[: t + 1].max() - 1 for t in range(len(wealth)))
    assert table["max_drawdown"] == pytest.approx(drawdown)
    assert table["es_0.05"] > table["var_0.05"] > 0
    assert table["annual_mean"] == pytest.approx(returns.mean() * 252)
    with pytest.raises(DataError, match="constant"):
        ds.distribution_analysis(pd.Series(np.ones(20)))


def test_drawdown_counts_a_loss_in_the_first_period():
    table = ds.return_analysis(pd.Series([-0.5] + [0.0] * 9, name="a"), 12)
    assert table.loc["max_drawdown", "a"] == pytest.approx(-0.5)


def test_rolling_cross_section_and_outliers(panel, returns):
    rolling = ds.rolling_statistics(returns, 60)
    assert rolling["sd"].iloc[-1] == pytest.approx(returns.iloc[-60:].std())
    assert rolling["sd"].iloc[:59].isna().all()
    cross = ds.cross_sectional_summary(panel, "year", ["tobin_q"])
    assert cross.loc["tobin_q", "Mean"] == pytest.approx(
        panel.groupby("year")["tobin_q"].mean().mean()
    )
    assert cross.loc["tobin_q", "Average N"] == 60
    outliers = ds.outlier_analysis(pd.DataFrame({"x": [*np.linspace(0, 1, 50), 99.0]}))
    assert outliers.loc["x", "n_outliers"] == 1
    assert outliers.loc["x", "mean_without"] == pytest.approx(0.5)


# --- figures ----------------------------------------------------------------------------


def figures(panel, returns):
    result = ols(linear_data(100).frame, "y ~ x1 + x2")
    event = pd.DataFrame(
        {"coef": [0.0, 0.1, 1.0], "lower": [-1.0, -1, 0], "upper": [1.0, 1, 2]}, index=[-3, -2, 0]
    )
    forecast = pd.DataFrame(
        {"mean": [0.0, 0.0], "lower": [-0.1, -0.1], "upper": [0.1, 0.1]},
        index=pd.bdate_range(returns.index[-1], periods=3)[1:],
    )
    wide = pd.DataFrame({"a": returns, "b": -returns})
    corr = panel[["tobin_q", "size", "cash_flow"]].corr()
    return {
        "time_series": lambda **k: viz.plot_time_series(
            wide, shade={"crisis": ("2011-01-03", "2011-06-01")}, **k
        ),
        "histogram": lambda **k: viz.plot_histogram(returns, **k),
        "distribution": lambda **k: viz.plot_return_distribution(returns, **k),
        "qq": lambda **k: viz.plot_qq(returns, distribution="t", shape=(5,), **k),
        "heatmap": lambda **k: viz.plot_correlation_heatmap(corr, **k),
        "volatility": lambda **k: viz.plot_rolling_volatility(returns, 60, **k),
        "scatter": lambda **k: viz.plot_scatter(panel, "tobin_q", "investment", **k),
        "box": lambda **k: viz.plot_box(panel, ["investment"], by="year", **k),
        "ecdf": lambda **k: viz.plot_ecdf(wide, **k),
        "coefficients": lambda **k: viz.plot_coefficients(result, **k),
        "event": lambda **k: viz.plot_event_time(event, **k),
        "forecast": lambda **k: viz.plot_forecast(returns.tail(50), forecast, **k),
    }


NAMES = ["time_series", "histogram", "distribution", "qq", "heatmap", "volatility", "scatter"]
NAMES += ["box", "ecdf", "coefficients", "event", "forecast"]


@pytest.mark.parametrize("name", NAMES)
def test_every_figure_draws_and_honours_labels(panel, returns, name):
    figure = figures(panel, returns)[name](title="标题 title")
    figure.canvas.draw()
    assert figure.axes[0].get_title(loc="left") == "标题 title"
    assert figure.axes[0].has_data()


def test_save_figure_in_all_formats(tmp_path, returns):
    style = viz.PlotStyle(width=5, height=3, font_size=9)
    figure = viz.plot_histogram(returns, style=style, xlabel="Return")
    np.testing.assert_allclose(figure.get_size_inches(), [5, 3])
    paths = viz.save_figure(figure, tmp_path / "plots" / "h", formats=("png", "pdf", "svg"))
    signatures = [path.read_bytes()[:5] for path in paths]
    assert signatures[0].startswith(b"\x89PNG")
    assert signatures[1] == b"%PDF-"
    assert signatures[2] == b"<?xml"
    with pytest.raises(DataError, match="unsupported"):
        viz.save_figure(figure, tmp_path / "h.bmp")


def test_too_many_series_are_refused():
    with pytest.raises(DataError, match="cannot be told apart"):
        viz.plot_time_series(pd.DataFrame(np.zeros((5, 9))))


def test_plotting_into_an_existing_axis(returns):
    figure = viz.plot_histogram(returns)
    again = viz.plot_histogram(returns, ax=figure.axes[0])
    assert again is figure


def test_plots_accept_periods_and_refuse_to_draw_nothing():
    quarters = pd.period_range("2015Q1", periods=12, freq="Q")
    figure = viz.plot_time_series(pd.Series(np.arange(12.0), quarters))
    assert len(figure.axes[0].lines[0].get_xdata()) == 12
    with pytest.raises(DataError, match="nothing to plot"):
        viz.plot_rolling_volatility(pd.Series(np.arange(5.0)), 20)
    with pytest.raises(DataError, match="constant"):
        viz.plot_return_distribution(pd.Series([0.01] * 50, name="ret"))
    with pytest.raises(DataError, match="finite variance"):
        viz.plot_qq(pd.Series(np.arange(9.0)), distribution="t", shape=(2,))
