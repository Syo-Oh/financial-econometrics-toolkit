r"""Financial event studies: abnormal returns around firm-specific events.

The abnormal return is the realised return minus the return expected without the event,

.. math:: AR_{i\tau} = R_{i\tau} - E[R_{i\tau}|X_\tau],

where the expectation comes from a model estimated before the event. Reading it as the
effect of the event requires that the event was not anticipated, that nothing else
happened to the firm in the window, and that the model describes normal returns.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from fin_econometrics.utils.design import require_columns
from fin_econometrics.utils.exceptions import (
    DataError,
    DataHandlingWarning,
    SpecificationError,
)
from fin_econometrics.utils.results import HypothesisTest

NormalReturnModel = Literal["market", "market_adjusted", "mean", "factor"]
EventTest = Literal["cross_section", "patell", "bmp", "kolari_pynnonen", "rank"]
Window = tuple[int, int]


@dataclass(frozen=True)
class AbnormalReturns:
    """Abnormal returns of all usable events.

    Attributes
    ----------
    abnormal
        Events x relative trading days.
    events
        The events used, with the trading day taken as day 0.
    parameters
        Estimated normal-return model, residual standard deviation and number of
        estimation observations for each event.
    excluded
        Events that could not be used and why.
    """

    abnormal: pd.DataFrame
    events: pd.DataFrame
    parameters: pd.DataFrame
    excluded: pd.DataFrame
    model: str
    event_window: Window
    estimation_window: Window
    notes: tuple[str, ...]
    _forecast_cov: np.ndarray = field(repr=False)
    _estimation_residuals: np.ndarray = field(repr=False)
    _event_rows: np.ndarray = field(repr=False)

    @property
    def n_events(self) -> int:
        """Number of events used."""
        return len(self.abnormal)

    def _columns(self, window: Window) -> np.ndarray:
        first, last = window
        if first > last or first < self.event_window[0] or last > self.event_window[1]:
            raise SpecificationError(f"{window} is not inside the event window {self.event_window}")
        return np.arange(first, last + 1) - self.event_window[0]

    def car(self, window: Window) -> pd.Series:
        """Cumulative abnormal return of each event over ``window``."""
        values = self.abnormal.iloc[:, self._columns(window)].sum(axis=1)
        return values.rename(f"CAR[{window[0]},{window[1]}]")

    def standardized_car(self, window: Window) -> pd.Series:
        """CAR divided by its standard error, including the error in the estimated model."""
        columns = self._columns(window)
        variance = self._forecast_cov[:, columns[:, None], columns].sum(axis=(1, 2))
        return (self.car(window) / np.sqrt(variance)).rename("SCAR")

    def average(self, *, cumulative: bool = False, level: float = 0.95) -> pd.DataFrame:
        """Average (cumulative) abnormal return by relative day.

        Standard errors come from the cross-section of events, so they allow the event to
        change the variance but assume that events are independent of each other. The
        columns fit :func:`fin_econometrics.visualization.plot_event_time`.
        """
        values = self.abnormal.cumsum(axis=1) if cumulative else self.abnormal
        n = self.n_events
        mean, error = values.mean(), values.std(ddof=1) / np.sqrt(n)
        critical = float(stats.t.ppf(0.5 + level / 2, n - 1))
        table = pd.DataFrame(
            {
                "coef": mean,
                "std_error": error,
                "lower": mean - critical * error,
                "upper": mean + critical * error,
            }
        )
        return table.rename_axis("event_time")

    def test(self, window: Window, method: EventTest = "bmp") -> HypothesisTest:
        """Test that the average cumulative abnormal return is zero.

        Parameters
        ----------
        window
            First and last relative day.
        method
            ``"cross_section"``: t-test on the CARs. ``"patell"``: standardised CARs,
            assuming that the event does not raise the variance; it over-rejects if it
            does. ``"bmp"``: standardised cross-sectional test, robust to event-induced
            variance (Boehmer, Musumeci and Poulsen, 1991). ``"kolari_pynnonen"``: BMP
            corrected for correlation between events that overlap in calendar time
            (Kolari and Pynnonen, 2010). ``"rank"``: Corrado's (1989) rank test in the
            multi-day form of Cowan (1992), robust to outliers and non-normality; it tests
            a location shift rather than a mean.
        """
        n = self.n_events
        if n < 2:
            raise SpecificationError("tests need at least two events")
        details: dict[str, float] = {"average CAR": float(self.car(window).mean()), "events": n}
        null = "the average cumulative abnormal return is zero"
        if method == "cross_section":
            car = self.car(window)
            statistic = float(car.mean() / (car.std(ddof=1) / np.sqrt(n)))
            name, df = "Cross-sectional t-test", n - 1
        elif method == "patell":
            scar = self.standardized_car(window)
            dof = self.parameters["n_estimation"] - self._n_parameters
            statistic = float(scar.sum() / np.sqrt((dof / (dof - 2)).sum()))
            name, df = "Patell test", 0
        elif method in ("bmp", "kolari_pynnonen"):
            scar = self.standardized_car(window)
            statistic = float(scar.mean() / (scar.std(ddof=1) / np.sqrt(n)))
            name, df = "BMP standardised cross-sectional test", n - 1
            if method == "kolari_pynnonen":
                correlation = self._mean_correlation(window)
                if correlation <= -1 / (n - 1):
                    raise SpecificationError("the estimated cross-correlation is too negative")
                statistic *= float(np.sqrt((1 - correlation) / (1 + (n - 1) * correlation)))
                details["average cross-correlation"] = correlation
                name = "Kolari-Pynnonen test"
        elif method == "rank":
            statistic = self._rank_statistic(window)
            name, df = "Corrado rank test", 0
            null = "abnormal returns in the window are not shifted"
        else:
            raise SpecificationError(f"unknown method {method!r}")
        reference = stats.t(df) if df else stats.norm()
        return HypothesisTest(
            name=f"{name}, days [{window[0]},{window[1]}]",
            statistic=statistic,
            pvalue=float(2 * reference.sf(abs(statistic))),
            null=null,
            alternative="it is not zero" if method != "rank" else "they are shifted",
            distribution=f"t({df})" if df else "N(0,1)",
            details=details,
        )

    def test_table(
        self,
        windows: Sequence[Window],
        methods: Sequence[EventTest] = ("cross_section", "patell", "bmp", "rank"),
    ) -> pd.DataFrame:
        """Average CAR and the p-values of several tests for several windows."""
        rows = {}
        for window in windows:
            car = self.car(window)
            row = {
                "mean_car": car.mean(),
                "median_car": car.median(),
                "share_positive": (car > 0).mean(),
            }
            row |= {f"p_{method}": self.test(window, method).pvalue for method in methods}
            rows[f"[{window[0]},{window[1]}]"] = row
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("window")

    @property
    def _n_parameters(self) -> int:
        return self.parameters.shape[1] - 2

    def _mean_correlation(self, window: Window) -> float:
        """Average correlation of standardised CARs implied by the estimation residuals."""
        n, length = self.n_events, window[1] - window[0] + 1
        first_row = self._event_rows + self.estimation_window[0]
        start = first_row.min()
        n_estimation = self._estimation_residuals.shape[1]
        calendar = np.full((int(first_row.max() - start) + n_estimation, n), np.nan)
        for j, row in enumerate(first_row - start):
            calendar[row : row + n_estimation, j] = self._estimation_residuals[j]
        correlation = pd.DataFrame(calendar).corr(min_periods=30).to_numpy()
        distance = np.abs(self._event_rows[:, None] - self._event_rows)
        overlap = np.maximum(length - distance, 0) / length
        other = ~np.eye(n, dtype=bool)
        needed = other & (overlap > 0)
        if np.isnan(correlation[needed]).any():
            raise DataError("too few common estimation days to measure correlation between events")
        weighted = np.where(overlap > 0, correlation, 0.0) * overlap
        return float(weighted[other].sum() / (n * (n - 1)))

    def _rank_statistic(self, window: Window) -> float:
        combined = np.hstack([self._estimation_residuals, self.abnormal.to_numpy()])
        ranks = pd.DataFrame(combined).rank(axis=1)
        observed = ranks.notna().sum(axis=1)
        centered = ranks.div(observed + 1, axis=0) - 0.5
        daily = centered.mean(axis=0).to_numpy()
        columns = self._estimation_residuals.shape[1] + self._columns(window)
        spread = np.sqrt(np.nanmean(daily**2))
        return float(np.sqrt(len(columns)) * daily[columns].mean() / spread)


def abnormal_returns(
    returns: pd.DataFrame,
    events: pd.DataFrame,
    *,
    model: NormalReturnModel = "market",
    market: pd.Series | None = None,
    factors: pd.DataFrame | None = None,
    risk_free: pd.Series | None = None,
    event_window: Window = (-10, 10),
    estimation_window: Window = (-250, -21),
    min_estimation_obs: int = 100,
    max_shift: int = 5,
) -> AbnormalReturns:
    r"""Compute abnormal returns around events.

    Parameters
    ----------
    returns
        Simple returns, dates x firms, with one row per trading day.
    events
        Columns ``firm`` and ``date``. A firm may appear several times. Results keep the
        index of this frame, so CARs can be joined to other columns of it. The time of
        day is ignored: date announcements made after the close to the next day yourself.
    model
        ``"market"``: :math:`R_i=\alpha_i+\beta_i R_m+\varepsilon_i`.
        ``"market_adjusted"``: :math:`AR = R_i - R_m`. ``"mean"``: the firm's average
        return. ``"factor"``: regression on all columns of ``factors``.
    market
        Market return for the first two models.
    factors
        Factor returns for ``model="factor"``.
    risk_free
        Subtracted from stock returns (and from ``market``) if given. Use it with factor
        models whose factors are excess returns.
    event_window, estimation_window
        First and last trading day relative to the event. The estimation window must end
        before the event window begins; a gap protects against information leakage.
    min_estimation_obs
        Events with fewer observed returns in the estimation window are excluded.
    max_shift
        Events on non-trading days move to the next trading day if it is at most this
        many calendar days later, and are excluded otherwise.

    Warns
    -----
    DataHandlingWarning
        If events are excluded or moved, or if times of day are ignored. ``excluded``
        lists the reasons.
    """
    require_columns(events, ["firm", "date"])
    if not isinstance(returns.index, pd.DatetimeIndex) or not returns.index.is_unique:
        raise DataError("returns needs a DatetimeIndex without duplicates")
    if not returns.index.is_monotonic_increasing:
        raise DataError("returns must be sorted by date")
    if event_window[0] > event_window[1] or estimation_window[0] > estimation_window[1]:
        raise SpecificationError("windows must be (first, last) with first <= last")
    if estimation_window[1] >= event_window[0]:
        raise SpecificationError("the estimation window must end before the event window begins")

    flags = np.isinf(returns.to_numpy(dtype=float)).any(axis=0)
    infinite = [firm for firm, flag in zip(returns.columns, flags, strict=True) if flag]
    if infinite:
        raise DataError(
            f"infinite returns for {infinite[:5]}; a common cause is a price of zero. Decide "
            "explicitly how to treat them"
        )
    regressors = _regressors(returns.index, model, market, factors, risk_free)
    adjusted = returns.astype(float)
    if risk_free is not None and model != "market_adjusted":
        adjusted = adjusted.sub(_aligned(risk_free, returns.index, "risk_free"), axis=0)
    matrix = adjusted.to_numpy()
    X_all = regressors.to_numpy()
    column_of = {firm: j for j, firm in enumerate(returns.columns)}
    timestamps = pd.DatetimeIndex(pd.to_datetime(events["date"]))
    if (timestamps.tz is None) != (returns.index.tz is None):
        raise DataError(
            "either returns or events have a time zone and the other has not; remove it with "
            "tz_localize(None)"
        )
    if timestamps.tz is not None:
        timestamps = timestamps.tz_convert(returns.index.tz)
    dates = timestamps.normalize()
    days = returns.index.normalize()
    if not days.is_unique:
        raise DataError("returns must have one row per day")
    rows = days.searchsorted(dates).tolist()
    relative_event = np.arange(event_window[0], event_window[1] + 1)
    relative_estimation = np.arange(estimation_window[0], estimation_window[1] + 1)
    k = X_all.shape[1]
    if min_estimation_obs < k + 3:
        raise SpecificationError(f"min_estimation_obs must be at least {k + 3}")

    used, excluded, abnormal, covariances, residual_rows, parameters = [], [], [], [], [], []
    n_moved = 0
    for label, firm, date, row in zip(events.index, events["firm"], dates, rows, strict=True):
        reason = None
        if pd.isna(date):
            reason = "missing event date"
        elif firm not in column_of:
            reason = "no returns for this firm"
        elif row >= len(returns.index) or (days[row] - date).days > max_shift:
            reason = f"no trading day within {max_shift} days"
        elif row + estimation_window[0] < 0 or row + event_window[1] >= len(returns.index):
            reason = "windows extend beyond the sample"
        if reason is None:
            y_event = matrix[row + relative_event, column_of[firm]]
            X_event = X_all[row + relative_event]
            y_estimation = matrix[row + relative_estimation, column_of[firm]]
            X_estimation = X_all[row + relative_estimation]
            observed = ~np.isnan(y_estimation)
            if np.isnan(y_event).any():
                reason = "missing returns in the event window"
            elif observed.sum() < min_estimation_obs:
                reason = f"fewer than {min_estimation_obs} estimation returns"
        if reason is not None:
            excluded.append({"event": label, "firm": firm, "date": date, "reason": reason})
            continue

        n_moved += int(days[row] != date)
        residuals = np.full(len(relative_estimation), np.nan)
        if k:
            X = X_estimation[observed]
            inverse = np.linalg.pinv(X.T @ X)
            coefficients = inverse @ X.T @ y_estimation[observed]
            residuals[observed] = y_estimation[observed] - X @ coefficients
            ar = y_event - X_event @ coefficients
            s2 = np.nansum(residuals**2) / (observed.sum() - k)
            covariance = s2 * (np.eye(len(ar)) + X_event @ inverse @ X_event.T)
        else:
            assert market is not None
            benchmark = _aligned(market, returns.index, "market").to_numpy()
            coefficients = np.empty(0)
            residuals = y_estimation - benchmark[row + relative_estimation]
            ar = y_event - benchmark[row + relative_event]
            s2 = np.nanmean(residuals**2)
            covariance = s2 * np.eye(len(ar))
        if s2 <= 0:
            reason = "returns do not vary"
            excluded.append({"event": label, "firm": firm, "date": date, "reason": reason})
            continue
        used.append(
            {"event": label, "firm": firm, "date": date, "day0": returns.index[row], "row": row}
        )
        abnormal.append(ar)
        covariances.append(covariance)
        residual_rows.append(residuals)
        parameters.append([*coefficients, np.sqrt(s2), int(observed.sum())])

    excluded_frame = pd.DataFrame(excluded, columns=["event", "firm", "date", "reason"]).set_index(
        "event"
    )
    if not used:
        raise DataError(f"no usable events: {excluded_frame['reason'].value_counts().to_dict()}")
    notes = []
    if excluded:
        counts = excluded_frame["reason"].value_counts().to_dict()
        notes.append(f"{len(excluded)} of {len(events)} events excluded: {counts}")
    if n_moved:
        notes.append(f"{n_moved} events on non-trading days moved to the next trading day")
    if (timestamps != dates).any():
        notes.append(
            "the time of day of events is ignored; announcements after the close belong to the "
            "next day"
        )
    for note in notes:
        warnings.warn(note, DataHandlingWarning, stacklevel=2)

    used_frame = pd.DataFrame(used).set_index("event")
    span = event_window[1] - event_window[0]
    ordered = used_frame.sort_values(["firm", "row"])
    repeated = ordered.groupby("firm")["row"].diff() <= span
    if repeated.any():
        notes.append(f"{int(repeated.sum())} event windows overlap with another event of the firm")
    if used_frame["day0"].duplicated().any():
        notes.append(
            "several events share a date, so abnormal returns may be correlated across firms; "
            "see method='kolari_pynnonen'"
        )
    index = used_frame.index
    parameters_frame = pd.DataFrame(
        parameters, index=index, columns=[*regressors.columns, "residual_std", "n_estimation"]
    )
    return AbnormalReturns(
        abnormal=pd.DataFrame(np.array(abnormal), index=index, columns=relative_event),
        events=used_frame.drop(columns="row"),
        parameters=parameters_frame,
        excluded=excluded_frame,
        model=model,
        event_window=event_window,
        estimation_window=estimation_window,
        notes=tuple(notes),
        _forecast_cov=np.array(covariances),
        _estimation_residuals=np.array(residual_rows),
        _event_rows=used_frame["row"].to_numpy(),
    )


def _aligned(series: pd.Series, index: pd.DatetimeIndex, name: str) -> pd.Series:
    aligned = series.reindex(index).astype(float)
    if np.isinf(aligned.to_numpy()).any():
        raise DataError(f"{name} contains infinite values")
    if aligned.isna().any():
        raise DataError(f"{name} is missing on {int(aligned.isna().sum())} return dates")
    return aligned


def _regressors(
    index: pd.DatetimeIndex,
    model: str,
    market: pd.Series | None,
    factors: pd.DataFrame | None,
    risk_free: pd.Series | None,
) -> pd.DataFrame:
    """Design matrix of the normal-return model; no columns for market-adjusted returns."""
    if model in ("market", "market_adjusted") and market is None:
        raise SpecificationError(f"model={model!r} needs the market return")
    if model == "mean":
        return pd.DataFrame({"alpha": 1.0}, index=index)
    if model == "market_adjusted":
        return pd.DataFrame(index=index)
    if model == "market":
        assert market is not None
        values = _aligned(market, index, "market")
        if risk_free is not None:
            values = values - _aligned(risk_free, index, "risk_free")
        return pd.DataFrame({"alpha": 1.0, "beta": values})
    if model == "factor":
        if factors is None:
            raise SpecificationError("model='factor' needs factors")
        columns = {str(name): _aligned(factors[name], index, str(name)) for name in factors}
        return pd.DataFrame({"alpha": 1.0, **columns})
    raise SpecificationError(f"unknown model {model!r}")
