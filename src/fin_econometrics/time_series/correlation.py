"""Autocorrelation analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa import stattools

from fin_econometrics.diagnostics.residuals import ljung_box_statistics
from fin_econometrics.utils.design import as_series
from fin_econometrics.utils.exceptions import SpecificationError


def correlogram(series: Any, lags: int = 20, *, level: float = 0.95) -> pd.DataFrame:
    r"""ACF, PACF and Ljung-Box statistics for lags 1 to ``lags``.

    ``bound`` is the half-width of the confidence band for white noise,
    :math:`z/\sqrt{T}`. Among 20 lags about one exceeds the 95% band by chance. The band
    is too narrow when the series is conditionally heteroskedastic, as returns are.
    """
    values = as_series(series, "series", in_order=True)
    if lags >= len(values) // 2:
        raise SpecificationError(f"{lags} lags are too many for {len(values)} observations")
    box = ljung_box_statistics(values.to_numpy(), lags)
    return pd.DataFrame(
        {
            "acf": stattools.acf(values, nlags=lags, result_object=False)[1:],
            "pacf": stattools.pacf(values, nlags=lags, method="ols", result_object=False)[1:],
            "bound": stats.norm.ppf(0.5 + level / 2) / np.sqrt(len(values)),
            "ljung_box": box,
            "ljung_box_p": stats.chi2.sf(box, np.arange(1, lags + 1)),
        },
        index=pd.RangeIndex(1, lags + 1, name="lag"),
    )
