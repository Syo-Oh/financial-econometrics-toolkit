"""OLS and WLS with explicit choices of standard errors."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import EvalEnvironment, NAAction, build_design_matrices

from fin_econometrics.utils.design import (
    Design,
    MissingPolicy,
    as_list,
    build_design,
    plain_dtypes,
)
from fin_econometrics.utils.exceptions import EstimationWarning, SpecificationError
from fin_econometrics.utils.results import EstimationResult, wald_test

CovarianceType = Literal["conventional", "HC0", "HC1", "HC2", "HC3", "HAC", "cluster"]
_HETEROSKEDASTIC = ("HC0", "HC1", "HC2", "HC3")

# Below roughly this many clusters the cluster-robust variance is biased downwards
# (Cameron, Gelbach and Miller, 2008; Cameron and Miller, 2015).
FEW_CLUSTERS = 40


@dataclass(frozen=True)
class RegressionResult(EstimationResult):
    """An OLS or WLS result with residuals and fitted values on the original index."""

    residuals: pd.Series = field(default_factory=pd.Series, repr=False, compare=False)
    fitted: pd.Series = field(default_factory=pd.Series, repr=False, compare=False)
    design_info: Any = field(default=None, repr=False, compare=False)

    def predict(self, data: pd.DataFrame) -> pd.Series:
        """Predicted values for new data, applying the formula's transformations.

        Rows with missing regressors get a missing prediction.
        """
        (X,) = build_design_matrices(
            [self.design_info],
            plain_dtypes(data).reset_index(drop=True),
            NA_action=NAAction(on_NA="drop", NA_types=["None", "NaN"]),
            return_type="dataframe",
        )
        values = np.full(len(data), np.nan)
        values[X.index.to_numpy()] = X.to_numpy(dtype=float) @ self.params.to_numpy()
        return pd.Series(values, index=data.index, name=f"{self.dependent} (predicted)")


def newey_west_lags(n_obs: int) -> int:
    r"""Rule-of-thumb truncation lag :math:`\lfloor 4 (T/100)^{2/9} \rfloor`.

    It does not adapt to how persistent the data are. Report results for longer lags too,
    in particular for overlapping returns, where at least h - 1 lags are needed.
    """
    return int(np.floor(4 * (n_obs / 100) ** (2 / 9)))


def ols(
    data: pd.DataFrame,
    formula: str,
    *,
    cov_type: CovarianceType = "HC1",
    cluster: str | Sequence[str] | None = None,
    hac_lags: int | None = None,
    missing: MissingPolicy = "drop",
) -> RegressionResult:
    r"""Ordinary least squares.

    Estimates :math:`\hat\beta = (X'X)^{-1}X'y`. OLS always estimates the best linear
    predictor; reading a slope as a causal effect needs :math:`E[\varepsilon|X]=0`, which
    no output of this function can verify.

    Parameters
    ----------
    data
        One row per observation. For ``cov_type="HAC"`` rows must be in time order.
    formula
        For example ``"y ~ x1 * x2 + I(x1**2) + C(industry) + np.log(size)"``.
    cov_type
        ``"conventional"`` assumes homoskedastic, uncorrelated errors. ``"HC0"`` to
        ``"HC3"`` allow heteroskedasticity; HC3 is the most conservative in small samples.
        ``"HAC"`` (Newey-West) also allows serial correlation. ``"cluster"`` allows any
        correlation within clusters.
    cluster
        One column, or two for two-way clustering. Implies ``cov_type="cluster"``.
    hac_lags
        Truncation lag of the Bartlett kernel; default :func:`newey_west_lags`.
    missing
        ``"drop"`` (with a warning) or ``"raise"``.

    Returns
    -------
    RegressionResult
        Inference uses the t distribution with n - k degrees of freedom, or G - 1 for
        clustered errors. ``native`` is the statsmodels result.
    """
    return _fit(data, formula, None, cov_type, cluster, hac_lags, missing)


def wls(
    data: pd.DataFrame,
    formula: str,
    *,
    weights: str,
    cov_type: CovarianceType = "HC1",
    cluster: str | Sequence[str] | None = None,
    hac_lags: int | None = None,
    missing: MissingPolicy = "drop",
) -> RegressionResult:
    """Weighted least squares.

    Parameters
    ----------
    weights
        Column proportional to the inverse error variance. Weighting observations by size
        instead changes the estimand to a size-weighted slope.
    data, formula, cov_type, cluster, hac_lags, missing
        As in :func:`ols`.
    """
    return _fit(data, formula, weights, cov_type, cluster, hac_lags, missing)


def _fit(
    data: pd.DataFrame,
    formula: str,
    weights: str | None,
    cov_type: CovarianceType,
    cluster: str | Sequence[str] | None,
    hac_lags: int | None,
    missing: MissingPolicy,
    environment: EvalEnvironment | None = None,
) -> RegressionResult:
    clusters = as_list(cluster)
    if clusters:
        cov_type = "cluster"
    elif cov_type == "cluster":
        raise SpecificationError("cov_type='cluster' needs the cluster argument")
    if hac_lags is not None and cov_type != "HAC":
        raise SpecificationError("hac_lags only applies to cov_type='HAC'")

    design = build_design(
        data,
        formula,
        also_required=[*clusters, *as_list(weights)],
        missing=missing,
        caller_depth=3,
        environment=environment,
    )
    notes: list[str] = []
    options, description = _covariance(design, cov_type, clusters, hac_lags, notes)

    if weights is None:
        model = sm.OLS(design.y, design.X)
    else:
        weight_values = design.data[weights].to_numpy(dtype=float)
        if (weight_values <= 0).any():
            raise SpecificationError(f"weights in {weights!r} must be positive")
        model = sm.WLS(design.y, design.X, weights=weight_values)
    native = model.fit(use_t=True, **options)
    if native.ssr <= np.finfo(float).eps * max(float(native.centered_tss), 1e-300) * native.nobs:
        notes.append("the regressors fit the dependent variable perfectly; inference is void")
        warnings.warn(notes[-1], EstimationWarning, stacklevel=3)

    covariance = native.cov_params()
    warn_negative_variances(covariance, notes, stacklevel=4)

    result = RegressionResult(
        estimator="OLS" if weights is None else "WLS",
        dependent=formula.split("~")[0].strip(),
        params=native.params.rename("coef"),
        cov=covariance,
        nobs=int(native.nobs),
        cov_description=description,
        df_inference=float(getattr(native, "df_resid_inference", None) or native.df_resid),
        fit_stats={
            "r2": float(native.rsquared),
            "adj_r2": float(native.rsquared_adj),
            "rmse": float(np.sqrt(native.mse_resid)),
            "loglik": float(native.llf),
            "aic": float(native.aic),
            "bic": float(native.bic),
        },
        spec={
            "formula": formula,
            "weights": weights,
            "cov_type": cov_type,
            "cluster": clusters or None,
            "hac_lags": options.get("cov_kwds", {}).get("maxlags"),
            "missing": missing,
        },
        sample=design.sample,
        notes=tuple(notes),
        native=native,
        residuals=pd.Series(np.asarray(native.resid), design.data.index, name="residual"),
        fitted=pd.Series(np.asarray(native.fittedvalues), design.data.index, name="fitted"),
        design_info=design.design_info,
    )
    return _with_model_f_test(result)


def warn_negative_variances(covariance: pd.DataFrame, notes: list[str], stacklevel: int) -> None:
    """Announce standard errors that do not exist, which two-way clustering can produce."""
    negative = covariance.index[np.diag(covariance) < 0].tolist()
    if negative:
        notes.append(
            f"the estimated covariance is not positive semi-definite: no standard errors for "
            f"{negative}. This happens with few clusters in two dimensions; cluster by one"
        )
        warnings.warn(notes[-1], EstimationWarning, stacklevel=stacklevel)


def _covariance(
    design: Design,
    cov_type: CovarianceType,
    clusters: list[str],
    hac_lags: int | None,
    notes: list[str],
) -> tuple[dict[str, Any], str]:
    """Translate the requested covariance into statsmodels options and a description."""
    if cov_type == "conventional":
        return {"cov_type": "nonrobust"}, "conventional (homoskedastic, uncorrelated errors)"
    if cov_type in _HETEROSKEDASTIC:
        return {"cov_type": cov_type}, f"heteroskedasticity-robust ({cov_type})"
    if cov_type == "HAC":
        index = design.data.index
        if isinstance(index, pd.DatetimeIndex) and not index.is_monotonic_increasing:
            raise SpecificationError("HAC standard errors need rows in time order; sort first")
        lags = newey_west_lags(len(design.y)) if hac_lags is None else hac_lags
        if design.sample.n_dropped:
            notes.append(
                "HAC treats the remaining rows as consecutive although "
                f"{design.sample.n_dropped} rows were dropped"
            )
        options = {"cov_type": "HAC", "cov_kwds": {"maxlags": lags, "use_correction": True}}
        return options, f"HAC / Newey-West (Bartlett kernel, {lags} lags)"
    if cov_type != "cluster":
        raise SpecificationError(f"unknown cov_type {cov_type!r}")

    if len(clusters) > 2:
        raise SpecificationError("at most two cluster dimensions are supported")
    codes = np.column_stack([pd.factorize(design.data[name])[0] for name in clusters])
    counts = codes.max(axis=0) + 1
    if counts.min() < 2:
        raise SpecificationError(f"cannot cluster on a constant variable: {clusters}")
    if counts.min() < FEW_CLUSTERS:
        notes.append(
            f"only {counts.min()} clusters: cluster-robust standard errors are likely too "
            "small; consider a wild cluster bootstrap"
        )
        warnings.warn(notes[-1], EstimationWarning, stacklevel=4)
    label = " and ".join(f"{n} (G={g})" for n, g in zip(clusters, counts, strict=True))
    groups = codes[:, 0] if len(clusters) == 1 else codes
    options = {"cov_type": "cluster", "cov_kwds": {"groups": groups, "use_correction": True}}
    return options, f"clustered by {label}"


def _with_model_f_test(result: RegressionResult) -> RegressionResult:
    """Add the robust F test that all slopes are zero, when it exists."""
    slopes = [name for name in result.params.index if name != "Intercept"]
    if not slopes:
        return result
    try:
        test = wald_test(result, slopes, use_f=True)
    except SpecificationError:
        note = "the joint F test is not available: the covariance of the slopes is singular"
        if result.spec["cluster"]:
            note += ", as happens with fewer clusters than slopes"
        return replace(result, notes=(*result.notes, note))
    stats = {**result.fit_stats, "f": test.statistic, "f_pvalue": test.pvalue}
    return replace(result, fit_stats=stats)
