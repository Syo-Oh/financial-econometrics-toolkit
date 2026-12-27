"""Shared result types, formula handling, errors and experiment records."""

from fin_econometrics.utils.exceptions import (
    DataError,
    DataHandlingWarning,
    EstimationError,
    EstimationWarning,
    FinEconError,
    FinEconWarning,
    IdentificationWarning,
    MissingDependencyError,
    SpecificationError,
)
from fin_econometrics.utils.experiment import ExperimentRecord
from fin_econometrics.utils.results import (
    EstimationResult,
    HypothesisTest,
    SampleInfo,
    significance_stars,
    stack_tests,
    wald_test,
)

__all__ = [
    "DataError",
    "DataHandlingWarning",
    "EstimationError",
    "EstimationResult",
    "EstimationWarning",
    "ExperimentRecord",
    "FinEconError",
    "FinEconWarning",
    "HypothesisTest",
    "IdentificationWarning",
    "MissingDependencyError",
    "SampleInfo",
    "SpecificationError",
    "significance_stars",
    "stack_tests",
    "wald_test",
]
