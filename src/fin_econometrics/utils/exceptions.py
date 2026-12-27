"""Exception and warning types used across the toolkit."""


class FinEconError(Exception):
    """Base class of every error raised on purpose by the toolkit."""


class DataError(FinEconError, ValueError):
    """The input data violate a requirement (types, index, duplicates...)."""


class SpecificationError(FinEconError, ValueError):
    """The requested model is not identified or is specified inconsistently."""


class EstimationError(FinEconError, RuntimeError):
    """An estimator failed to produce a usable result."""


class MissingDependencyError(FinEconError, ImportError):
    """An optional package needed by the requested method is not installed."""


class FinEconWarning(UserWarning):
    """Base class of every warning issued by the toolkit."""


class DataHandlingWarning(FinEconWarning):
    """Observations were dropped, filled or otherwise altered."""


class EstimationWarning(FinEconWarning):
    """A result was produced but deserves scrutiny (convergence, few clusters...)."""


class IdentificationWarning(FinEconWarning):
    """A causal reading of the result needs an assumption that looks doubtful."""
