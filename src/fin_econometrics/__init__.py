"""Financial Econometrics Toolkit.

Import the subpackage you need, for example::

    from fin_econometrics import regression, reporting

    result = regression.ols(df, "y ~ x1 + x2", cov_type="HC1")

Subpackages are not imported eagerly, so ``import fin_econometrics`` is fast and
an optional dependency is only needed by the functions that use it.
"""

from importlib.metadata import version

__version__ = version("fin-econometrics")

__all__ = ["__version__"]
