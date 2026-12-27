"""Every example must run from start to finish and write its report."""

import runpy
import warnings
from pathlib import Path

import pytest

from fin_econometrics.utils import DataHandlingWarning, EstimationWarning

EXAMPLES = sorted((Path(__file__).resolve().parents[2] / "examples").glob("*/*.py"))


def test_every_module_has_an_example():
    folders = {path.parent.name for path in EXAMPLES}
    assert folders == {
        "asset_pricing",
        "causal",
        "data_management",
        "panel",
        "regression",
        "time_series",
        "volatility",
    }


@pytest.mark.slow
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_runs(path, tmp_path, capsys):
    main = runpy.run_path(str(path))["main"]
    with warnings.catch_warnings():
        # Only the toolkit's own data and few-cluster warnings are part of the lesson.
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", DataHandlingWarning)
        warnings.simplefilter("ignore", EstimationWarning)
        result = main(tmp_path)
    assert result.is_file()
    assert tmp_path in result.parents
    assert result.stat().st_size > 2000
    assert capsys.readouterr().out
