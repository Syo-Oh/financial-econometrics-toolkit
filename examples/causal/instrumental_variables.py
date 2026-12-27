"""工具变量：强工具与弱工具下的估计和推断。

运行： uv run python examples/causal/instrumental_variables.py
"""

import warnings
from pathlib import Path

from fin_econometrics.causal import (
    anderson_rubin,
    endogeneity_test,
    first_stage_summary,
    iv_2sls,
    overidentification_test,
    weak_instrument_test,
)
from fin_econometrics.data.synthetic import iv_data
from fin_econometrics.regression import ols
from fin_econometrics.reporting import regression_table
from fin_econometrics.utils import IdentificationWarning

OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "instrumental_variables"


def main(output: Path = OUTPUT) -> Path:
    print("The true effect of x is 0.5.\n")
    strong = iv_data(1500, seed=2).frame
    biased = ols(strong, "y ~ x + control")
    result = iv_2sls(strong, "y ~ control", endogenous="x", instruments=["z1", "z2"])
    print(first_stage_summary(result).round(3).to_string(), "\n")
    for test in (
        weak_instrument_test(result),
        overidentification_test(result),
        endogeneity_test(result),
    ):
        print(test, "\n")
    print(anderson_rubin(result), "\n")

    # A weak instrument: the usual t-test looks precise, the robust set does not.
    weak = iv_data(400, first_stage=(0.12,), endogeneity=0.9, seed=8).frame
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IdentificationWarning)
        fragile = iv_2sls(weak, "y ~ control", endogenous="x", instruments="z1")
    print("Warning:", caught[0].message)
    low, high = fragile.conf_int().loc["x"]
    print(f"Conventional interval: [{low:.2f}, {high:.2f}]")
    print(anderson_rubin(fragile))

    table = regression_table(
        {
            "OLS": biased,
            "First stage": result.first_stage["x"],
            "2SLS": result,
            "2SLS, weak": fragile,
        },
        title="OLS and 2SLS",
    )
    print("\n", table, sep="")
    return table.save(output / "iv_table.html")


if __name__ == "__main__":
    main()
