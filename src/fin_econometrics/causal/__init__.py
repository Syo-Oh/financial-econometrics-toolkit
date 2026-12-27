"""Research designs for causal questions.

Every estimator here returns a number for any data set. Whether the number is a causal
effect depends on the identifying assumption stated in its documentation.
"""

from fin_econometrics.causal.abnormal_returns import AbnormalReturns, abnormal_returns
from fin_econometrics.causal.did import (
    EventStudyResult,
    PermutationResult,
    TreatmentDesign,
    describe_treatment,
    did_two_by_two,
    event_study,
    first_treatment_period,
    permutation_test,
    placebo_timing_test,
    twfe_did,
)
from fin_econometrics.causal.iv import (
    AndersonRubinResult,
    IVResult,
    anderson_rubin,
    endogeneity_test,
    first_stage_summary,
    iv_2sls,
    overidentification_test,
    weak_instrument_test,
)
from fin_econometrics.causal.rdd import (
    RDDResult,
    rdd,
    rdd_bandwidth_sensitivity,
    rdd_covariate_balance,
    rdd_density_test,
    rdd_donut,
    rdd_placebo_cutoffs,
)
from fin_econometrics.causal.staggered import (
    BaconResult,
    StaggeredResult,
    bacon_decomposition,
    callaway_santanna,
)

__all__ = [
    "AbnormalReturns",
    "AndersonRubinResult",
    "BaconResult",
    "EventStudyResult",
    "IVResult",
    "PermutationResult",
    "RDDResult",
    "StaggeredResult",
    "TreatmentDesign",
    "abnormal_returns",
    "anderson_rubin",
    "bacon_decomposition",
    "callaway_santanna",
    "describe_treatment",
    "did_two_by_two",
    "endogeneity_test",
    "event_study",
    "first_stage_summary",
    "first_treatment_period",
    "iv_2sls",
    "overidentification_test",
    "permutation_test",
    "placebo_timing_test",
    "rdd",
    "rdd_bandwidth_sensitivity",
    "rdd_covariate_balance",
    "rdd_density_test",
    "rdd_donut",
    "rdd_placebo_cutoffs",
    "twfe_did",
    "weak_instrument_test",
]
