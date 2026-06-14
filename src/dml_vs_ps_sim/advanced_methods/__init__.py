"""Advanced causal estimators used by the multi-agent simulation study."""

from dml_vs_ps_sim.advanced_methods.aiptw import estimate_aiptw
from dml_vs_ps_sim.advanced_methods.bart import estimate_bart
from dml_vs_ps_sim.advanced_methods.dr_dml import estimate_dr_dml
from dml_vs_ps_sim.advanced_methods.regular_dml import estimate_regular_dml


BEST_DML_METHOD = "Doubly Robust DML"
BEST_DML_ESTIMATOR = estimate_dr_dml

ADVANCED_ESTIMATORS = {
    BEST_DML_METHOD: BEST_DML_ESTIMATOR,
    "Augmented IPTW": estimate_aiptw,
    "Regular DML": estimate_regular_dml,
    "BART causal model": estimate_bart,
}
