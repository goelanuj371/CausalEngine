import numpy as np


def calculate_diagnostics(
    treatment,
    propensity,
    treatment_residual,
    n_folds
):

    treatment_rate = treatment.mean()

    propensity_min = propensity.min()
    propensity_max = propensity.max()

    low_overlap_fraction = np.mean(
        propensity < 0.05
    )

    high_overlap_fraction = np.mean(
        propensity > 0.95
    )

    residual_treatment_variance = np.mean(
        treatment_residual ** 2
    )

    diagnostics = {
        "sample_size": len(treatment),
        "treatment_rate": treatment_rate,
        "propensity_min": propensity_min,
        "propensity_max": propensity_max,
        "fraction_propensity_below_0.05":
            low_overlap_fraction,
        "fraction_propensity_above_0.95":
            high_overlap_fraction,
        "residual_treatment_variance":
            residual_treatment_variance,
        "n_folds": n_folds
    }

    return diagnostics