import numpy as np


def estimate_effect(treatment, outcome, propensity, outcome_prediction):

    treatment_residual = (
        treatment.to_numpy() - propensity
    )

    outcome_residual = (
        outcome.to_numpy() - outcome_prediction
    )

    numerator = np.sum(
        treatment_residual * outcome_residual
    )

    denominator = np.sum(
        treatment_residual ** 2
    )

    if denominator <= 0:
        raise ValueError(
            "Insufficient residual treatment variation."
        )

    effect = numerator / denominator

    return (
        effect,
        treatment_residual,
        outcome_residual
    )