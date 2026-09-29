import numpy as np
from scipy.stats import norm


def calculate_inference(
    effect,
    treatment_residual,
    outcome_residual,
    alpha=0.05
):

    n = len(treatment_residual)

    # Moment condition:
    #
    # psi_i(theta)
    # = T_tilde_i *
    #   (Y_tilde_i - theta * T_tilde_i)

    psi = (
        treatment_residual
        * (
            outcome_residual
            - effect * treatment_residual
        )
    )

    # Derivative / Jacobian of the moment
    J = np.mean(
        treatment_residual ** 2
    )

    if J <= 0:
        raise ValueError(
            "Cannot estimate variance: "
            "insufficient treatment variation."
        )

    # Robust asymptotic variance
    variance = (
        np.mean(psi ** 2)
        /
        (n * J ** 2)
    )

    standard_error = np.sqrt(
        variance
    )

    z_statistic = (
        effect / standard_error
    )

    p_value = 2 * (
        1 - norm.cdf(abs(z_statistic))
    )

    critical_value = norm.ppf(
        1 - alpha / 2
    )

    lower = (
        effect
        - critical_value * standard_error
    )

    upper = (
        effect
        + critical_value * standard_error
    )

    return (
        standard_error,
        (lower, upper),
        z_statistic,
        p_value
    )