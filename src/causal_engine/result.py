from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class CausalEffectResult:

    effect: float

    standard_error: float

    confidence_interval: Tuple[float, float]

    p_value: float

    z_statistic: float

    diagnostics: Dict

    treatment: str

    outcome: str

    features: list

    propensity_model: str

    outcome_model: str

    n_folds: int


    def summary(self):

        lower, upper = self.confidence_interval

        diagnostics = self.diagnostics

        print()
        print("=" * 65)
        print("                 CAUSAL ENGINE")
        print("             Causal Analysis Report")
        print("=" * 65)

        print()
        print("ANALYSIS CONFIGURATION")
        print("-" * 65)

        print(f"Treatment variable : {self.treatment}")
        print(f"Outcome variable   : {self.outcome}")

        print(
            f"Covariates         : "
            f"{', '.join(self.features)}"
        )

        print(
            f"Propensity model   : "
            f"{self.propensity_model}"
        )

        print(
            f"Outcome model      : "
            f"{self.outcome_model}"
        )

        print(
            f"Cross-fitting      : "
            f"{self.n_folds}-fold"
        )


        print()
        print("CAUSAL EFFECT")
        print("-" * 65)

        print(
            f"Estimated ATE      : "
            f"{self.effect:.6f}"
        )

        print(
            f"Standard Error     : "
            f"{self.standard_error:.6f}"
        )

        print(
            f"95% Confidence CI  : "
            f"({lower:.6f}, {upper:.6f})"
        )

        print(
            f"Z-statistic        : "
            f"{self.z_statistic:.6f}"
        )

        print(
            f"P-value            : "
            f"{self.p_value:.6g}"
        )


        print()
        print("OVERLAP DIAGNOSTICS")
        print("-" * 65)

        print(
            f"Sample size        : "
            f"{diagnostics['sample_size']:,}"
        )

        print(
            f"Treatment rate     : "
            f"{diagnostics['treatment_rate']:.4f}"
        )

        print(
            f"Propensity min     : "
            f"{diagnostics['propensity_min']:.6f}"
        )

        print(
            f"Propensity max     : "
            f"{diagnostics['propensity_max']:.6f}"
        )

        print(
            f"Propensity < 0.05  : "
            f"{diagnostics['fraction_propensity_below_0.05']:.2%}"
        )

        print(
            f"Propensity > 0.95  : "
            f"{diagnostics['fraction_propensity_above_0.95']:.2%}"
        )

        print(
            f"Residual T variance: "
            f"{diagnostics['residual_treatment_variance']:.6f}"
        )


        print()
        print("INTERPRETATION")
        print("-" * 65)

        print(
            f"The estimated average causal effect of "
            f"'{self.treatment}' on '{self.outcome}' "
            f"is {self.effect:.4f} outcome units."
        )

        print(
            f"The 95% confidence interval is "
            f"({lower:.4f}, {upper:.4f})."
        )

        if self.p_value < 0.05:
            print(
                "The estimate is statistically distinguishable "
                "from zero at the 5% significance level."
            )
        else:
            print(
                "The estimate is not statistically distinguishable "
                "from zero at the 5% significance level."
            )


        print()
        print("=" * 65)