from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from .crossfit import cross_fit
from .estimator import estimate_effect
from .inference import calculate_inference
from .diagnostics import calculate_diagnostics
from .result import CausalEffectResult


class CausalEngine:

    def __init__(
        self,
        treatment,
        outcome,
        features,
        propensity_model=None,
        outcome_model=None,
        model_type="linear",
        n_folds=5,
        random_state=42
    ):

        self.treatment = treatment
        self.outcome = outcome
        self.features = features
        self.n_folds = n_folds
        self.random_state = random_state

        # -----------------------------------------
        # Select nuisance models
        # -----------------------------------------

        if propensity_model is None:
            propensity_model = self._create_propensity_model(
                model_type
            )

        if outcome_model is None:
            outcome_model = self._create_outcome_model(
                model_type
            )

        self.propensity_model = propensity_model
        self.outcome_model = outcome_model

    # =========================================================
    # Propensity model factory
    # =========================================================

    def _create_propensity_model(self, model_type):

        if model_type == "linear":
            return LogisticRegression(
                max_iter=1000
            )

        if model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=5,
                random_state=self.random_state,
                n_jobs=-1
            )

        if model_type == "xgboost":
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                eval_metric="logloss"
            )

        raise ValueError(
            f"Unknown model_type: {model_type}"
        )

    # =========================================================
    # Outcome model factory
    # =========================================================

    def _create_outcome_model(self, model_type):

        if model_type == "linear":
            return LinearRegression()

        if model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=5,
                random_state=self.random_state,
                n_jobs=-1
            )

        if model_type == "xgboost":
            from xgboost import XGBRegressor

            return XGBRegressor(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1
            )

        raise ValueError(
            f"Unknown model_type: {model_type}"
        )

    # =========================================================
    # Fit
    # =========================================================

    def fit(self, df):

        # -----------------------------------------
        # Validate columns
        # -----------------------------------------

        required_columns = (
            self.features
            + [self.treatment, self.outcome]
        )

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        if self.n_folds < 2:
            raise ValueError(
                "n_folds must be at least 2."
            )

        # -----------------------------------------
        # Extract data
        # -----------------------------------------

        X = df[self.features]
        T = df[self.treatment]
        Y = df[self.outcome]

        # -----------------------------------------
        # Cross-fitting
        # -----------------------------------------

        e_hat, m_hat = cross_fit(
            X=X,
            T=T,
            Y=Y,
            propensity_model=self.propensity_model,
            outcome_model=self.outcome_model,
            n_folds=self.n_folds,
            random_state=self.random_state
        )

        # -----------------------------------------
        # DML estimation
        # -----------------------------------------

        (
            effect,
            treatment_residual,
            outcome_residual
        ) = estimate_effect(
            treatment=T,
            outcome=Y,
            propensity=e_hat,
            outcome_prediction=m_hat
        )

        # -----------------------------------------
        # Statistical inference
        # -----------------------------------------

        (
            standard_error,
            confidence_interval,
            z_statistic,
            p_value
        ) = calculate_inference(
            effect=effect,
            treatment_residual=treatment_residual,
            outcome_residual=outcome_residual
        )

        # -----------------------------------------
        # Diagnostics
        # -----------------------------------------

        diagnostics = calculate_diagnostics(
            treatment=T,
            propensity=e_hat,
            treatment_residual=treatment_residual,
            n_folds=self.n_folds
        )

        # -----------------------------------------
        # Return result
        # -----------------------------------------

        return CausalEffectResult(
        effect=effect,
        standard_error=standard_error,
        confidence_interval=confidence_interval,
        p_value=p_value,
        z_statistic=z_statistic,
        diagnostics=diagnostics,

        treatment=self.treatment,
        outcome=self.outcome,
        features=self.features,

        propensity_model=type(
            self.propensity_model
        ).__name__,

        outcome_model=type(
            self.outcome_model
        ).__name__,

        n_folds=self.n_folds
    )