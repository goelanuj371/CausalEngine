import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold


def cross_fit(
    X,
    T,
    Y,
    propensity_model,
    outcome_model,
    n_folds=5,
    random_state=42
):
    kf = KFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_state
    )

    e_hat = np.zeros(len(X))
    m_hat = np.zeros(len(X))

    for train_idx, valid_idx in kf.split(X):

        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]

        T_train = T.iloc[train_idx]
        Y_train = Y.iloc[train_idx]

        # Fresh model for this fold
        fold_propensity_model = clone(
            propensity_model
        )

        fold_outcome_model = clone(
            outcome_model
        )

        # -----------------------------
        # Propensity model
        # -----------------------------

        fold_propensity_model.fit(
            X_train,
            T_train
        )

        e_hat[valid_idx] = (
            fold_propensity_model
            .predict_proba(X_valid)[:, 1]
        )

        # -----------------------------
        # Outcome model
        # -----------------------------

        fold_outcome_model.fit(
            X_train,
            Y_train
        )

        m_hat[valid_idx] = (
            fold_outcome_model
            .predict(X_valid)
        )

    return e_hat, m_hat