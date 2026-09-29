import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))


from causal_engine import CausalEngine


def test_engine_runs():

    data_path = (
        PROJECT_ROOT
        / "data"
        / "synthetic_causal_data.csv"
    )

    df = pd.read_csv(data_path)

    features = [
        "income",
        "age",
        "credit_score",
        "account_tenure",
        "monthly_spend",
        "app_engagement",
    ]

    engine = CausalEngine(
        treatment="treatment",
        outcome="outcome",
        features=features,
        n_folds=5,
    )

    result = engine.fit(df)

    assert result is not None
    assert isinstance(result.effect, float)
    assert result.standard_error > 0
    assert result.confidence_interval[0] < result.effect
    assert result.confidence_interval[1] > result.effect