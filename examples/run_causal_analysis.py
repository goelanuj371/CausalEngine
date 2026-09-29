import sys
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# Make the local package importable
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))


# ---------------------------------------------------------
# Import CausalEngine
# ---------------------------------------------------------

from causal_engine import CausalEngine


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

DATA_PATH = PROJECT_ROOT / "data" / "synthetic_causal_data.csv"

TREATMENT = "treatment"
OUTCOME = "outcome"

FEATURES = [
    "income",
    "age",
    "credit_score",
    "account_tenure",
    "monthly_spend",
    "app_engagement",
]


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

df = pd.read_csv(DATA_PATH)


# ---------------------------------------------------------
# Create causal inference engine
# ---------------------------------------------------------

engine = CausalEngine(
    treatment=TREATMENT,
    outcome=OUTCOME,
    features=FEATURES,
    model_type="linear",
    n_folds=5,
    random_state=42,
)


# ---------------------------------------------------------
# Run causal analysis
# ---------------------------------------------------------

result = engine.fit(df)


# ---------------------------------------------------------
# Display results
# ---------------------------------------------------------

result.summary()