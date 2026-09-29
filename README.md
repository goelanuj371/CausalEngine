# CausalEngine

A modular Python engine for estimating causal treatment effects from observational data using **Double Machine Learning (DML)**.

## Overview

In observational studies where treatment assignment is not randomized, treated and untreated groups often differ systematically across baseline characteristics. A naive comparison of average outcomes between groups introduces selection bias.

**CausalEngine** addresses this by using Double Machine Learning to partial out the effect of observed confounders before estimating the treatment effect. Rather than directly comparing group averages, the engine separately models treatment assignment and outcome expectations using machine learning, then estimates the causal effect from the resulting orthogonalized residuals.

---

## Methodology

Let $T$ denote the binary treatment, $Y$ the observed outcome, $X$ the vector of observed pre-treatment covariates, and $\theta$ the target Average Treatment Effect (ATE).

### 1. Nuisance Models
CausalEngine estimates two nuisance functions using $K$-fold cross-fitting:
* **Propensity (Treatment) Model:** Estimates the probability of receiving treatment given covariates:
  $$e(X) = P(T = 1 \mid X)$$
* **Outcome Model:** Estimates the expected outcome given covariates:
  $$m(X) = \mathbb{E}[Y \mid X]$$

### 2. Orthogonalization (Residualization)
Out-of-fold predictions $\hat{e}(X)$ and $\hat{m}(X)$ are used to compute residualized treatment and outcome variables, stripping away variation explained by $X$:
$$\tilde{T} = T - \hat{e}(X)$$
$$\tilde{Y} = Y - \hat{m}(X)$$

### 3. Treatment Effect Estimation
The partially linear DML estimator recovers $\hat{\theta}$ by regressing the outcome residuals on the treatment residuals:
$$\hat{\theta} = \frac{\sum_{i=1}^{n} \tilde{T}_i \tilde{Y}_i}{\sum_{i=1}^{n} \tilde{T}_i^2}$$

### 4. K-Fold Cross-Fitting
To prevent overfitting bias and preserve valid asymptotic inference, nuisance models are trained via $K$-fold cross-fitting:
1. Partition the dataset into $K$ folds.
2. For each fold, train $\hat{e}(X)$ and $\hat{m}(X)$ on the remaining $K - 1$ folds.
3. Generate out-of-sample predictions and residuals on the held-out fold.
4. Aggregate out-of-sample residuals across all folds to compute $\hat{\theta}$.

---

## Pipeline Architecture

```text
Input Data (T, Y, X)
         |
         v
 K-Fold Cross-Fitting
         |
         +-----------------------+
         |                       |
         v                       v
  Treatment Model          Outcome Model
   e_hat(X)                m_hat(X)
         |                       |
         +-----------+-----------+
                     |
                     v
              Residualization
        (T_residual, Y_residual)
                     |
                     v
            DML Effect Estimate
                     |
         +-----------+-----------+
         |                       |
         v                       v
Statistical Inference   Overlap Diagnostics
         |                       |
         +-----------+-----------+
                     |
                     v
            Causal Effect Report
```

---

## Features & Diagnostics

### Supported Nuisance Models
CausalEngine provides three built-in model configurations and supports custom `scikit-learn`-compatible estimators:

| Configuration | "`model_type`" | Treatment Model | Outcome Model |
| :--- | :--- | :--- | :--- |
| **Linear** | `"linear"` | Logistic Regression | Linear Regression |
| **Random Forest** | `"rf"` / `"random_forest"` | Random Forest Classifier | Random Forest Regressor |
| **XGBoost** | `"xgboost"` | XGBoost Classifier | XGBoost Regressor |

### Statistical Inference
The engine quantifies estimation uncertainty using large-sample normal approximations ($\hat{\theta} \pm 1.96 \times \text{SE}$ for a 95% confidence interval) and reports:
* **Average Treatment Effect (ATE)**
* **Standard Error (SE)**
* **95% Confidence Interval**
* **Z-statistic & P-value**

> **Note:** Statistical precision and causal validity are distinct. A narrow confidence interval reflects low sampling variance, not the absence of unobserved confounding.

### Treatment Overlap Diagnostics
Reliable causal estimation requires the **positivity condition** ($0 < P(T = 1 \mid X) < 1$). CausalEngine automatically audits propensity score distributions and reports:
* Total sample size and empirical treatment rate
* Minimum and maximum estimated propensity scores
* Share of observations with extreme propensities ($< 0.05$ or $> 0.95$)
* Residual treatment variance across cross-fitting folds

---

## Project Structure

```text
CausalEngine/
├── src/
│   └── causal_engine/
│       ├── __init__.py
│       ├── engine.py        # Public API and pipeline orchestration
│       ├── crossfit.py      # K-fold cross-fitting and out-of-fold predictions
│       ├── estimator.py     # Partially linear DML effect estimation
│       ├── inference.py     # Standard errors, confidence intervals, hypothesis tests
│       ├── diagnostics.py   # Positivity and residual variance diagnostics
│       └── result.py        # Structured output and summary formatting
├── examples/
│   └── run_causal_analysis.py
├── tests/
│   └── test_engine.py
├── data/
│   └── synthetic_causal_data.csv
├── requirements.txt
└── README.md
```

---

## Getting Started

### Installation

```bash
git clone [https://github.com/YOUR_USERNAME/CausalEngine.git](https://github.com/YOUR_USERNAME/CausalEngine.git)
cd CausalEngine

# Create and activate a virtual environment (Linux / macOS)
python -m venv .venv
source .venv/bin/activate

# On Windows:
# python -m venv .venv
# .venv\Scripts\activate

pip install -r requirements.txt
```

### Quickstart

```python
from causal_engine import CausalEngine

engine = CausalEngine(
    treatment="treatment",
    outcome="outcome",
    features=["feature_1", "feature_2", "feature_3"],
    model_type="linear",
    n_folds=5,
    random_state=42
)

result = engine.fit(df)
result.summary()
```

To run the end-to-end demonstration on the included synthetic dataset:

```bash
python examples/run_causal_analysis.py
```

---

## Causal Assumptions & Limitations

### Identification Assumptions
Valid causal interpretation of the DML estimate requires three core assumptions:
1. **Conditional Exchangeability (Unconfoundedness):** Conditioning on observed covariates $X$ renders treatment assignment independent of potential outcomes. All relevant confounders affecting both $T$ and $Y$ are measured.
2. **Positivity (Overlap):** Every observation has a strictly positive probability of receiving either treatment status ($0 < P(T = 1 \mid X) < 1$).
3. **Consistency:** The observed outcome under the assigned treatment equals the potential outcome corresponding to that treatment level, with no interference between units (SUTVA).

### Limitations
* **Unobserved Confounding:** DML adjusts only for observed covariates; omitted confounders will still bias effect estimates.
* **Covariate Timing:** Features in $X$ must be measured prior to treatment assignment. Conditioning on post-treatment variables (colliders or mediators) introduces bias.
* **Overlap Sensitivity:** Near-deterministic treatment assignment degrades estimator stability.
* **Scope:** This MVP is optimized for CPU execution, binary treatments, and homogeneous average treatment effects (ATE) under large-sample inference.

---

## Roadmap

* [ ] Heterogeneous Treatment Effects (CATE) estimation
* [ ] Continuous and multi-valued treatment support
* [ ] Doubly Robust (AIPW / Interactive Regression Model) estimators
* [ ] Heteroskedasticity-robust and cluster-robust standard errors
* [ ] Distributed cross-fitting and native PySpark backend
* [ ] Automated HTML/Markdown diagnostic reporting

---

## License

Provided for educational, research, and portfolio purposes.