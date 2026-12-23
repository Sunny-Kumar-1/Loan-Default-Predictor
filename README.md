# Loan Default Predictor

End-to-end credit risk modeling project for the **Kaggle Home Credit Default Risk** competition — combining multi-table feature aggregation, class-imbalance handling, model comparison, and explainability.

> **Verified Kaggle Result:** Competition notebook [`house loan`](https://www.kaggle.com/code/sunnykumar001/house-loan) · **Private Score: `0.74023` (V7)** · `Apache 2.0`

## Overview

Predicting whether a loan applicant will default (`TARGET`) is a classic imbalanced tabular problem (~92:8 class split). Rather than modeling only the main application file, this repository documents the full journey from single-table EDA through multi-table aggregation, scikit-learn preprocessing pipelines, imbalance-aware training, evaluation, and deployment design.

## Process & Pipeline

```mermaid
flowchart LR
    A[8 Raw Kaggle CSVs] --> B[Main-Table EDA]
    B --> C[Aggregate on SK_ID_CURR]
    C --> D[Pipeline + ColumnTransformer]
    D --> E[Imbalance Handling]
    E --> F[Baseline -> XGBoost / Ensemble]
    F --> G[Eval & SHAP Analysis]
    G --> H[Joblib -> API / UI]
```

1. **Data Setup** — Pull Home Credit CSVs (`application_train/test`, `bureau`, `bureau_balance`, `previous_application`, `POS_CASH_balance`, `credit_card_balance`, `installments_payments`) inside a Kaggle Notebook environment.
2. **Main-Table EDA** — Verify the ~92:8 `TARGET` imbalance, missing-value patterns, numeric vs. categorical splits, and feature correlations.
3. **Multi-Table Aggregation** — Group auxiliary tables by `SK_ID_CURR` (`mean`, `sum`, `count`, `min`, `max`) and merge into one modeling-ready row per applicant.
4. **Preprocessing Pipeline** — Use `Pipeline` + `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`).
5. **Class Imbalance Strategy** — Prioritize `scale_pos_weight` (XGBoost/LightGBM) and `class_weight='balanced'` before oversampling; evaluate on **ROC-AUC** and **PR-AUC** instead of raw accuracy.
6. **Model Progression** — Logistic Regression baseline -> Random Forest -> gradient boosting (`XGBoost` / `LightGBM`), optional PCA experiment, and Voting/Stacking ensemble.
7. **Tuning & Explainability** — `RandomizedSearchCV`, ROC curve, confusion matrix, precision/recall/F1, and SHAP summary plots.
8. **Deployment Plan** — Persist the combined preprocessor + model with `joblib` for FastAPI inference and a Streamlit UI.

## Repository Structure

```text
Loan-Default-Predictor/
├── notebook.ipynb      # Primary modeling notebook (linked with Kaggle V7)
├── test.ipynb          # Experimental / validation notebook
├── y.ipynb             # Auxiliary notebook
├── step.md             # Detailed 8-step engineering roadmap & notes
├── requirement.txt     # Core Python dependencies
├── s.csv               # Sample / submission CSV
├── home_credit.png     # Project visual
├── image.png / image-1.png
├── LICENSE
└── README.md
```

## Tech Stack

`Python` · `Pandas` · `Scikit-Learn` · `XGBoost` · `Joblib` · `Streamlit` · `Jupyter Notebook` · `Kaggle`

## Getting Started

```bash
git clone https://github.com/Sunny-Kumar-1/Loan-Default-Predictor.git
cd Loan-Default-Predictor
pip install -r requirement.txt
jupyter notebook notebook.ipynb
```

> Full dataset download (requires Kaggle CLI credentials):
> `kaggle competitions download -c home-credit-default-risk`

## Results

| Artifact | Score / Metric | Notes |
| :--- | :--- | :--- |
| [Kaggle Notebook (`house loan`)](https://www.kaggle.com/code/sunnykumar001/house-loan) | **Private Score: `0.74023`** | Version 7 of 7 · Python · Runtime `11m 6s` |

---
<sub>Built by [Sunny Kumar](https://github.com/Sunny-Kumar-1) · Portfolio: [sunny-kumar-1.github.io](https://sunny-kumar-1.github.io)</sub>
