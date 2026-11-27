# Credit Risk & Loan Approval Prediction (ML + Interpretability)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E.svg)](https://scikit-learn.org/)

An interpretable **Credit Risk & Loan Underwriting ML** framework built to predict personal loan approval outcomes while maintaining policy transparency through **Partial Dependence Plots (PDPs)** and structured risk-driver analysis.

---

## Modeling & Interpretability Workflow

```mermaid
flowchart LR
    Raw["Loan Applications (data/loan_applications.csv)"] --> Clean["Data Validation & Imputation"]
    Clean --> EDA["Risk-Factor EDA (Credit Score, DTI, Defaults)"]
    EDA --> Prep["ColumnTransformer (StandardScaler + OneHotEncoder)"]
    Prep --> CV["Stratified Split + GridSearchCV"]
    CV --> Models["Model Benchmark (KNN vs Decision Tree vs Random Forest)"]
    Models --> Eval["Holdout Evaluation (Accuracy, Precision, Recall, F1)"]
    Eval --> PDP["Explainability & Policy Alignment (Partial Dependence Plots)"]
    PDP --> Report["Executive Report (reports/model_interpretability.pdf)"]
```

---

## Benchmark Results (5,000-Sample Holdout Test Set)

| Model | Accuracy | Approved (Class 1) Precision | Approved (Class 1) Recall | Approved (Class 1) F1 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **K-Nearest Neighbors (KNN)** | 96.0% | 0.97 | 0.87 | 0.92 | 0.95 |
| **Decision Tree** | 99.0% | 0.98 | 0.96 | 0.97 | 0.98 |
| **Random Forest (Selected)** | **99.0%** | **0.98** | **0.97** | **0.98** | **0.99** |

### Key Risk & Interpretability Findings
- **Credit Score** is the strongest positive driver of approval probability across all applicant segments.
- **Debt-to-Income (DTI) Ratio** exhibits a sharp non-linear drop-off in approval likelihood beyond prudent underwriting thresholds.
- **Prior Default History** acts as a primary disqualifying risk signal.
- **Partial Dependence Plots** (detailed in [`reports/model_interpretability.pdf`](reports/model_interpretability.pdf)) verify monotonic, policy-aligned model behavior suitable for regulated financial underwriting review.

---

## Project Structure

```text
credit-risk-loan-approval-ml/
├── data/
│   └── loan_applications.csv         # Historical personal loan application dataset
├── notebooks/
│   └── credit_risk_modeling.ipynb    # End-to-end EDA, GridSearchCV, evaluation & PDPs
├── reports/
│   └── model_interpretability.pdf    # Interpretability & underwriting insights report
├── requirements.txt                  # Reproducible Python dependencies
├── .gitignore
├── LICENSE                           # MIT License
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/mirzahammad1/credit-risk-loan-approval-ml.git
cd credit-risk-loan-approval-ml

python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook notebooks/credit_risk_modeling.ipynb
```

---

## License

This project is licensed under the [MIT License](LICENSE).
