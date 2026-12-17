# Supervised Prediction Comparison (Week 3)

## Overview
This folder contains:
1. `walkthrough_repro.py` – Reproduction of the Sheet 3 walkthrough using its supplied inputs.
2. `regression_comparison.py` – Compares `DummyRegressor`, `LinearRegression`, and a degree-2 `PolynomialFeatures` pipeline on a synthetic numeric dataset.
3. `classification_comparison.py` – Compares `LogisticRegression`, `KNeighborsClassifier`, and `SVC` (all wrapped in `StandardScaler` pipelines) on the built-in scikit-learn Wine dataset.

## Dependencies & How to Run
- **Python:** 3.10+
- **Libraries:** `numpy`, `scikit-learn`

Install dependencies:
```bash
pip install numpy scikit-learn
