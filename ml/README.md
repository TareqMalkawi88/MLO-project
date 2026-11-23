# ML component

- Dataset: Breast Cancer Wisconsin (Diagnostic), bundled with scikit-learn (UCI repository). 569 rows, 10 mean-value features used.
- Target: 0 = malignant, 1 = benign.
- Pipeline: StandardScaler + classifier (best of Logistic Regression / Random Forest / Gradient Boosting by 5-fold CV F1).
- Train: python train.py (seed 42, deterministic)
- Evaluate: python evaluate.py
- Outputs: artifacts/model.joblib, metrics.json, feature_schema.json, evaluation_report.md, confusion_matrix.png
- Python 3.12, library versions pinned in requirements.txt.

## Results (test set, 114 samples)
- Best model: logistic_regression (CV F1 = 0.9536)
- accuracy 0.8947, precision 0.9545, recall 0.875, f1 0.913, roc_auc 0.9805
