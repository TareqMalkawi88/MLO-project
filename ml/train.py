"""Train candidate models, pick the best, save artifacts."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocess import (
    ARTIFACTS_DIR,
    RANDOM_STATE,
    build_feature_schema,
    get_splits,
    save_schema,
)


def build_candidates(random_state: int, n_estimators: int) -> dict:
    """Each candidate is a full Pipeline: preprocessing + model."""
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(
                n_estimators=n_estimators, random_state=random_state)),
        ]),
        "gradient_boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingClassifier(random_state=random_state)),
        ]),
    }


def compute_metrics(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
    }


def run_training(random_state=RANDOM_STATE, test_size=0.2,
                 cv_folds=5, n_estimators=100) -> dict:
    """Core training logic. Returns everything (Person 4 wraps this with MLflow)."""
    X_train, X_test, y_train, y_test = get_splits(test_size, random_state)
    candidates = build_candidates(random_state, n_estimators)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    cv_scores = {}
    for name, pipe in candidates.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        cv_scores[name] = round(float(np.mean(scores)), 4)
        print(f"{name}: CV F1 = {cv_scores[name]}")

    best_name = max(cv_scores, key=cv_scores.get)
    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)
    test_metrics = compute_metrics(best_model, X_test, y_test)

    return {
        "model": best_model,
        "best_model": best_name,
        "cv_f1": cv_scores,
        "metrics": test_metrics,
        "params": {
            "random_state": random_state,
            "test_size": test_size,
            "cv_folds": cv_folds,
            "n_estimators": n_estimators,
        },
        "X_train": X_train,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def save_artifacts(result: dict, out_dir: Path = ARTIFACTS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["model"], out_dir / "model.joblib")
    save_schema(build_feature_schema(result["X_train"]), out_dir / "feature_schema.json")
    metrics_doc = {
        "best_model": result["best_model"],
        "metrics": result["metrics"],
        "cv_f1": result["cv_f1"],
        "params": result["params"],
        "n_train": result["n_train"],
        "n_test": result["n_test"],
        "sklearn_version": sklearn.__version__,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics_doc, indent=2))


def parse_args():
    p = argparse.ArgumentParser(description="Train the breast cancer classifier")
    p.add_argument("--random-state", type=int, default=RANDOM_STATE)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--n-estimators", type=int, default=100)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_training(args.random_state, args.test_size,
                          args.cv_folds, args.n_estimators)
    save_artifacts(result)
    print(f"\nBest model: {result['best_model']}")
    print("Test metrics:", result["metrics"])
