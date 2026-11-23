"""Evaluate the saved model on the held-out test set and write a report."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # no display needed (works in CI)
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

from preprocess import ARTIFACTS_DIR, CLASS_NAMES, RANDOM_STATE, get_splits


def evaluate(artifacts_dir: Path = ARTIFACTS_DIR) -> None:
    model = joblib.load(artifacts_dir / "model.joblib")
    info = json.loads((artifacts_dir / "metrics.json").read_text())
    params = info["params"]

    _, X_test, _, y_test = get_splits(
        params.get("test_size", 0.2), params.get("random_state", RANDOM_STATE)
    )
    y_pred = model.predict(X_test)

    names = [CLASS_NAMES[0], CLASS_NAMES[1]]
    report = classification_report(y_test, y_pred, target_names=names)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix - {info['best_model']}")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "confusion_matrix.png", dpi=120)

    fence = "`" * 3
    lines = [
        "# Evaluation Report",
        "",
        f"**Best model:** {info['best_model']}",
        f"**Test samples:** {info['n_test']}",
        "**Positive class:** 1 = benign (0 = malignant)",
        "",
        "## Test metrics",
        "| Metric | Value |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in info["metrics"].items()]
    lines += ["", "## Cross-validation F1 (train set)", "| Model | CV F1 |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in info["cv_f1"].items()]
    lines += [
        "",
        "## Classification report",
        fence,
        report,
        fence,
        "",
        "## Confusion matrix",
        "Rows = true class, columns = predicted class (malignant, benign):",
        fence,
        str(cm),
        fence,
        "",
        "![confusion matrix](confusion_matrix.png)",
        "",
    ]
    (artifacts_dir / "evaluation_report.md").write_text("\n".join(lines))
    print(report)
    print(cm)


if __name__ == "__main__":
    evaluate()
