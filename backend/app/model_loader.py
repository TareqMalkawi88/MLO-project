from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "ml" / "artifacts" / "model.joblib"


def load_model():
    """Load and validate the trained ML model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    required_methods = ["predict", "predict_proba"]

    for method in required_methods:
        if not callable(getattr(model, method, None)):
            raise TypeError(
                f"Loaded model does not support {method}()"
            )

    return model
