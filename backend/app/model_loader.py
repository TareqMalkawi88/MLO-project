from pathlib import Path
import joblib

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Trained model path
MODEL_PATH = BASE_DIR / "ml" / "artifacts" / "model.joblib"

def load_model():
    """Load the trained ML model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "predict"):
        raise TypeError("Loaded object is not a valid ML model")

    return model
