
import pandas as pd

from app.schemas import PredictionRequest, PredictionResponse


FEATURES = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "mean_smoothness",
    "mean_compactness",
    "mean_concavity",
    "mean_concave_points",
    "mean_symmetry",
    "mean_fractal_dimension",
]

CLASS_NAMES = {
    0: "malignant",
    1: "benign",
}


def predict(model, request: PredictionRequest) -> PredictionResponse:
    """Generate a prediction using the trained ML pipeline."""

    if not callable(getattr(model, "predict", None)):
        raise RuntimeError("Model does not support predictions")

    if not callable(getattr(model, "predict_proba", None)):
        raise RuntimeError("Model does not support probability predictions")

    input_data = pd.DataFrame(
        [request.model_dump()],
        columns=FEATURES
    )

    prediction = int(model.predict(input_data)[0])

    raw_probabilities = model.predict_proba(input_data)[0]
    model_classes = model.classes_

    if len(model_classes) != len(raw_probabilities):
        raise RuntimeError("Mismatch between model classes and probabilities")

    if prediction not in CLASS_NAMES:
        raise RuntimeError(f"Unknown prediction class: {prediction}")

    if any(int(class_id) not in CLASS_NAMES for class_id in model_classes):
        raise RuntimeError("Model contains unknown classes")

    probabilities = {
        CLASS_NAMES[int(class_id)]: float(probability)
        for class_id, probability in zip(model_classes, raw_probabilities)
    }

    return PredictionResponse(
        prediction=prediction,
        class_name=CLASS_NAMES[prediction],
        probabilities=probabilities,
    )
