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

    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Model does not support probability predictions")

    # Convert request into an ordered DataFrame
    input_data = pd.DataFrame(
        [request.model_dump()],
        columns=FEATURES
    )

    # Generate prediction
    prediction = int(model.predict(input_data)[0])

    # Generate class probabilities
    raw_probabilities = model.predict_proba(input_data)[0]

    probabilities = {
        CLASS_NAMES[int(class_id)]: float(probability)
        for class_id, probability in zip(model.classes_, raw_probabilities)
    }

    return PredictionResponse(
        prediction=prediction,
        class_name=CLASS_NAMES[prediction],
        probabilities=probabilities,
    )
