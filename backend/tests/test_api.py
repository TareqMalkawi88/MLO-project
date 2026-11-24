import pytest
import json
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    return {
        "mean_radius": 14.5,
        "mean_texture": 20.2,
        "mean_perimeter": 95.3,
        "mean_area": 650.0,
        "mean_smoothness": 0.1,
        "mean_compactness": 0.12,
        "mean_concavity": 0.08,
        "mean_concave_points": 0.04,
        "mean_symmetry": 0.18,
        "mean_fractal_dimension": 0.06,
    }


# Test 1: Root endpoint
def test_root(client):
    response = client.get("/")
    assert response.status_code == 200


# Test 2: Root response content
def test_root_message(client):
    response = client.get("/")
    assert response.json()["status"] == "running"


# Test 3: Health endpoint
def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200


# Test 4: Model is loaded
def test_model_loaded(client):
    response = client.get("/health")
    assert response.json()["model_loaded"] is True


# Test 5: Successful prediction
def test_predict_success(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200


# Test 6: Prediction response structure
def test_prediction_response_structure(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    data = response.json()

    assert "prediction" in data
    assert "class_name" in data
    assert "probabilities" in data


# Test 7: Prediction class is valid
def test_prediction_class(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    data = response.json()

    assert data["prediction"] in [0, 1]
    assert data["class_name"] in ["malignant", "benign"]


# Test 8: Probability keys
def test_probability_keys(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    probabilities = response.json()["probabilities"]

    assert set(probabilities.keys()) == {"malignant", "benign"}


# Test 9: Probabilities sum to one
def test_probability_sum(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    probabilities = response.json()["probabilities"]

    assert sum(probabilities.values()) == pytest.approx(1.0)


# Test 10: Missing feature
def test_missing_feature(client, valid_payload):
    valid_payload.pop("mean_radius")

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 422


# Test 11: Extra feature
def test_extra_feature(client, valid_payload):
    valid_payload["unknown_feature"] = 10.0

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 422


# Test 12: Invalid data type
def test_invalid_data_type(client, valid_payload):
    valid_payload["mean_radius"] = "invalid"

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 422


# Test 13: Health check when model is not loaded
def test_health_model_not_loaded(client):
    original_model = app.state.model

    try:
        app.state.model = None
        response = client.get("/health")

        assert response.status_code == 503
        assert response.json()["detail"] == "Model is not loaded"
    finally:
        app.state.model = original_model


# Test 14: Prediction when model is not loaded
def test_predict_model_not_loaded(client, valid_payload):
    original_model = app.state.model

    try:
        app.state.model = None
        response = client.post("/predict", json=valid_payload)

        assert response.status_code == 503
        assert response.json()["detail"] == "Model is not loaded"
    finally:
        app.state.model = original_model


# Test 15: Prediction failure
def test_prediction_failure(client, valid_payload, monkeypatch):
    def mock_predict(model, data):
        raise RuntimeError("Simulated prediction error")

    monkeypatch.setattr("app.main.predict", mock_predict)

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction failed"



# Test 16: Reject non-finite values
@pytest.mark.parametrize(
    "invalid_value",
    ["NaN", "Infinity", "-Infinity"]
)
def test_reject_non_finite_values(client, valid_payload, invalid_value):
    valid_payload["mean_radius"] = invalid_value

    response = client.post(
        "/predict",
        content=json.dumps(valid_payload),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422

