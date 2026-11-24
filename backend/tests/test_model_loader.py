
import pytest
from app import model_loader


class ValidModel:
    def predict(self, data):
        pass

    def predict_proba(self, data):
        pass


class ModelWithoutPredict:
    def predict_proba(self, data):
        pass


class ModelWithoutProbability:
    def predict(self, data):
        pass


@pytest.fixture
def fake_model_file(tmp_path, monkeypatch):
    # Create a real temporary file
    path = tmp_path / "fake_model.joblib"
    path.touch()

    # Point MODEL_PATH to the temporary file
    monkeypatch.setattr(model_loader, "MODEL_PATH", path)

    return path


def test_load_valid_model(fake_model_file, monkeypatch):
    expected_model = ValidModel()

    monkeypatch.setattr(
        model_loader.joblib,
        "load",
        lambda path: expected_model,
    )

    model = model_loader.load_model()

    assert model is expected_model


def test_missing_model_file(tmp_path, monkeypatch):
    missing_path = tmp_path / "missing_model.joblib"

    monkeypatch.setattr(
        model_loader,
        "MODEL_PATH",
        missing_path,
    )

    with pytest.raises(FileNotFoundError):
        model_loader.load_model()


def test_model_without_predict(fake_model_file, monkeypatch):
    monkeypatch.setattr(
        model_loader.joblib,
        "load",
        lambda path: ModelWithoutPredict(),
    )

    with pytest.raises(TypeError, match="predict"):
        model_loader.load_model()


def test_model_without_predict_proba(fake_model_file, monkeypatch):
    monkeypatch.setattr(
        model_loader.joblib,
        "load",
        lambda path: ModelWithoutProbability(),
    )

    with pytest.raises(TypeError, match="predict_proba"):
        model_loader.load_model()
