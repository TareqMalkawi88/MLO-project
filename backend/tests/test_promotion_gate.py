
import json

import pytest

from ml.promotion_gate import check_promotion


def test_first_model_becomes_initial_baseline(tmp_path, monkeypatch):
    baseline_file = tmp_path / "production_baseline.json"
    monkeypatch.setattr(
        "ml.promotion_gate.BASELINE_FILE",
        baseline_file,
    )

    result = check_promotion(0.913)

    assert result["status"] == "INITIAL_BASELINE"
    assert result["promoted"] is True
    assert result["previous_f1"] is None
    assert json.loads(baseline_file.read_text())["f1"] == 0.913


def test_better_model_is_promoted(tmp_path, monkeypatch):
    baseline_file = tmp_path / "production_baseline.json"
    baseline_file.write_text(json.dumps({"f1": 0.913}))
    monkeypatch.setattr(
        "ml.promotion_gate.BASELINE_FILE",
        baseline_file,
    )

    result = check_promotion(0.95)

    assert result["status"] == "PROMOTED"
    assert result["promoted"] is True
    assert result["previous_f1"] == 0.913
    assert json.loads(baseline_file.read_text())["f1"] == 0.95


@pytest.mark.parametrize("candidate_f1", [0.90, 0.913])
def test_weaker_or_equal_model_is_rejected(
    tmp_path, monkeypatch, candidate_f1
):
    baseline_file = tmp_path / "production_baseline.json"
    baseline_file.write_text(json.dumps({"f1": 0.913}))
    monkeypatch.setattr(
        "ml.promotion_gate.BASELINE_FILE",
        baseline_file,
    )

    result = check_promotion(candidate_f1)

    assert result["status"] == "REJECTED"
    assert result["promoted"] is False
    assert result["previous_f1"] == 0.913
    assert json.loads(baseline_file.read_text())["f1"] == 0.913


@pytest.mark.parametrize("invalid_f1", [-0.1, 1.1])
def test_invalid_f1_is_rejected(tmp_path, monkeypatch, invalid_f1):
    baseline_file = tmp_path / "production_baseline.json"
    monkeypatch.setattr(
        "ml.promotion_gate.BASELINE_FILE",
        baseline_file,
    )

    with pytest.raises(ValueError):
        check_promotion(invalid_f1)

    assert not baseline_file.exists()
