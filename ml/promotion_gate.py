
"""Decide whether a newly trained model should be promoted."""

import json
from pathlib import Path


BASELINE_FILE = Path(__file__).parent / "artifacts" / "production_baseline.json"


def check_promotion(candidate_f1: float) -> dict:
    """Promote the candidate only if its F1 is better than the current baseline."""

    if not 0 <= candidate_f1 <= 1:
        raise ValueError("F1 score must be between 0 and 1.")

    BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)


    if not BASELINE_FILE.exists():
        result = {
            "status": "INITIAL_BASELINE",
            "promoted": True,
            "previous_f1": None,
            "candidate_f1": candidate_f1,
        }
    else:
        baseline = json.loads(BASELINE_FILE.read_text())
        previous_f1 = baseline["f1"]

        if candidate_f1 > previous_f1:
            result = {
                "status": "PROMOTED",
                "promoted": True,
                "previous_f1": previous_f1,
                "candidate_f1": candidate_f1,
            }
        else:
            result = {
                "status": "REJECTED",
                "promoted": False,
                "previous_f1": previous_f1,
                "candidate_f1": candidate_f1,
            }


    if result["promoted"]:
        BASELINE_FILE.write_text(
            json.dumps({"f1": candidate_f1}, indent=2)
        )

    print(f"Promotion decision: {result['status']}")
    print(f"Candidate F1: {candidate_f1}")
    print(f"Previous F1: {result['previous_f1']}")

    return result
