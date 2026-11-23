"""Data loading, cleaning and splitting for the Breast Cancer model."""
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TARGET = "target"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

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

CLASS_NAMES = {0: "malignant", 1: "benign"}


def load_raw() -> pd.DataFrame:
    """Load the dataset bundled with scikit-learn (no download needed)."""
    return load_breast_cancer(as_frame=True).frame.copy()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to snake_case, keep selected features, drop bad rows."""
    df = df.copy()
    df.columns = [c.replace(" ", "_") for c in df.columns]
    df = df[FEATURES + [TARGET]]
    df = df.drop_duplicates()
    df = df.dropna()
    return df.reset_index(drop=True)


def load_clean_data() -> pd.DataFrame:
    return clean(load_raw())


def get_splits(test_size: float = 0.2, random_state: int = RANDOM_STATE):
    """Stratified train/test split. Same arguments always give the same split."""
    df = load_clean_data()
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def build_feature_schema(X_train: pd.DataFrame) -> dict:
    """Describe the model inputs/outputs so the API can validate requests."""
    return {
        "features": [
            {
                "name": col,
                "type": "float",
                "min": round(float(X_train[col].min()), 6),
                "max": round(float(X_train[col].max()), 6),
                "mean": round(float(X_train[col].mean()), 6),
            }
            for col in FEATURES
        ],
        "target": {
            "name": TARGET,
            "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        },
    }


def save_schema(schema: dict, path: Path = ARTIFACTS_DIR / "feature_schema.json"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2))


if __name__ == "__main__":
    df = load_clean_data()
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(DATA_DIR / "breast_cancer_clean.csv", index=False)
    print(df.shape)
    print(df[TARGET].value_counts())
    print("Missing values:", int(df.isna().sum().sum()))
