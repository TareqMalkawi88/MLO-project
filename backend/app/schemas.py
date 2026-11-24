
from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """Input features required by the ML model."""

    model_config = ConfigDict(extra="forbid")

    mean_radius: float = Field(strict=True, allow_inf_nan=False)
    mean_texture: float = Field(strict=True, allow_inf_nan=False)
    mean_perimeter: float = Field(strict=True, allow_inf_nan=False)
    mean_area: float = Field(strict=True, allow_inf_nan=False)
    mean_smoothness: float = Field(strict=True, allow_inf_nan=False)
    mean_compactness: float = Field(strict=True, allow_inf_nan=False)
    mean_concavity: float = Field(strict=True, allow_inf_nan=False)
    mean_concave_points: float = Field(strict=True, allow_inf_nan=False)
    mean_symmetry: float = Field(strict=True, allow_inf_nan=False)
    mean_fractal_dimension: float = Field(strict=True, allow_inf_nan=False)


class PredictionResponse(BaseModel):
    """Structured prediction response."""

    prediction: int
    class_name: str
    probabilities: dict[str, float]
