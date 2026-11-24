
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.model_loader import load_model
from app.schemas import PredictionRequest, PredictionResponse
from app.predictor import predict


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model when the API starts."""

    logger.info("Loading ML model...")

    app.state.model = load_model()

    logger.info("ML model loaded successfully!")

    yield

    app.state.model = None
    logger.info("API shutting down...")


app = FastAPI(
    title="Breast Cancer Prediction API",
    description="Machine Learning prediction service using FastAPI",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "message": "Welcome to the ML Prediction API",
        "status": "running",
    }


@app.get("/health")
def health(request: Request):
    model = getattr(request.app.state, "model", None)

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    return {
        "status": "healthy",
        "model_loaded": True,
    }


@app.post("/predict", response_model=PredictionResponse)
def make_prediction(
    data: PredictionRequest,
    request: Request,
):
    model = getattr(request.app.state, "model", None)

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    try:
        return predict(model, data)

    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed",
        )
