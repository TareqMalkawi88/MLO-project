
# ML Prediction API

## Overview

A REST API built with FastAPI to serve a trained
Machine Learning model for Breast Cancer Classification.

The API loads the trained Scikit-learn Pipeline
and provides prediction results through HTTP requests.

## Technologies

- Python 3.11
- FastAPI
- Uvicorn
- Scikit-learn
- Pandas
- NumPy
- Pydantic
- Pytest

## Project Structure

backend/
├── app/
│   ├── main.py
│   ├── model_loader.py
│   ├── predictor.py
│   └── schemas.py
├── tests/
│   └── test_api.py
├── requirements.txt
└── README.md

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Model Requirement

The trained model must exist at:

../ml/artifacts/model.joblib

The model is loaded automatically when the API starts.

## Run the API

From the backend directory:

```bash
uvicorn app.main:app --reload --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | API information |
| GET | /health | Health check |
| POST | /predict | Generate prediction |

## Prediction Request

POST /predict

Example:

```json
{
  "mean_radius": 14.5,
  "mean_texture": 20.2,
  "mean_perimeter": 95.3,
  "mean_area": 650.0,
  "mean_smoothness": 0.1,
  "mean_compactness": 0.12,
  "mean_concavity": 0.08,
  "mean_concave_points": 0.04,
  "mean_symmetry": 0.18,
  "mean_fractal_dimension": 0.06
}
```

## Prediction Response

The API returns:

- prediction: 0 or 1
- class_name: malignant or benign
- probabilities: probabilities for both classes

## Run Tests

From the backend directory:

```bash
python -m pytest -v
```

## Test Results

12 automated tests covering:

- API endpoints
- Model loading
- Successful predictions
- Response validation
- Invalid and missing inputs
- Probability validation

## Important Note

This project is intended for educational
and machine learning engineering purposes only.

It is not intended for medical diagnosis.
