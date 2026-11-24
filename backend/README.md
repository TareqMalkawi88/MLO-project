# ML Prediction API

## Overview

A REST API built with FastAPI to serve a trained Machine Learning model for Breast Cancer Classification.

The API loads the trained Scikit-learn Pipeline and provides prediction results through HTTP requests.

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

```text
MLO-project/
├── ml/
│   └── artifacts/
│       └── model.joblib
│
└── backend/
    ├── app/
    │   ├── __init__.py
    │   ├── main.py
    │   ├── model_loader.py
    │   ├── predictor.py
    │   └── schemas.py
    │
    ├── tests/
    │   ├── test_api.py
    │   └── test_model_loader.py
    │
    ├── requirements.txt
    └── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/TareqMalkawi88/MLO-project.git
cd MLO-project
```

### 2. Navigate to the Backend Directory

```bash
cd backend
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Model Requirement

The trained model must exist at the following location:

```text
ml/artifacts/model.joblib
```

The model is a trained Scikit-learn Pipeline.

It is loaded automatically when the API starts.

Make sure the model artifact is available before starting the backend.

## Run the API

From the `backend` directory, run:

```bash
uvicorn app.main:app --reload --port 8000
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### API Documentation

FastAPI provides interactive API documentation through Swagger UI:

```text
