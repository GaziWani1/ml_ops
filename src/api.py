from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# 1. Locate the project and the saved model files.
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Model package not found. Complete Practical 09 first."
    )

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        "Model metadata not found. Complete Practical 09 first."
    )

# 2. Load the trained model package once when the API starts.
bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
feature_columns = bundle["feature_columns"]
target_column = bundle["target_column"]

metadata = json.loads(
    METADATA_PATH.read_text(encoding="utf-8")
)

# 3. Define the structure of an incoming prediction request.
class PredictionRequest(BaseModel):
    features: dict[str, float | None]

# 4. Define the structure of a successful prediction response.
class PredictionResponse(BaseModel):
    predicted_pm25_next_hour: float
    target_column: str
    model_name: str
    station: str
    forecast_horizon: str

# 5. Create the FastAPI application.
app = FastAPI(
    title="Beijing PM2.5 Prediction API",
    description=(
        "Predict PM2.5 one hour ahead using the "
        "Aotizhongxin model package."
    ),
    version="1.0.0",
)

# 6. Home endpoint.
@app.get("/")
def home():
    return {
        "message": "Beijing PM2.5 Prediction API is running",
        "documentation": "/docs",
    }

# 7. Health endpoint.
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": pipeline is not None,
        "station": metadata.get("station", "Aotizhongxin"),
        "target": target_column,
        "number_of_features": len(feature_columns),
    }

# 8. Prediction endpoint.
@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    received_features = request.features

    missing_features = [
        col for col in feature_columns
        if col not in received_features
    ]

    unexpected_features = [
        col for col in received_features
        if col not in feature_columns
    ]

    if missing_features or unexpected_features:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing_features,
                "unexpected_features": unexpected_features,
            },
        )

    # Arrange the values in exactly the training feature order.
    input_row = {
        col: received_features[col]
        for col in feature_columns
    }
    input_df = pd.DataFrame([input_row], columns=feature_columns)

    # Use the already-loaded Pipeline. Do not train again.
    prediction = float(pipeline.predict(input_df)[0])

    return PredictionResponse(
        predicted_pm25_next_hour=prediction,
        target_column=target_column,
        model_name=metadata.get("model_name", "Ridge"),
        station=metadata.get("station", "Aotizhongxin"),
        forecast_horizon="1 hour",
    )
