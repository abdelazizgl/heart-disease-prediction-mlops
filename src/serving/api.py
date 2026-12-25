"""
FastAPI Model Serving API with Prometheus Metrics.

Exposes:
  POST /predict  — run inference
  GET  /health   — health check
  GET  /metrics  — Prometheus metrics (for Grafana)
  GET  /docs     — Swagger UI

Run with:
    uvicorn src.serving.api:app --reload --port 8000
"""

import time
import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Prometheus Metrics ───────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "heart_disease_api_requests_total",
    "Total number of prediction requests",
    ["method", "endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "heart_disease_api_latency_seconds",
    "Request latency in seconds",
    ["endpoint"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
)
PREDICTION_COUNTER = Counter(
    "heart_disease_predictions_total",
    "Total predictions by class",
    ["predicted_class"]
)
MODEL_CONFIDENCE = Histogram(
    "heart_disease_model_confidence",
    "Model prediction confidence distribution",
    buckets=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
)
ACTIVE_REQUESTS = Gauge(
    "heart_disease_active_requests",
    "Number of requests currently being processed"
)

# ─── App Setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Heart Disease Prediction API",
    description="Binary classification: heart disease prediction",
    version="1.0.0",
)

# Load model and scaler at startup
MODEL = None
SCALER = None


@app.on_event("startup")
def load_artifacts():
    """Load trained model and scaler from disk."""
    global MODEL, SCALER
    try:
        MODEL = joblib.load("models/best_model.joblib")
        SCALER = joblib.load("models/scaler.joblib")
        logger.info("Model and scaler loaded successfully.")
    except FileNotFoundError as e:
        logger.warning(f"Could not load model: {e}. Run the pipeline first.")


# ─── Request / Response Schemas ───────────────────────────────────────────────
class PatientFeatures(BaseModel):
    """Input features for heart disease prediction."""
    age: float = Field(..., ge=1, le=120, description="Patient age in years", example=55)
    sex: int = Field(..., ge=0, le=1, description="Sex: 0=female, 1=male", example=1)
    cp: int = Field(..., ge=0, le=3, description="Chest pain type (0-3)", example=1)
    trestbps: float = Field(..., ge=50, le=250, description="Resting blood pressure (mmHg)", example=130)
    chol: float = Field(..., ge=100, le=600, description="Serum cholesterol (mg/dl)", example=250)
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl", example=0)
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG results (0-2)", example=0)
    thalach: float = Field(..., ge=60, le=250, description="Maximum heart rate achieved", example=150)
    exang: int = Field(..., ge=0, le=1, description="Exercise induced angina (0/1)", example=0)
    oldpeak: float = Field(..., ge=0, le=10, description="ST depression induced by exercise", example=1.5)
    slope: int = Field(..., ge=0, le=2, description="Slope of peak exercise ST segment", example=1)
    ca: int = Field(..., ge=0, le=4, description="Number of major vessels (0-4)", example=0)
    thal: int = Field(..., ge=0, le=3, description="Thalassemia type (0-3)", example=2)


class PredictionResponse(BaseModel):
    """Prediction output with confidence scores."""
    prediction: int
    prediction_label: str
    confidence: float
    probability_disease: float
    probability_no_disease: float
    model_version: str = "1.0.0"


# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
def health_check():
    """Check API and model health status."""
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "scaler_loaded": SCALER is not None,
    }


@app.get("/metrics", tags=["System"])
def metrics():
    """Expose Prometheus metrics for Grafana scraping."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(patient: PatientFeatures):
    """Run heart disease prediction for a patient.

    Returns binary classification (0=No Disease, 1=Disease) with confidence score.
    """
    if MODEL is None or SCALER is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run: python pipelines/prefect_pipeline.py first."
        )

    ACTIVE_REQUESTS.inc()
    start_time = time.time()

    try:
        # Build feature vector
        input_data = pd.DataFrame([patient.model_dump()])

        # Add engineered features
        input_data["age_risk_group"] = pd.cut(
            input_data["age"], bins=[0, 44, 59, 74, 120], labels=[0, 1, 2, 3]
        ).astype(int)
        input_data["chol_bp_ratio"] = input_data["chol"] / input_data["trestbps"].replace(0, np.nan)
        input_data["chol_bp_ratio"] = input_data["chol_bp_ratio"].fillna(3.0)
        input_data["heart_risk_score"] = (
            (input_data["thalach"] > 150).astype(int)
            + (input_data["exang"] == 1).astype(int)
            + (input_data["oldpeak"] > 2.0).astype(int)
            + (input_data["cp"] == 0).astype(int)
            + (input_data["chol"] > 240).astype(int)
        )
        input_data["max_hr_pct"] = input_data["thalach"] / (220 - input_data["age"])

        # Scale
        scaled = SCALER.transform(input_data)

        # Predict
        prediction = int(MODEL.predict(scaled)[0])
        probabilities = MODEL.predict_proba(scaled)[0]
        confidence = float(max(probabilities))
        prob_disease = float(probabilities[1])
        prob_no_disease = float(probabilities[0])

        # Update metrics
        PREDICTION_COUNTER.labels(predicted_class=str(prediction)).inc()
        MODEL_CONFIDENCE.observe(confidence)
        REQUEST_COUNT.labels(method="POST", endpoint="/predict", status="200").inc()

        label = "Heart Disease Detected" if prediction == 1 else "No Heart Disease"
        logger.info(f"Prediction: {label} | Confidence: {confidence:.3f}")

        return PredictionResponse(
            prediction=prediction,
            prediction_label=label,
            confidence=confidence,
            probability_disease=prob_disease,
            probability_no_disease=prob_no_disease,
        )

    except Exception as e:
        REQUEST_COUNT.labels(method="POST", endpoint="/predict", status="500").inc()
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        latency = time.time() - start_time
        REQUEST_LATENCY.labels(endpoint="/predict").observe(latency)
        ACTIVE_REQUESTS.dec()
