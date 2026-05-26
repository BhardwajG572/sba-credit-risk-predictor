"""
app/main.py
-----------
FastAPI application. Thin layer — all prediction logic in prediction_pipeline.py.

Endpoints:
    GET  /          → info
    GET  /health    → liveness check
    POST /predict   → single loan prediction
    GET  /docs      → Swagger UI (auto-generated)
"""

import logging
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import LoanPredictionRequest, LoanPredictionResponse, HealthResponse
from prediction_pipeline import get_predictor, CreditRiskPredictor
from config import API_VERSION

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("API starting — loading model...")
    get_predictor()
    logger.info("Model ready.")
    yield
    logger.info("API stopped.")


app = FastAPI(
    title="SBA Credit Risk API",
    description=(
        "Predicts SBA loan default risk using XGBoost trained on 870k+ records. "
        "Returns prediction, probability, risk label, and SHAP explanations."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
def root():
    return {
        "message" : "SBA Credit Risk API",
        "docs"    : "/docs",
        "health"  : "/health",
        "predict" : "POST /predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    try:
        get_predictor()
        return HealthResponse(
            status="ok", model_loaded=True,
            message="Model loaded and ready."
        )
    except Exception as e:
        return HealthResponse(
            status="error", model_loaded=False, message=str(e)
        )


@app.post("/predict", response_model=LoanPredictionResponse, tags=["Prediction"])
def predict(
    request   : LoanPredictionRequest,
    predictor : CreditRiskPredictor = Depends(get_predictor),
):
    """
    Predict default risk for a single SBA loan application.
    Returns prediction (0/1), probability, risk label, and SHAP drivers.
    """
    try:
        result = predictor.predict(request.model_dump())
        return LoanPredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
