"""Online serving: uvicorn churn.api:app --port 8000

Endpoints:
  GET  /health         -> is the service up and the model loaded?
  POST /predict        -> score ONE customer
  POST /predict/batch  -> score many customers in one call
"""
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn.predict import ChurnModel

MODEL_PATH = os.getenv("MODEL_PATH", "models/churn_model.joblib")
THRESHOLD = float(os.getenv("CHURN_THRESHOLD", "0.5"))


class Customer(BaseModel):
    """Input contract: bad requests are rejected BEFORE they reach the model."""
    tenure_months: int = Field(ge=0, le=120)
    monthly_charges: float = Field(ge=0, le=500)
    support_calls: int = Field(ge=0, le=100)
    late_payments: int = Field(ge=0, le=100)
    contract_type: Literal["month-to-month", "one-year", "two-year"]
    payment_method: Literal["card", "bank_transfer", "cash"]


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model ONCE at startup, not on every request (that would be very slow)
    app.state.model = ChurnModel(MODEL_PATH)
    yield


app = FastAPI(title="Churn Prediction API", version="0.1.0", lifespan=lifespan)


def _score(customers: list[Customer]) -> list[Prediction]:
    probs = app.state.model.predict_proba([c.model_dump() for c in customers])
    return [Prediction(churn_probability=round(p, 4), will_churn=p >= THRESHOLD) for p in probs]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    start = time.perf_counter()
    try:
        result = _score([customer])[0]
    except Exception as exc:  # never leak internals to the caller
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
    print(f"predict latency_ms={(time.perf_counter() - start) * 1000:.1f}")
    return result


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest):
    return _score(req.customers)
