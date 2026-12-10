from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
from typing import Any, Literal
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

import src.features  # noqa: F401 - required so joblib resolves build_features
from app.assistant import DEFAULT_SIM_THRESHOLD, HelpCenterRetriever, REFUSAL_TEXT, answer_question
from mlops.monitoring import ServiceMonitor

ETA_MODEL_PATH = Path("models/eta_pipeline.joblib")
CANCEL_MODEL_PATH = Path("models/cancel_pipeline.joblib")
CANCEL_THRESH_PATH = Path("models/cancel_threshold.json")

ETA_VERSION = "eta-v1.0.0"
CANCEL_VERSION = "cancel-v1.0.0"
SUPPORT_VERSION = "support-rag-v1.0.0"

SERVING_FEATURES = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "weather",
    "payment_mode",
    "promo_used",
]

monitor = ServiceMonitor()


class OrderPredictRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    restaurant_id: int = Field(..., ge=1)
    order_ts: str = Field(..., min_length=10)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1)
    prep_time_min: float | None = None
    rider_load: float | None = None
    customer_id: int | None = None
    order_id: int | None = None
    is_value_outlier: int | None = None


class SupportAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


def _load_threshold(path: Path) -> float:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, (int, float)):
        return float(raw)
    for key in ("threshold", "best_threshold", "optimal_threshold"):
        if key in raw:
            return float(raw[key])
    for val in raw.values():
        if isinstance(val, (int, float)):
            return float(val)
    return 0.25


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    app.state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    app.state.cancel_threshold = _load_threshold(CANCEL_THRESH_PATH)
    try:
        app.state.retriever = HelpCenterRetriever(use_cross_encoder=True)
    except Exception:
        app.state.retriever = None
    yield


app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    monitor.record_error()
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Welcome to the Zomato Order Intelligence Platform API", "version": "1.0.0"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info(request: Request) -> dict[str, Any]:
    return {
        "models": {
            "eta": {"name": "eta_pipeline", "version": ETA_VERSION, "features": SERVING_FEATURES},
            "cancel_risk": {
                "name": "cancel_pipeline",
                "version": CANCEL_VERSION,
                "threshold": getattr(request.app.state, "cancel_threshold", None),
                "features": SERVING_FEATURES,
            },
            "support_assistant": {
                "name": "hybrid_reranked_rag",
                "version": SUPPORT_VERSION,
                "similarity_threshold": DEFAULT_SIM_THRESHOLD,
            },
        },
        "monitoring": monitor.snapshot(),
    }


@app.post("/predict/eta")
def predict_eta(payload: OrderPredictRequest, request: Request) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = pd.DataFrame([payload.model_dump()])
    pred = float(request.app.state.eta_pipeline.predict(df)[0])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    monitor.record_prediction(
        endpoint="/predict/eta",
        model_version=ETA_VERSION,
        prediction=round(pred, 4),
        confidence=1.0,
        latency_ms=latency_ms,
    )
    return {"eta_minutes": pred, "model_version": ETA_VERSION}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(payload: OrderPredictRequest, request: Request) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = pd.DataFrame([payload.model_dump()])
    prob = float(request.app.state.cancel_pipeline.predict_proba(df)[0, 1])
    thresh = float(request.app.state.cancel_threshold)
    flag = int(prob >= thresh)
    confidence = float(max(prob, 1.0 - prob))
    latency_ms = (time.perf_counter() - t0) * 1000.0
    monitor.record_prediction(
        endpoint="/predict/cancel-risk",
        model_version=CANCEL_VERSION,
        prediction=flag,
        confidence=confidence,
        latency_ms=latency_ms,
        cancel_flag=flag,
    )
    return {
        "cancel_probability": prob,
        "flag": flag,
        "threshold": thresh,
        "model_version": CANCEL_VERSION,
    }


@app.post("/support/ask")
def support_ask(payload: SupportAskRequest, request: Request) -> dict[str, Any]:
    t0 = time.perf_counter()
    retriever = getattr(request.app.state, "retriever", None)
    if retriever is None:
        res = {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "guardrail": {"input_harm": "allowed", "injection_blocked": False, "threshold_refused": True},
        }
    else:
        res = answer_question(payload.question, retriever, sim_threshold=DEFAULT_SIM_THRESHOLD, strategy="reranked")

    latency_ms = (time.perf_counter() - t0) * 1000.0
    monitor.record_prediction(
        endpoint="/support/ask",
        model_version=SUPPORT_VERSION,
        prediction="refused" if res["refused"] else "answered",
        confidence=float(res.get("top_dense_sim", 0.0)),
        latency_ms=latency_ms,
    )
    return {
        "answer": res["answer"],
        "refused": bool(res["refused"]),
        "sources": res["sources"],
        "guardrail": res["guardrail"],
    }