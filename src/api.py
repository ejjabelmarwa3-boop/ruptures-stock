"""API FastAPI : sert le modèle @production et expose les métriques Prometheus."""
import time

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel
from sqlalchemy import text

from src import db
from src.features import FEATURES
from src.scoring import ProductionModel

REQUESTS = Counter("api_requests", "Requetes recues", ["endpoint", "status"])
LATENCY = Histogram("api_latency_seconds", "Duree des requetes", ["endpoint"])
PREDICTIONS = Counter("api_predictions", "Predictions servies", ["alert"])
VERSION = Gauge("api_model_version", "Version du modele @production")

app = FastAPI(title="API ruptures de stock")
model = ProductionModel()
_state = {"checked": 0.0, "engine": None}


class Features(BaseModel):
    stock: float
    sales_6h: float
    sales_24h: float
    sales_48h: float
    cover_h: float
    margin_h: float
    lead_time_h: float
    incoming_qty: float
    hours_to_delivery: float
    promo: int
    hour_of_day: int
    day_of_week: int


def current_model():
    if model.model is None or time.time() - _state["checked"] > 30:
        try:
            model.refresh()
        except Exception as error:
            if model.model is None:
                raise HTTPException(503, f"Modele indisponible : {error}")
        _state["checked"] = time.time()
        VERSION.set(float(model.version))
    return model


def engine():
    if _state["engine"] is None:
        _state["engine"] = db.engine()
    return _state["engine"]


def score(features: dict) -> dict:
    m = current_model()
    if features["stock"] == 0:
        proba = 1.0
    else:
        proba = float(m.model.predict_proba(pd.DataFrame([features])[FEATURES])[0, 1])
    alert = bool(proba >= m.threshold)
    PREDICTIONS.labels(alert=str(int(alert))).inc()
    return {"risque": round(proba, 4), "alerte": alert, "seuil": round(m.threshold, 4),
            "version_modele": str(m.version)}


@app.middleware("http")
async def measure(request: Request, call_next):
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        endpoint = route.path if route else "inconnu"
        if endpoint != "/metrics":
            REQUESTS.labels(endpoint=endpoint, status=str(status)).inc()
            LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start)


@app.get("/health")
def health():
    return {"statut": "ok", "version_modele": str(current_model().version)}


@app.get("/predict/{magasin}/{produit}")
def predict_latest(magasin: int, produit: int):
    query = text(f"SELECT sim_hour, {', '.join(FEATURES)} FROM predictions "
                 "WHERE store_id=:s AND product_id=:p ORDER BY sim_hour DESC LIMIT 1")
    with engine().connect() as conn:
        row = conn.execute(query, {"s": magasin, "p": produit}).mappings().first()
    if row is None:
        raise HTTPException(404, "Aucune donnee pour ce magasin et ce produit")
    return {"magasin": magasin, "produit": produit, "heure_simulee": row["sim_hour"],
            "stock": row["stock"], **score({c: row[c] for c in FEATURES})}


@app.post("/predict")
def predict(features: Features):
    return score(features.model_dump())


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
