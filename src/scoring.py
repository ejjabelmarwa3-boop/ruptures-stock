"""Traitement d'un micro-batch : historique -> features Spark -> modèle -> MySQL."""
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sqlalchemy import text

from src import db
from src.config import MODEL_NAME
from src.features import FEATURES, add_features

EVENT_COLS = [c.name for c in db.sales_events.columns if c.name != "processed_at"]


class ProductionModel:
    """Recharge le modèle dès que l'alias @production change de version."""

    def __init__(self):
        self.version = self.model = self.threshold = None

    def refresh(self):
        mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, "production")
        if mv.version != self.version:
            self.model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{mv.version}")
            self.threshold = float(mv.tags["threshold"])
            self.version = mv.version
            print(f"Modèle chargé : v{self.version} (seuil {self.threshold:.3f})")
        return self


def process_batch(spark, events: pd.DataFrame, engine, model: ProductionModel):
    if events.empty:
        return 0
    events = events[EVENT_COLS].drop_duplicates(["sim_hour", "store_id", "product_id"], keep="last")
    db.upsert(engine, db.sales_events, events.to_dict("records"))

    query = text(f"SELECT {', '.join(EVENT_COLS)} FROM sales_events "
                 "WHERE sim_hour BETWEEN :lo AND :hi")
    with engine.connect() as conn:
        history = pd.read_sql(query, conn, params={"lo": int(events.sim_hour.min()) - 47,
                                                   "hi": int(events.sim_hour.max())})

    feats = add_features(spark.createDataFrame(history)).toPandas()
    keys = ["sim_hour", "store_id", "product_id"]
    feats = feats.merge(events[keys], on=keys)          # seulement les nouveaux événements

    model.refresh()
    feats["proba"] = model.model.predict_proba(feats[FEATURES])[:, 1]
    feats.loc[feats.stock == 0, "proba"] = 1.0           # déjà en rupture
    feats["alert"] = (feats.proba >= model.threshold).astype(int)
    feats["model_version"] = str(model.version)
    db.upsert(engine, db.predictions,
              feats[keys + FEATURES + ["proba", "alert", "model_version"]].to_dict("records"))
    return len(feats)
