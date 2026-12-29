"""Features Spark et traitement d'un micro-batch, sans Kafka ni serveur MLflow."""
import numpy as np
import pandas as pd
import pytest

from src import db
from src.features import FEATURES, add_features, add_label, spark_session
from src.generate import make_history
from src.scoring import process_batch


@pytest.fixture(scope="module")
def spark():
    session = spark_session("tests")
    yield session
    session.stop()


@pytest.fixture(scope="module")
def history():
    return make_history(days=6, seed=1, stores=2, products=3)


def test_features_and_label(spark, history):
    out = add_label(add_features(spark.createDataFrame(history))).toPandas()
    row = out.iloc[0]
    past = history[(history.store_id == row.store_id) & (history.product_id == row.product_id)
                   & history.sim_hour.between(row.sim_hour - 23, row.sim_hour)]
    assert row.sales_24h == past.qty_sold.sum()
    assert out.sim_hour.max() <= history.sim_hour.max() - 48
    assert set(out.label) <= {0, 1}


class FakeModel:
    version, threshold = "1", 0.5

    def __init__(self):
        self.model = self

    def refresh(self):
        return self

    def predict_proba(self, X):
        return np.tile([0.1, 0.9], (len(X), 1))


def test_streaming_batch_matches_batch_features(spark, history, tmp_path):
    """Pas de training-serving skew : mêmes valeurs en micro-batches qu'en batch."""
    engine = db.engine(f"sqlite:///{tmp_path}/s.db")
    for _, batch in history.groupby(history.sim_hour // 20):
        process_batch(spark, batch, engine, FakeModel())
    online = pd.read_sql("SELECT * FROM predictions", engine)
    offline = add_features(spark.createDataFrame(history)).toPandas()
    keys = ["sim_hour", "store_id", "product_id"]
    both = online.merge(offline, on=keys, suffixes=("_on", "_off"))
    assert len(online) == len(history) == len(both)
    for col in set(FEATURES) - set(keys):
        np.testing.assert_allclose(both[f"{col}_on"].astype(float), both[f"{col}_off"].astype(float))
