"""Réglages communs : paramètres versionnés et variables d'environnement."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())

RAW_CSV = ROOT / "data" / "raw" / "sales.csv"
FEATURES_PATH = ROOT / "data" / "processed" / "features.parquet"
METRICS_PATH = ROOT / "metrics" / "metrics.json"

MODEL_NAME = "stock_rupture"
TOPIC = os.getenv("KAFKA_TOPIC", "sales")
KAFKA = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
DB_URL = os.getenv("DB_URL", "mysql+pymysql://stock:stock@localhost:3306/stock")
