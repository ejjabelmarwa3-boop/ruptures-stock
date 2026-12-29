"""Écrit l'historique d'entraînement dans data/raw/sales.csv."""
import pandas as pd

from src.config import PARAMS, RAW_CSV
from src.simulator import simulate


def make_history(days: int, seed: int, stores: int, products: int) -> pd.DataFrame:
    hours = simulate(days * 24, seed, stores, products)
    return pd.DataFrame([e for hour in hours for e in hour])


if __name__ == "__main__":
    d = PARAMS["data"]
    df = make_history(d["history_days"], d["seed"], d["stores"], d["products"])
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_CSV, index=False)
    print(f"{RAW_CSV.name} : {len(df)} lignes, {(df.stock == 0).mean():.1%} des heures en rupture")
