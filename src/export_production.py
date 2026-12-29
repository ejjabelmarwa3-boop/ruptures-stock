"""Ajoute les événements de production à data/raw/sales.csv avant réentraînement."""
import pandas as pd

from src import db
from src.config import RAW_CSV
from src.scoring import EVENT_COLS


def merge(history: pd.DataFrame, production: pd.DataFrame) -> pd.DataFrame:
    both = pd.concat([history, production[history.columns]], ignore_index=True)
    keys = ["sim_hour", "store_id", "product_id"]
    return both.drop_duplicates(keys, keep="last").sort_values(keys)


def main():
    with db.engine().connect() as conn:
        production = pd.read_sql(f"SELECT {', '.join(EVENT_COLS)} FROM sales_events", conn)
    history = pd.read_csv(RAW_CSV)
    merged = merge(history, production)
    merged.to_csv(RAW_CSV, index=False)
    print(f"Historique : {len(history)} -> {len(merged)} lignes")


if __name__ == "__main__":
    main()
