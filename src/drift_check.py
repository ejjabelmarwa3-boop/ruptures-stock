"""Evidently : compare les features de production à celles d'entraînement.

Écrit metrics/drift.json (lu par le DAG), metrics/drift_report.html et MySQL.
"""
import json

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sqlalchemy import text

from src import db
from src.config import FEATURES_PATH, PARAMS, ROOT

COLUMNS = ["sales_6h", "sales_24h", "sales_48h", "cover_h", "stock", "incoming_qty", "promo"]
P = PARAMS["drift"]


def drift_share(reference: pd.DataFrame, current: pd.DataFrame, html=None) -> float:
    result = Report([DataDriftPreset()]).run(current_data=current[COLUMNS].astype(float),
                                             reference_data=reference[COLUMNS].astype(float))
    if html:
        result.save_html(str(html))
    for metric in result.dict()["metrics"]:
        if metric["metric_name"].startswith("DriftedColumnsCount"):
            return float(metric["value"]["share"])
    raise RuntimeError("Résultat Evidently inattendu")


def main():
    engine = db.engine()
    query = text(f"SELECT {', '.join(COLUMNS)} FROM predictions WHERE stock > 0 AND sim_hour > "
                 "(SELECT MAX(sim_hour) FROM predictions) - :window")
    with engine.connect() as conn:
        current = pd.read_sql(query, conn, params={"window": P["window_hours"]})

    out = ROOT / "metrics"
    out.mkdir(exist_ok=True)
    if len(current) < P["min_rows"]:
        result = {"alert": False, "reason": f"pas assez de données ({len(current)})"}
    else:
        share = drift_share(pd.read_parquet(FEATURES_PATH), current, out / "drift_report.html")
        result = {"alert": share >= P["max_drifted_share"], "drifted_share": round(share, 3)}
        with engine.begin() as conn:
            conn.execute(db.drift_history.insert(),
                         {"drifted_share": share, "alert": int(result["alert"])})
    (out / "drift.json").write_text(json.dumps(result))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
