"""Tables MySQL (SQLite dans les tests) et écritures idempotentes."""
from sqlalchemy import (Column, DateTime, Float, Integer, MetaData, String, Table,
                        create_engine, func, text)

from src.config import DB_URL
from src.features import FEATURES

meta = MetaData()


def _key():
    return [Column(n, Integer, primary_key=True, autoincrement=False)
            for n in ("sim_hour", "store_id", "product_id")]


sales_events = Table(
    "sales_events", meta, *_key(),
    Column("ts", String(32)), Column("qty_sold", Integer), Column("stock", Integer),
    Column("lead_time_h", Integer), Column("incoming_qty", Integer),
    Column("hours_to_delivery", Integer), Column("promo", Integer),
    Column("processed_at", DateTime, server_default=func.now()))

predictions = Table(
    "predictions", meta, *_key(),
    *[Column(n, Float) for n in FEATURES],
    Column("proba", Float), Column("alert", Integer), Column("model_version", String(16)),
    Column("processed_at", DateTime, server_default=func.now()))

drift_history = Table(
    "drift_history", meta, Column("id", Integer, primary_key=True),
    Column("checked_at", DateTime, server_default=func.now()),
    Column("drifted_share", Float), Column("alert", Integer))


def engine(url: str = DB_URL):
    eng = create_engine(url, pool_pre_ping=True)
    meta.create_all(eng)
    return eng


def upsert(eng, table: Table, rows: list[dict]):
    """Supprime puis réinsère : rejouer un micro-batch ne crée pas de doublons."""
    if not rows:
        return
    delete = text(f"DELETE FROM {table.name} WHERE sim_hour=:sim_hour "
                  "AND store_id=:store_id AND product_id=:product_id")
    with eng.begin() as conn:
        conn.execute(delete, [{k: r[k] for k in ("sim_hour", "store_id", "product_id")} for r in rows])
        conn.execute(table.insert(), rows)
