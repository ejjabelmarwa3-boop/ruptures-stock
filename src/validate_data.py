"""Contrat de données Pandera : le pipeline s'arrête si les ventes sont invalides."""
import pandas as pd
import pandera.pandas as pa

from src.config import RAW_CSV

non_negative = pa.Check.ge(0)

schema = pa.DataFrameSchema(
    {
        "sim_hour": pa.Column(int, non_negative),
        "ts": pa.Column(str),
        "store_id": pa.Column(int, pa.Check.ge(1)),
        "product_id": pa.Column(int, pa.Check.ge(1)),
        "qty_sold": pa.Column(int, non_negative),
        "stock": pa.Column(int, non_negative),
        "lead_time_h": pa.Column(int, pa.Check.in_range(1, 168)),
        "incoming_qty": pa.Column(int, non_negative),
        "hours_to_delivery": pa.Column(int, pa.Check.ge(-1)),
        "promo": pa.Column(int, pa.Check.isin([0, 1])),
    },
    strict=True,
    unique=["sim_hour", "store_id", "product_id"],
)


def validate(path=RAW_CSV) -> pd.DataFrame:
    df = schema.validate(pd.read_csv(path), lazy=True)
    print(f"Validation OK : {len(df)} lignes")
    return df


if __name__ == "__main__":
    validate()
    (RAW_CSV.parents[1] / "validated.flag").write_text("ok")
