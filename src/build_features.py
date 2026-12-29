"""Étape batch Spark : data/raw/sales.csv -> data/processed/features.parquet."""
from src.config import FEATURES_PATH, RAW_CSV
from src.features import FEATURES, add_features, add_label, spark_session


def build(raw=RAW_CSV, out=FEATURES_PATH):
    spark = spark_session("build-features")
    df = spark.read.csv(str(raw), header=True, inferSchema=True)
    table = add_label(add_features(df)).select("sim_hour", "store_id", "product_id", *FEATURES, "label")
    pdf = table.toPandas().sort_values(["sim_hour", "store_id", "product_id"]).reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf.to_parquet(out, index=False)
    print(f"{out.name} : {len(pdf)} lignes, {pdf.label.mean():.1%} de ruptures sous 48 h")


if __name__ == "__main__":
    build()
