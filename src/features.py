"""Features Spark, partagées entre l'entraînement ET le streaming.

Une seule fonction pour les deux : pas de training-serving skew.
"""
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

FEATURES = [
    "stock", "sales_6h", "sales_24h", "sales_48h", "cover_h", "margin_h", "lead_time_h",
    "incoming_qty", "hours_to_delivery", "promo", "hour_of_day", "day_of_week",
]
HORIZON_H = 48


def spark_session(app: str, extra: dict | None = None) -> SparkSession:
    builder = (SparkSession.builder.appName(app)
               .config("spark.sql.shuffle.partitions", "4")
               .config("spark.hadoop.fs.defaultFS", "file:///")
               .config("spark.driver.memory", "2g")
               .config("spark.ui.showConsoleProgress", "false"))
    for key, value in (extra or {}).items():
        builder = builder.config(key, value)
    return builder.getOrCreate()


def add_features(df: DataFrame) -> DataFrame:
    key = Window.partitionBy("store_id", "product_id").orderBy("sim_hour")

    def total(hours: int):
        return F.sum("qty_sold").over(key.rangeBetween(-(hours - 1), 0))

    return (df
            .withColumn("sales_6h", total(6))
            .withColumn("sales_24h", total(24))
            .withColumn("sales_48h", total(48))
            # heures de couverture au rythme de vente des dernières 24 h
            .withColumn("cover_h", F.col("stock") / F.greatest(F.col("sales_24h") / 24, F.lit(0.05)))
            # couverture moins attente de la prochaine livraison : négatif = danger
            .withColumn("margin_h", F.col("cover_h") - F.when(
                F.col("incoming_qty") > 0, F.col("hours_to_delivery")).otherwise(F.col("lead_time_h")))
            .withColumn("hour_of_day", F.col("sim_hour") % 24)
            .withColumn("day_of_week", F.floor(F.col("sim_hour") / 24) % 7))


def add_label(df: DataFrame) -> DataFrame:
    """rupture = 1 si le stock tombe à 0 dans les 48 heures qui suivent.

    On ne garde que les lignes dont le futur est connu en entier, qui ont 48 h
    de passé, et où le produit n'est pas déjà en rupture (on veut anticiper).
    """
    key = Window.partitionBy("store_id", "product_id").orderBy("sim_hour")
    future = key.rangeBetween(1, HORIZON_H)
    first = F.min("sim_hour").over(Window.partitionBy("store_id", "product_id"))
    return (df
            .withColumn("n_future", F.count("stock").over(future))
            .withColumn("label", (F.min("stock").over(future) == 0).cast("int"))
            .withColumn("first_hour", first)
            .where((F.col("n_future") == HORIZON_H) & (F.col("stock") > 0)
                   & (F.col("sim_hour") >= F.col("first_hour") + 47))
            .drop("n_future", "first_hour"))
