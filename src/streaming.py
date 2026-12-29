"""Job Spark Structured Streaming : Kafka -> modèle @production -> MySQL."""
import os

import pyspark
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

from src import db
from src.config import KAFKA, TOPIC
from src.features import spark_session
from src.scoring import EVENT_COLS, ProductionModel, process_batch

KAFKA_PACKAGE = f"org.apache.spark:spark-sql-kafka-0-10_2.13:{pyspark.__version__}"

SCHEMA = StructType([StructField(c, StringType() if c == "ts" else IntegerType())
                     for c in EVENT_COLS])


def main():
    spark = spark_session("stock-streaming", {"spark.jars.packages": KAFKA_PACKAGE})
    spark.sparkContext.setLogLevel("WARN")
    engine, model = db.engine(), ProductionModel()

    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", KAFKA)
           .option("subscribe", TOPIC)
           .option("startingOffsets", "earliest")
           .option("maxOffsetsPerTrigger", 5000)
           .load())
    events = (raw.select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("e"))
              .select("e.*").dropna())

    def handle(batch, batch_id):
        n = process_batch(spark, batch.toPandas(), engine, model)
        print(f"batch {batch_id} : {n} prédictions")

    (events.writeStream.foreachBatch(handle)
     .option("checkpointLocation", os.getenv("CHECKPOINT_DIR", "/tmp/checkpoints/stock"))
     .trigger(processingTime="5 seconds")
     .start()
     .awaitTermination())


if __name__ == "__main__":
    main()
