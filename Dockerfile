# Image commune : producteur, job Spark Streaming et serveur MLflow
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless git procps \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Télécharge le connecteur Kafka de Spark pendant la construction, pas au démarrage
RUN python -c "import pyspark; from pyspark.sql import SparkSession; \
SparkSession.builder.config('spark.jars.packages', \
'org.apache.spark:spark-sql-kafka-0-10_2.13:' + pyspark.__version__).getOrCreate().stop()"
COPY src/ src/
COPY params.yaml .
