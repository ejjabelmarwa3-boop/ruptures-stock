"""DAG 1 : réentraînement (planifié chaque semaine ou déclenché par la dérive).
DAG 2 : contrôle de dérive toutes les 10 minutes."""
import json
import os
from datetime import datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.python import ShortCircuitOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG

PROJECT = os.getenv("PROJECT_DIR", "/opt/project")
ML_BIN = os.getenv("ML_BIN", "/home/airflow/ml/bin")
ENV = f"cd {PROJECT} && export PATH={ML_BIN}:$PATH && "
START = datetime(2026, 1, 1)


def task(task_id: str, command: str) -> BashOperator:
    return BashOperator(task_id=task_id, bash_command=ENV + command)


with DAG("stock_retrain", start_date=START, schedule="@weekly", catchup=False,
         max_active_runs=1) as retrain:
    (task("export_production", "python -m src.export_production")
     >> task("version_data", "dvc add data/raw/sales.csv")
     >> task("pipeline", "dvc repro && dvc push")
     >> task("quality_gate", "python -m src.quality_gate"))


def drift_detected() -> bool:
    return json.loads(Path(PROJECT, "metrics", "drift.json").read_text())["alert"]


with DAG("stock_drift", start_date=START, schedule="*/10 * * * *", catchup=False,
         max_active_runs=1) as drift:
    (task("drift_check", "python -m src.drift_check")
     >> ShortCircuitOperator(task_id="alert_only", python_callable=drift_detected)
     >> TriggerDagRunOperator(task_id="trigger_retrain", trigger_dag_id="stock_retrain"))
