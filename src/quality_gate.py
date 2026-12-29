"""Promeut la version en @production seulement si recall ET précision sont suffisants."""
import json
import sys

from mlflow import MlflowClient

from src.config import METRICS_PATH, MODEL_NAME, PARAMS


def passes(metrics: dict, gate: dict) -> bool:
    return (metrics["test_recall"] >= gate["min_recall"]
            and metrics["test_precision"] >= gate["min_precision"])


def main():
    m, gate = json.loads(METRICS_PATH.read_text()), PARAMS["gate"]
    summary = f"recall={m['test_recall']} precision={m['test_precision']}"
    if not passes(m, gate):
        print(f"ÉCHEC : {summary}. Version {m['model_version']} non promue.")
        sys.exit(1)
    MlflowClient().set_registered_model_alias(MODEL_NAME, "production", m["model_version"])
    print(f"OK : {summary}. {MODEL_NAME} v{m['model_version']} -> @production")


if __name__ == "__main__":
    main()
