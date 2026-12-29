"""Optuna + MLflow : choisit le modèle, règle le seuil, enregistre dans le Registry."""
import json
import subprocess

import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score

from src.config import FEATURES_PATH, METRICS_PATH, MODEL_NAME, PARAMS, RAW_CSV, ROOT
from src.features import FEATURES, HORIZON_H

P = PARAMS["train"]


def temporal_split(df: pd.DataFrame):
    """60 % / 20 % / 20 % dans le temps, avec 48 h d'écart pour éviter la fuite du label."""
    q1, q2 = df.sim_hour.quantile([0.6, 0.8])
    train = df[df.sim_hour < q1 - HORIZON_H]
    val = df[(df.sim_hour >= q1) & (df.sim_hour < q2 - HORIZON_H)]
    test = df[df.sim_hour >= q2]
    return train, val, test


def pick_threshold(y, proba, target_recall: float) -> float:
    """Plus grand seuil qui garde un recall >= target_recall."""
    positives = np.sort(proba[np.asarray(y) == 1])
    index = int(np.floor((1 - target_recall) * len(positives)))
    return float(positives[index])


def build_model(params: dict):
    params = dict(params)
    kind = params.pop("kind")
    if kind == "rf":
        return RandomForestClassifier(random_state=P["seed"], n_jobs=-1,
                                      class_weight="balanced", **params)
    return HistGradientBoostingClassifier(random_state=P["seed"], class_weight="balanced", **params)


def suggest(trial) -> dict:
    kind = trial.suggest_categorical("kind", ["rf", "gbt"])
    if kind == "rf":
        return {"kind": kind,
                "n_estimators": trial.suggest_int("n_estimators", 40, 120),
                "max_depth": trial.suggest_int("max_depth", 6, 14),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50)}
    return {"kind": kind,
            "max_iter": trial.suggest_int("max_iter", 60, 250),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63)}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def data_md5() -> str:
    try:
        import yaml
        return yaml.safe_load(open(f"{RAW_CSV}.dvc"))["outs"][0]["md5"]
    except Exception:
        return "unknown"


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    df = pd.read_parquet(FEATURES_PATH)
    train, val, test = temporal_split(df)

    mlflow.set_experiment("stock-rupture")
    with mlflow.start_run(run_name="optuna-search") as run:
        def objective(trial):
            params = suggest(trial)
            with mlflow.start_run(nested=True, run_name=f"trial-{trial.number}"):
                model = build_model(params).fit(train[FEATURES], train.label)
                score = average_precision_score(val.label, model.predict_proba(val[FEATURES])[:, 1])
                mlflow.log_params(params)
                mlflow.log_metric("val_pr_auc", score)
            return score

        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=P["seed"]))
        study.optimize(objective, n_trials=P["n_trials"])
        best = study.best_params

        model = build_model(best).fit(train[FEATURES], train.label)
        threshold = pick_threshold(val.label, model.predict_proba(val[FEATURES])[:, 1],
                                   P["target_recall"])
        proba = model.predict_proba(test[FEATURES])[:, 1]
        pred = proba >= threshold
        metrics = {"test_recall": recall_score(test.label, pred),
                   "test_precision": precision_score(test.label, pred, zero_division=0),
                   "test_pr_auc": average_precision_score(test.label, proba),
                   "threshold": threshold}
        mlflow.log_params(best)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"git_commit": git_commit(), "data_md5": data_md5()})

        # Modèle livré : mêmes réglages, réentraîné sur TOUTES les données
        # (sinon les données les plus récentes, dont la dérive, ne sont jamais apprises)
        final = build_model(best).fit(df[FEATURES], df.label)
        info = mlflow.sklearn.log_model(final, name="model", registered_model_name=MODEL_NAME,
                                        serialization_format="cloudpickle")
        version = str(info.registered_model_version)
        MlflowClient().set_model_version_tag(MODEL_NAME, version, "threshold", str(threshold))

    result = {**{k: round(float(v), 4) for k, v in metrics.items()},
              "model_version": version, "run_id": run.info.run_id}
    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
