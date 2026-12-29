# Prévision des ruptures de stock (projet 6)

Objectif : prévoir, par magasin et produit, les ruptures dans les 48 h.

## Architecture

```mermaid
flowchart LR
  G[Générateur<br/>graine fixe, mode dérive] -->|ventes| K[Kafka KRaft]
  K --> S[Spark Structured Streaming<br/>features + modèle @production]
  S --> M[(MySQL)]
  M --> GR[Grafana]
  H[sales.csv<br/>DVC + Pandera] --> F[Spark batch<br/>features] --> T[Optuna + MLflow] --> Q{Quality gate}
  Q -->|alias @production| R[MLflow Registry] --> S
  A[Airflow] -->|drift check Evidently| M
  A -->|réentraînement| H
```

## Prérequis (Ubuntu)

Docker + Compose, Git, Python 3.12, Java 17 (`sudo apt install openjdk-17-jre-headless python3.12-venv`).
Prévoir environ 8 Go de RAM libres. Ports : 3000, 3306, 5000, 8080, 9092
(si MySQL tourne déjà sur le poste : `sudo systemctl stop mysql`).

## 1. Installation

```bash
cd ruptures-stock
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v                      # 9 tests
echo "AIRFLOW_UID=$(id -u)" > .env
git init && git add . && git commit -m "Projet initial"
dvc init && dvc config core.analytics false
dvc remote add -d storage ../dvc-storage   # -> dossier dvc-storage/ du projet
git add . && git commit -m "DVC"
```

## 2. Démarrer les services

```bash
docker compose build           # long la première fois
docker compose up -d kafka mysql mlflow grafana
docker compose ps              # attendre "healthy"
```

## 3. Données et premier modèle

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m src.generate
dvc add data/raw/sales.csv
dvc repro                      # validate (Pandera) -> features (Spark) -> train
python -m src.quality_gate     # promeut @production
dvc push
git add . && git commit -m "Données et modèle v1"
```

## 4. Temps réel

```bash
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server localhost:19092 --create --if-not-exists --topic sales
docker compose up -d streaming airflow
docker compose logs -f streaming
# dans un 2e terminal (environ 5 minutes) ; les lignes "batch ... prédictions"
# apparaissent dans le 1er terminal dès que les ventes arrivent
docker compose run --rm producer
```

- Grafana : http://localhost:3000 (admin / admin), tableau « Ruptures de stock »
- MLflow : http://localhost:5000
- Airflow : http://localhost:8080 ; activer les DAG `stock_drift` et `stock_retrain`

## 5. Dérive (période de fêtes) et réentraînement

```bash
docker compose run --rm producer python -m src.producer --mode drift --start-hour 2412 --hours 250
```

`stock_drift` (toutes les 10 min) lance Evidently. Si au moins 30 % des colonnes
ont dérivé, il déclenche `stock_retrain` : export de MySQL, `dvc add`,
`dvc repro`, `dvc push`, quality gate. Le streaming recharge la nouvelle version
sans redémarrage. Après le réentraînement : `git add . && git commit -m "Réentraînement"`.

Tant que les données récentes sont en dérive, le DAG peut relancer un
réentraînement toutes les 10 min : mettre `stock_drift` en pause après la démonstration.

## 6. CI

Créer un dépôt GitHub vide, puis `git remote add origin ... && git push -u origin main`.
Pour l'échec provoqué : mettre `min_recall: 0.99` dans `params.yaml`, pousser
(le job `data-and-gate` devient rouge), puis `git revert HEAD` et pousser.

## Dépannage

| Problème | Action |
|---|---|
| Le streaming redémarre en boucle | Vérifier qu'un modèle porte l'alias @production (étape 3) |
| Grafana vide | Le producteur a-t-il tourné ? Période affichée : 15 dernières minutes |
| Erreur de droits dans Airflow | Vérifier `.env` (`AIRFLOW_UID`) puis `docker compose up -d airflow` |
| Repartir de zéro | `docker compose down -v` |

## Fichiers

| Fichier | Rôle |
|---|---|
| `src/simulator.py`, `producer.py` | générateur et producteur Kafka |
| `src/validate_data.py` | contrat Pandera |
| `src/features.py` | features Spark communes au batch et au streaming |
| `src/train.py`, `quality_gate.py` | Optuna, MLflow, promotion |
| `src/streaming.py`, `scoring.py` | job Spark, écriture MySQL |
| `src/drift_check.py`, `export_production.py` | Evidently, données de réentraînement |
| `dags/`, `grafana/`, `docker-compose.yml` | orchestration, tableau de bord, services |
