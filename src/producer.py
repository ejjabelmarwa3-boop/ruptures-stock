"""Producteur Kafka. 1 « heure simulée » est envoyée toutes les --sleep secondes.

  python -m src.producer                     # trafic normal
  python -m src.producer --mode drift --start-hour 2460   # fêtes
"""
import argparse
import json
import time

from confluent_kafka import Producer

from src.config import KAFKA, PARAMS, TOPIC
from src.simulator import simulate


def main():
    d = PARAMS["data"]
    history = d["history_days"] * 24
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["normal", "drift"], default="normal")
    # 48 h avant la fin de l'historique : de quoi remplir les fenêtres glissantes
    ap.add_argument("--start-hour", type=int, default=history - 48)
    ap.add_argument("--hours", type=int, default=300)
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()

    producer = Producer({"bootstrap.servers": KAFKA})
    drift_from = args.start_hour if args.mode == "drift" else None
    stream = simulate(args.start_hour + args.hours, d["seed"], d["stores"], d["products"],
                      start_hour=args.start_hour, drift_from=drift_from)
    for events in stream:
        for e in events:
            producer.produce(TOPIC, key=f"{e['store_id']}-{e['product_id']}", value=json.dumps(e))
        if producer.flush(30):
            raise SystemExit("Kafka injoignable : messages non envoyés")
        print(f"[{args.mode}] heure {events[0]['sim_hour']} : {len(events)} événements")
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
