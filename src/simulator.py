"""Simulateur de ventes et de stock, une ligne par heure, magasin et produit.

Graine fixe : la même graine donne toujours les mêmes événements.
Chaque couple (magasin, produit) a son propre générateur aléatoire, donc allonger
la simulation ne change pas le passé.
Mode dérive (période de fêtes) : à partir de `drift_from`, demande x2 et
promotions 5 fois plus fréquentes.
"""
from datetime import datetime, timedelta

import numpy as np

START = datetime(2026, 1, 1)


class _Shelf:
    """État d'un produit dans un magasin."""

    def __init__(self, seed: int, store: int, product: int):
        self.rng = np.random.default_rng([seed, store, product])
        self.store, self.product = store, product
        self.base = self.rng.uniform(0.5, 6.0)           # ventes moyennes par heure
        self.lead = int(self.rng.choice([24, 36, 48, 72]))  # délai fournisseur (h)
        self.stock = int(self.base * self.rng.uniform(60, 150))
        self.incoming, self.eta, self.arrival, self.promo_left = 0, 0, None, 0

    def step(self, hour: int, drift: bool) -> dict:
        rng = self.rng
        # Tirages toujours effectués, pour garder la même suite aléatoire
        u_promo, u_reorder, u_qty, u_late = rng.random(4)

        if self.arrival is not None and hour >= self.arrival:
            self.stock += self.incoming
            self.incoming, self.eta, self.arrival = 0, 0, None

        if self.promo_left == 0 and hour % 24 == 0:
            if u_promo < (0.15 if drift else 0.03):
                self.promo_left = 48
        promo = int(self.promo_left > 0)
        self.promo_left = max(self.promo_left - 1, 0)

        daily = 1 + 0.6 * np.sin(2 * np.pi * (hour % 24 - 8) / 24)
        weekend = 1.3 if (hour // 24) % 7 in (5, 6) else 1.0
        demand = self.base * daily * weekend * (1.8 if promo else 1.0) * (2.0 if drift else 1.0)
        sold = int(min(rng.poisson(demand), self.stock))
        self.stock -= sold

        # Réapprovisionnement : le point de commande est parfois trop bas
        reorder_point = self.base * self.lead * (0.8 + 0.9 * u_reorder)
        if self.arrival is None and self.stock <= reorder_point:
            self.incoming = int(self.base * 24 * (4 + 4 * u_qty))
            late = int(12 * u_late) if u_late > 0.6 else 0
            self.eta = hour + self.lead                   # date annoncée
            self.arrival = self.eta + late                # date réelle

        return {
            "sim_hour": hour,
            "ts": (START + timedelta(hours=hour)).isoformat(),
            "store_id": self.store,
            "product_id": self.product,
            "qty_sold": sold,
            "stock": int(self.stock),
            "lead_time_h": self.lead,
            "incoming_qty": int(self.incoming),
            "hours_to_delivery": int(max(self.eta - hour, 0)) if self.incoming else -1,
            "promo": promo,
        }


def simulate(n_hours: int, seed: int, stores: int, products: int,
             start_hour: int = 0, drift_from: int | None = None):
    """Génère, heure par heure, la liste des événements de start_hour à n_hours."""
    shelves = [_Shelf(seed, s, p) for s in range(1, stores + 1) for p in range(1, products + 1)]
    for hour in range(n_hours):
        drift = drift_from is not None and hour >= drift_from
        events = [shelf.step(hour, drift) for shelf in shelves]
        if hour >= start_hour:
            yield events
