"""
Construction des instances TSPTW à partir de LaDe-P (Jilin).

Une instance = une tournée réelle = un livreur x un jour.

Modélisation (calée sur les données, voir explore) :
  - arrêt     = commandes d'une même adresse (arrondie à ~10 m) avec la même fenêtre
  - release r = heure à laquelle la (dernière) commande de l'arrêt est connue (accept_time) :
                on ne peut pas enlever un colis qui n'a pas encore été commandé
  - échéance b= fin de fenêtre (time_window_end) : passer après = retard
  - début de fenêtre : NON bloquant dans le modèle principal, car les vrais livreurs
                passent en avance dans 29 % des cas (variante stricte disponible)
  - dépôt     = position médiane du livreur quand il accepte des commandes (son agence)
  - trajet    = distance haversine / 12 km/h, + 6 min de service par arrêt
                (régression sur 192 000 trajets réels entre deux enlèvements)
  - départ T0 = heure réelle du 1er enlèvement - trajet dépôt -> 1er arrêt
                (le livreur réel et les algorithmes partent à la même heure)
  - la tournée revient au dépôt.
Objectif lexicographique : 1) nombre de retards  2) kilomètres parcourus.
"""
import numpy as np
import pandas as pd

import os
# fichier LaDe-P de Jilin, placé dans data/ à côté du code
PARQUET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pickup_jl.parquet")
SPEED_KMH = 12.0
SERVICE_MIN = 6.0


def haversine(lng1, lat1, lng2, lat2):
    lng1, lat1, lng2, lat2 = map(np.radians, [lng1, lat1, lng2, lat2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def minutes(s):
    t = pd.to_datetime("2022-" + s, format="%Y-%m-%d %H:%M:%S")
    return t, (t - t.dt.normalize()).dt.total_seconds() / 60


def load():
    df = pd.read_parquet(PARQUET)
    for c in ["accept_time", "time_window_start", "time_window_end", "pickup_time"]:
        df[c + "_dt"], df[c + "_m"] = minutes(df[c])
    n0 = len(df)
    # nettoyage : même jour pour acceptation / fenêtre / enlèvement
    same = (df.accept_time_dt.dt.date == df.pickup_time_dt.dt.date) & \
           (df.time_window_end_dt.dt.date == df.pickup_time_dt.dt.date)
    df = df[same]
    # coordonnées aberrantes (hors de la zone de Jilin)
    df = df[df.lng.between(125, 128) & df.lat.between(42.5, 45.5)]
    df = df.drop_duplicates("order_id")
    df["loc"] = df.lng.round(4).astype(str) + "," + df.lat.round(4).astype(str)
    depot = (df.dropna(subset=["accept_gps_lng"]).groupby("courier_id")
             [["accept_gps_lng", "accept_gps_lat"]].median())
    df = df[df.courier_id.isin(depot.index)]
    print(f"nettoyage : {n0} -> {len(df)} commandes ({len(df)/n0:.1%})")
    return df, depot


class Instance:
    """Arrays prêts pour numba. Index 0 = dépôt."""

    def __init__(self, route_id, R, depot_xy, strict=False):
        self.id = route_id
        self.strict = strict
        lng = np.r_[depot_xy[0], R.lng.values]
        lat = np.r_[depot_xy[1], R.lat.values]
        self.lng, self.lat = lng, lat
        self.n = len(lng)
        self.dist = haversine(lng[:, None], lat[:, None], lng[None, :], lat[None, :])
        self.travel = self.dist / SPEED_KMH * 60.0
        self.release = np.r_[0.0, R.release.values]
        self.tw_a = np.r_[0.0, R.tw_a.values]
        self.tw_b = np.r_[1e9, R.tw_b.values]
        self.service = np.r_[0.0, np.full(self.n - 1, SERVICE_MIN)]
        # ordre réel du livreur = ordre de son premier enlèvement à chaque arrêt
        self.courier_tour = np.argsort(R.first_pickup.values, kind="stable") + 1
        first = self.courier_tour[0]
        self.t0 = float(R.first_pickup.min() - self.travel[0, first])
        self.n_orders = int(R.n_orders.sum())


def build_routes(df, depot, min_stops=10, max_stops=60):
    stops = (df.groupby(["courier_id", "ds", "loc", "time_window_start_m", "time_window_end_m"])
             .agg(lng=("lng", "first"), lat=("lat", "first"),
                  release=("accept_time_m", "max"),
                  first_pickup=("pickup_time_m", "min"),
                  n_orders=("order_id", "size"))
             .reset_index()
             .rename(columns={"time_window_start_m": "tw_a", "time_window_end_m": "tw_b"}))
    stops["route"] = stops.courier_id.astype(str) + "_" + stops.ds.astype(str)
    size = stops.groupby("route").size()
    keep = size[(size >= min_stops) & (size <= max_stops)].index
    return stops[stops.route.isin(keep)], size


def make_instance(stops, depot, route, strict=False):
    R = stops[stops.route == route].reset_index(drop=True)
    c = R.courier_id.iloc[0]
    return Instance(route, R, depot.loc[c].values, strict)


def select_benchmark(stops, per_class=12, seed=0):
    """36 tournées tirées au hasard : petites (10-20), moyennes (21-35), grandes (36-60)."""
    size = stops.groupby("route").size()
    rng = np.random.default_rng(seed)
    out = []
    for lo, hi, name in [(10, 20, "S"), (21, 35, "M"), (36, 60, "L")]:
        cand = sorted(size[(size >= lo) & (size <= hi)].index)
        pick = rng.choice(cand, per_class, replace=False)
        out += [(r, name) for r in pick]
    return out
