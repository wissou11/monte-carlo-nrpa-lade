"""Banc d'essai complet : 36 tournées réelles x toutes les méthodes. Usage : python bench.py i0 i1"""
import sys, time, csv, os, numpy as np
from multiprocessing import Pool
from instances import *
from core import *
from baselines import *

CONFIGS = {  # nom : (k_dist, k_slack, k_wait)
    "NRPA-2 (sans biais)": (0, 0, 0),
    "GNRPA-2 distance": (3, 0, 0),
    "GNRPA-2 échéance": (0, 1, 0),
    "GNRPA-2 attente": (0, 0, 3),
    "GNRPA-2 complet": (3, 1, 3),
}

def run(args):
    route, cls = args
    I = make_instance(STOPS, DEPOT, route)
    rows = []
    def add(method, tour, sec, seed=-1, extra=""):
        _, late, km, end = score(I, tour)
        rows.append([route, cls, I.n - 1, I.n_orders, method, seed, late, round(km, 4),
                     round(end - I.t0, 2), round(sec, 3), extra])
    add("Livreur réel", I.courier_tour, 0)
    for name, f in [("Plus proche voisin", nearest_neighbor), ("Échéance la plus proche", earliest_deadline),
                    ("PPV temporel", time_aware_nn)]:
        t = time.time(); add(name, f(I), time.time() - t)
    t = time.time(); add("OR-Tools 10 s", ortools_tsptw(I, 10), time.time() - t)
    for name, (kd, ks, kw) in CONFIGS.items():
        for seed in range(3):
            seed_numba(seed); t = time.time()
            _, tour = nrpa(I, 2, 100, kd, ks, kw)
            add(name, tour, time.time() - t, seed)
    for seed in range(2):
        seed_numba(100 + seed); t = time.time()
        _, tour, runs = nrpa_budget(I, 10)
        add("GNRPA 10 s", tour, time.time() - t, seed, f"restarts={runs}")
        t2 = time.time(); _, tour2 = improve(I, tour)
        add("GNRPA 10 s + recherche locale", tour2, time.time() - t + 0, seed)
    return rows

def init():
    global STOPS, DEPOT
    df, DEPOT = load(); STOPS, _ = build_routes(df, DEPOT)

if __name__ == "__main__":
    i0, i1 = int(sys.argv[1]), int(sys.argv[2])
    df, depot = load(); stops, _ = build_routes(df, depot)
    bench = select_benchmark(stops)[i0:i1]
    new = not os.path.exists("results.csv")
    with Pool(2, initializer=init) as p, open("results.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["route", "classe", "arrets", "commandes", "methode", "graine", "retards", "km",
                        "duree_min", "temps_s", "info"])
        for rows in p.imap_unordered(run, bench):
            w.writerows(rows); f.flush()
            print(rows[0][0], rows[0][2], "ok", flush=True)
