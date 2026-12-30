import sys, csv, os, numpy as np
from multiprocessing import Pool
from instances import *
from core import seed_numba, score
import dynamic

def run(args):
    route, cls = args
    I = make_instance(STOPS, DEPOT, route)
    s = score(I, I.courier_tour)
    rows = [[route, cls, I.n-1, "réel", "Livreur réel", s[1], round(s[2],4), 0, 0]]
    for op in [True, False]:
        dynamic.OPEN_PATH = op
        for name, p in dynamic.PLANNERS.items():
            seed_numba(0)
            r = dynamic.simulate(I, p)
            rows.append([route, cls, I.n-1, "ouvert" if op else "fermé", name, r["late"], round(r["km"],4), r["replans"], round(r["cpu"],2)])
    return rows

def init():
    global STOPS, DEPOT
    df, DEPOT = load(); STOPS, _ = build_routes(df, DEPOT)

if __name__ == "__main__":
    i0, i1 = int(sys.argv[1]), int(sys.argv[2])
    df, depot = load(); stops, _ = build_routes(df, depot)
    bench = select_benchmark(stops)[i0:i1]
    new = not os.path.exists("results_dynamic.csv")
    with Pool(2, initializer=init) as p, open("results_dynamic.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["route","classe","arrets","plan","methode","retards","km","replanifications","temps_s"])
        for rows in p.imap_unordered(run, bench):
            w.writerows(rows); f.flush(); print(rows[0][0], "ok", flush=True)
