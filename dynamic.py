"""
Version DYNAMIQUE : les commandes arrivent pendant la journée.

Le livreur ne connaît une commande qu'à partir de son accept_time (release).
Simulation événementielle :
  - à chaque fois qu'il a fini un arrêt, le livreur regarde les commandes connues ;
  - s'il en est arrivé de nouvelles depuis le dernier plan, il REPLANIFIE la suite
    de sa tournée (depuis sa position et l'heure actuelles, retour à l'agence) ;
  - s'il n'a plus rien à faire, il attend sur place la prochaine commande.
C'est la même information que le vrai livreur : la comparaison devient juste.

Planificateurs comparés :
  - PPV en ligne       : plus proche voisin parmi les commandes connues (urgence d'abord)
  - OR-Tools 1 s       : OR-Tools relancé à chaque nouvelle commande
  - GNRPA (sans mémoire) : GNRPA niveau 2 relancé de zéro à chaque nouvelle commande
  - GNRPA (avec mémoire) : on repart du plan précédent (les nouvelles commandes insérées
                         en fin puis recherche locale) ; ce plan initialise la politique
                         (un adapt) et on garde le meilleur des deux — idée de PPAF avec
                         mémorisation (slide 466) appliquée à NRPA.
"""
import time
import numpy as np
from types import SimpleNamespace
from core import nrpa, adapt, improve, score, _args, seed_numba, evaluate
from baselines import ortools_tsptw

K = (3.0, 1.0, 3.0)  # biais GNRPA (distance, échéance, attente) réglés hors banc d'essai


OPEN_PATH = True   # plan ouvert : on n'impose pas le retour à l'agence (d'autres commandes viendront)


def sub_instance(I, pos, t, ids):
    """Sous-problème : noeud 0 = position actuelle (départ) ET agence (retour).
    Matrice asymétrique : ligne 0 = depuis la position actuelle, colonne 0 = vers l'agence."""
    nodes = np.r_[pos, ids]
    d = I.dist[np.ix_(nodes, nodes)].copy()
    tr = I.travel[np.ix_(nodes, nodes)].copy()
    d[:, 0] = I.dist[nodes, 0]
    tr[:, 0] = I.travel[nodes, 0]
    if OPEN_PATH:
        d[:, 0] = 0.0
        tr[:, 0] = 0.0
    d[0, 0] = tr[0, 0] = 0.0
    return SimpleNamespace(
        n=len(nodes), dist=np.ascontiguousarray(d), travel=np.ascontiguousarray(tr),
        release=np.r_[0.0, I.release[ids]], tw_a=np.r_[0.0, I.tw_a[ids]],
        tw_b=np.r_[1e9, I.tw_b[ids]], service=np.r_[0.0, I.service[ids]],
        t0=float(t), strict=False), nodes


# ---------------------------------------------------------------- planificateurs
def plan_ppv(I, S, nodes, prev):
    left, cur, t, tour = set(range(1, S.n)), 0, S.t0, []
    while left:
        urgent = [c for c in left if S.tw_b[c] - (t + S.travel[cur, c]) < 30]
        c = min(urgent or left, key=lambda c: S.dist[cur, c])
        t += S.travel[cur, c] + S.service[c]
        cur = c
        left.remove(c)
        tour.append(c)
    return np.array(tour)


def plan_ortools(I, S, nodes, prev):
    if S.n <= 2:
        return np.arange(1, S.n)
    return ortools_tsptw(S, 1)


def plan_gnrpa_cold(I, S, nodes, prev, N=100):
    if S.n <= 2:
        return np.arange(1, S.n)
    _, tour = nrpa(S, 2, N, *K)
    return improve(S, tour)[1]


def plan_gnrpa_memory(I, S, nodes, prev, N=100):
    if S.n <= 2:
        return np.arange(1, S.n)
    # plan précédent (en ids globaux) -> indices locaux, nouvelles commandes en fin
    local = {g: k for k, g in enumerate(nodes)}
    cand = [local[g] for g in prev if g in local and local[g] != 0]
    cand += [k for k in range(1, S.n) if k not in set(cand)]
    cand = improve(S, np.array(cand, np.int64))[1]
    W = adapt(np.zeros((S.n, S.n)), cand, *_args(S), *K, 1.0)   # politique amorcée
    _, tour = nrpa(S, 2, N, *K, W=W)
    tour = improve(S, tour)[1]
    return tour if score(S, tour)[0] >= score(S, cand)[0] else cand


PLANNERS = {
    "PPV en ligne": plan_ppv,
    "OR-Tools dynamique (1 s)": plan_ortools,
    "GNRPA dynamique (sans mémoire)": plan_gnrpa_cold,
    "GNRPA dynamique (avec mémoire)": plan_gnrpa_memory,
}


# ---------------------------------------------------------------- simulation
def simulate(I, planner):
    t, pos = I.t0, 0
    unvisited = set(range(1, I.n))
    plan, known_at_plan = [], set()
    tour, late, km, replans, cpu = [], 0, 0.0, 0, 0.0
    while unvisited:
        known = {c for c in unvisited if I.release[c] <= t}
        if not known:                                  # rien à faire : attendre
            t = min(I.release[c] for c in unvisited)
            continue
        if known != known_at_plan or not plan:         # nouvelles commandes -> replanifier
            ids = np.array(sorted(known))
            S, nodes = sub_instance(I, pos, t, ids)
            c0 = time.time()
            local = planner(I, S, nodes, plan)
            cpu += time.time() - c0
            plan = [int(nodes[k]) for k in local]
            known_at_plan = set(known)
            replans += 1
        c = plan.pop(0)
        km += I.dist[pos, c]
        t += I.travel[pos, c]
        if t > I.tw_b[c]:
            late += 1
        t += I.service[c]
        pos = c
        tour.append(c)
        unvisited.discard(c)
        known_at_plan.discard(c)
    km += I.dist[pos, 0]
    return dict(late=late, km=km, replans=replans, cpu=cpu, tour=tour)
