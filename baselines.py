"""Références : heuristiques simples et OR-Tools (TSP avec fenêtres de temps)."""
import numpy as np
from core import score


def nearest_neighbor(inst):
    """Va toujours à l'arrêt le plus proche (ignore le temps)."""
    left, cur, tour = set(range(1, inst.n)), 0, []
    while left:
        cur = min(left, key=lambda c: inst.dist[cur, c])
        left.remove(cur)
        tour.append(cur)
    return np.array(tour)


def earliest_deadline(inst):
    """Trie par échéance, puis par heure de disponibilité."""
    return np.array(sorted(range(1, inst.n), key=lambda c: (inst.tw_b[c], inst.release[c])))


def time_aware_nn(inst):
    """Plus proche voisin parmi les arrêts déjà disponibles (release passée) ;
    s'il n'y en a aucun, va vers celui qui sera disponible le plus tôt.
    C'est à peu près ce que fait un livreur qui réagit au fil de l'eau."""
    left, cur, t, tour = set(range(1, inst.n)), 0, inst.t0, []
    while left:
        avail = [c for c in left if inst.release[c] <= t + inst.travel[cur, c]]
        if avail:
            # urgence d'abord si une échéance est menacée, sinon le plus proche
            urgent = [c for c in avail if inst.tw_b[c] - (t + inst.travel[cur, c]) < 30]
            pool = urgent or avail
            c = min(pool, key=lambda c: inst.dist[cur, c])
        else:
            c = min(left, key=lambda c: inst.release[c])
        a = max(t + inst.travel[cur, c], inst.release[c])
        if inst.strict:
            a = max(a, inst.tw_a[c])
        t = a + inst.service[c]
        cur = c
        left.remove(c)
        tour.append(c)
    return np.array(tour)


def ortools_tsptw(inst, seconds=10):
    """OR-Tools, routage avec dimension temps :
    fenêtre de service [release (ou ouverture en strict), échéance], attente autorisée.
    Échéance en contrainte souple (pénalité forte) pour toujours obtenir une solution."""
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    n = inst.n
    S = 60  # temps en secondes entiers
    man = pywrapcp.RoutingIndexManager(n, 1, 0)
    rt = pywrapcp.RoutingModel(man)
    D = (inst.dist * 1000).round().astype(int)          # mètres
    T = ((inst.travel + inst.service[:, None]) * S).round().astype(int)

    dcb = rt.RegisterTransitCallback(lambda i, j: int(D[man.IndexToNode(i), man.IndexToNode(j)]))
    rt.SetArcCostEvaluatorOfAllVehicles(dcb)
    tcb = rt.RegisterTransitCallback(lambda i, j: int(T[man.IndexToNode(i), man.IndexToNode(j)]))
    horizon = int(36 * 60 * S)
    rt.AddDimension(tcb, horizon, horizon, False, "Time")
    td = rt.GetDimensionOrDie("Time")
    t0 = int(round(inst.t0 * S))
    td.CumulVar(rt.Start(0)).SetRange(t0, t0)
    for c in range(1, n):
        idx = man.NodeToIndex(c)
        lo = inst.release[c]
        if inst.strict:
            lo = max(lo, inst.tw_a[c])
        td.CumulVar(idx).SetMin(int(round(lo * S)))
        td.SetCumulVarSoftUpperBound(idx, int(round(inst.tw_b[c] * S)), 10_000_000)
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromSeconds(seconds)
    sol = rt.SolveWithParameters(p)
    if sol is None:
        return None
    tour, i = [], rt.Start(0)
    i = sol.Value(rt.NextVar(i))
    while not rt.IsEnd(i):
        tour.append(man.IndexToNode(i))
        i = sol.Value(rt.NextVar(i))
    return np.array(tour)
