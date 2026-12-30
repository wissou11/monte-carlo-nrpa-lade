"""
Évaluation d'une tournée + NMCS / NRPA / GNRPA, compilés avec numba.

Score à MAXIMISER = -(LATE_W * retards + km).  Comme une tournée fait < 1000 km,
LATE_W = 1000 rend l'objectif lexicographique (d'abord les retards, puis les km).

Code d'un coup (NRPA) = (arrêt courant, arrêt suivant) -> poids W[cur, nxt].
GNRPA : P(coup) ∝ exp(W[cur,nxt] + beta(état, coup)), le biais beta dépend
de l'état (heure courante) :
    beta = -K_DIST * distance(cur, nxt) - K_SLACK * marge/60 - K_WAIT * attente/60
    marge = échéance(nxt) - heure d'arrivée (min) : on favorise les arrêts proches
    et ceux dont l'échéance approche.  Un arrêt qu'on ne peut plus atteindre à temps
    (marge < 0) n'est plus urgent : il est en retard quoi qu'il arrive.
    attente = temps passé à attendre qu'une commande soit passée (release) :
    on évite d'aller vers un client qui n'a pas encore commandé.
"""
import numpy as np
from numba import njit

LATE_W = 1000.0


@njit(cache=True)
def evaluate(tour, dist, travel, release, tw_a, tw_b, service, t0, strict):
    """tour = arrêts 1..n-1 dans l'ordre. Retourne (score, retards, km, heure de fin)."""
    t = t0
    cur = 0
    late = 0
    km = 0.0
    for k in range(tour.shape[0]):
        c = tour[k]
        km += dist[cur, c]
        t += travel[cur, c]
        if t < release[c]:
            t = release[c]          # la commande n'existe pas encore : on attend
        if strict and t < tw_a[c]:
            t = tw_a[c]             # variante stricte : attendre l'ouverture
        if t > tw_b[c]:
            late += 1
        t += service[c]
        cur = c
    km += dist[cur, 0]
    t += travel[cur, 0]
    return -(LATE_W * late + km), late, km, t


@njit(cache=True)
def _arrival(cur, c, t, travel, release, tw_a, strict):
    a = t + travel[cur, c]
    if a < release[c]:
        a = release[c]
    if strict and a < tw_a[c]:
        a = tw_a[c]
    return a


@njit(cache=True)
def _logit(W, cur, c, t, dist, travel, release, tw_a, tw_b, strict, k_dist, k_slack, k_wait):
    v = W[cur, c]
    if k_dist != 0.0 or k_slack != 0.0 or k_wait != 0.0:
        a = _arrival(cur, c, t, travel, release, tw_a, strict)
        slack = tw_b[c] - a
        if slack < 0.0:
            slack = 1e4            # déjà perdu : pas prioritaire
        wait = a - (t + travel[cur, c])   # attente si la commande n'existe pas encore
        v -= k_dist * dist[cur, c] + k_slack * slack / 60.0 + k_wait * wait / 60.0
    return v


@njit(cache=True)
def playout(W, dist, travel, release, tw_a, tw_b, service, t0, strict, k_dist, k_slack, k_wait):
    """Échantillonnage de Gibbs (softmax) d'une tournée complète."""
    n = dist.shape[0]
    left = np.arange(1, n)
    m = n - 1
    tour = np.empty(n - 1, np.int64)
    logits = np.empty(n - 1)
    cur = 0
    t = t0
    for step in range(n - 1):
        mx = -1e300
        for i in range(m):
            logits[i] = _logit(W, cur, left[i], t, dist, travel, release, tw_a, tw_b,
                               strict, k_dist, k_slack, k_wait)
            if logits[i] > mx:
                mx = logits[i]
        z = 0.0
        for i in range(m):
            logits[i] = np.exp(logits[i] - mx)
            z += logits[i]
        r = np.random.random() * z
        k = 0
        while k < m - 1 and r > logits[k]:
            r -= logits[k]
            k += 1
        c = left[k]
        left[k] = left[m - 1]
        m -= 1
        tour[step] = c
        t = _arrival(cur, c, t, travel, release, tw_a, strict) + service[c]
        cur = c
    return tour


@njit(cache=True)
def adapt(W, tour, dist, travel, release, tw_a, tw_b, service, t0, strict,
          k_dist, k_slack, k_wait, alpha):
    """Slide 341 : +alpha sur les coups de la meilleure tournée,
    -alpha * P(coup) sur tous les coups possibles de chaque état."""
    n = dist.shape[0]
    Wn = W.copy()
    used = np.zeros(n, np.bool_)
    used[0] = True
    probs = np.empty(n)
    cur = 0
    t = t0
    for step in range(tour.shape[0]):
        nxt = tour[step]
        mx = -1e300
        for c in range(1, n):
            if not used[c]:
                probs[c] = _logit(W, cur, c, t, dist, travel, release, tw_a, tw_b,
                                  strict, k_dist, k_slack, k_wait)
                if probs[c] > mx:
                    mx = probs[c]
        z = 0.0
        for c in range(1, n):
            if not used[c]:
                probs[c] = np.exp(probs[c] - mx)
                z += probs[c]
        Wn[cur, nxt] += alpha
        for c in range(1, n):
            if not used[c]:
                Wn[cur, c] -= alpha * probs[c] / z
        used[nxt] = True
        t = _arrival(cur, nxt, t, travel, release, tw_a, strict) + service[nxt]
        cur = nxt
    return Wn


@njit(cache=True)
def nrpa_level1(W, N, dist, travel, release, tw_a, tw_b, service, t0, strict,
                k_dist, k_slack, k_wait, alpha):
    best = -1e300
    best_tour = np.empty(dist.shape[0] - 1, np.int64)
    for _ in range(N):
        tour = playout(W, dist, travel, release, tw_a, tw_b, service, t0, strict, k_dist, k_slack, k_wait)
        s = evaluate(tour, dist, travel, release, tw_a, tw_b, service, t0, strict)[0]
        if s >= best:
            best = s
            best_tour = tour
        W = adapt(W, best_tour, dist, travel, release, tw_a, tw_b, service, t0, strict,
                  k_dist, k_slack, k_wait, alpha)
    return best, best_tour


@njit(cache=True)
def seed_numba(s):
    np.random.seed(s)


# ----------------------------------------------------------------------
# Interface Python
# ----------------------------------------------------------------------
def _args(inst):
    return (inst.dist, inst.travel, inst.release, inst.tw_a, inst.tw_b, inst.service,
            inst.t0, inst.strict)


def score(inst, tour):
    s, late, km, end = evaluate(np.asarray(tour, np.int64), *_args(inst))
    return s, late, km, end


def nrpa(inst, level, N=100, k_dist=0.0, k_slack=0.0, k_wait=0.0, alpha=1.0, W=None, counter=None):
    """NRPA (k_dist = k_slack = 0) ou GNRPA (biais non nul). Récursion de Rosin 2011."""
    if W is None:
        W = np.zeros((inst.n, inst.n))
    if level == 1:
        return nrpa_level1(W, N, *_args(inst), k_dist, k_slack, k_wait, alpha)
    best, best_tour = -1e300, None
    for _ in range(N):
        s, tour = nrpa(inst, level - 1, N, k_dist, k_slack, k_wait, alpha, W.copy())
        if s >= best:
            best, best_tour = s, tour
        W = adapt(W, best_tour, *_args(inst), k_dist, k_slack, k_wait, alpha)
    return best, best_tour


# ----------------------------------------------------------------------
# Extensions : budget de temps (redémarrages) et recherche locale finale
# ----------------------------------------------------------------------
@njit(cache=True)
def local_search(tour, dist, travel, release, tw_a, tw_b, service, t0, strict):
    """2-opt (inversion d'un segment) + or-opt (déplacement d'un segment de 1 à 3 arrêts),
    première amélioration, jusqu'à un optimum local du score lexicographique."""
    best_tour = tour.copy()
    best = evaluate(best_tour, dist, travel, release, tw_a, tw_b, service, t0, strict)[0]
    m = best_tour.shape[0]
    improved = True
    while improved:
        improved = False
        # 2-opt
        for i in range(m - 1):
            for j in range(i + 1, m):
                cand = best_tour.copy()
                cand[i:j + 1] = best_tour[i:j + 1][::-1]
                s = evaluate(cand, dist, travel, release, tw_a, tw_b, service, t0, strict)[0]
                if s > best + 1e-9:
                    best, best_tour, improved = s, cand, True
        # or-opt
        for L in range(1, 4):
            for i in range(m - L + 1):
                seg = best_tour[i:i + L].copy()
                rest = np.concatenate((best_tour[:i], best_tour[i + L:]))
                for k in range(rest.shape[0] + 1):
                    if k == i:
                        continue
                    cand = np.concatenate((rest[:k], seg, rest[k:]))
                    s = evaluate(cand, dist, travel, release, tw_a, tw_b, service, t0, strict)[0]
                    if s > best + 1e-9:
                        best, best_tour, improved = s, cand, True
    return best, best_tour


def improve(inst, tour):
    return local_search(np.asarray(tour, np.int64), *_args(inst))


def nrpa_budget(inst, seconds, level=2, N=100, k_dist=3.0, k_slack=1.0, k_wait=3.0):
    """Redémarrages de GNRPA niveau 2 jusqu'à épuisement du budget (slide 439 : restarts).
    Retourne la meilleure tournée et le nombre de redémarrages."""
    import time
    t_end = time.time() + seconds
    best, best_tour, runs = -1e300, None, 0
    while time.time() < t_end or best_tour is None:
        s, tour = nrpa(inst, level, N, k_dist, k_slack, k_wait)
        runs += 1
        if s > best:
            best, best_tour = s, tour
    return best, best_tour, runs
