"""
planners.py - ways to build a delivery plan. Every planner returns a list of trips
[(depot_node, [store indices in visiting order]), ...] that the validator then checks.

  exact_plan        true optimum by set partitioning (every feasible trip is listed,
                    then an integer program picks the cheapest set covering each store once)
  savings_plan      fast spoilage-aware heuristic: merge trips while it saves money,
                    then improve by moving and swapping stores between trips
  nearest_neighbour always drive to the nearest store that is still feasible
  one_store_per_trip  a separate van for every store
Objectives: "total" = distance + spoilage (the project objective), "distance" = distance
only (a conventional planner), "zero_spoilage" = distance only, but no store may be served
after the frozen safe time unless a direct trip cannot make it (the PyVRP "thermal-cap" mode).
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

import config as cfg
from coldchain.model import Instance, evaluate_trip, thermal_penalty

OBJECTIVES = ("total", "distance", "zero_spoilage")
MAX_GROUPS = 500_000         # exact search: most store groups of one size it may list
MAX_SEQUENCES = 3_000_000    # ... and most visiting orders it may simulate per size


# ---------------------------------------------------------------------------
# Helpers shared by the planners
# ---------------------------------------------------------------------------
def _zero_spoilage_deadline(inst: Instance) -> np.ndarray:
    """Latest end of service per store for the zero-spoilage objective.
    = frozen safe time, relaxed to the fastest feasible direct trip when that is later."""
    D, N = inst.D, inst.N
    j = np.arange(D, D + N)
    out_t = inst.time[:D][:, j]                                # [D, N]
    start = np.maximum(out_t, inst.tw[j, 0])
    end = start + inst.service[j]
    ok = ((out_t < inst.tw[j, 1]) & (end + inst.time[j][:, :D].T < inst.tw[:D, 1][:, None])
          & (inst.dist[:D][:, j] + inst.dist[j][:, :D].T <= inst.dist_limit + 1e-9))
    direct_end = np.where(ok, end, np.inf).min(0)
    return np.maximum(min(inst.params.safe_time), direct_end + 1e-6)


def _sequences(inst: Instance, depots: np.ndarray, seqs: np.ndarray, deadline=None):
    """Vectorised simulation of many trips of equal length.
    depots [M], seqs [M, k] store indices. Returns distance, penalty, feasible [M]."""
    M, k = seqs.shape
    D = inst.D
    t = np.zeros(M)
    d = np.zeros(M)
    pen = np.zeros(M)
    ok = np.ones(M, bool)
    prev = depots
    for step in range(k):
        s = seqs[:, step]
        j = s + D
        d += inst.dist[prev, j]
        arr = t + inst.time[prev, j]
        ok &= arr < inst.tw[j, 1]
        t = np.maximum(arr, inst.tw[j, 0]) + inst.service[j]
        if deadline is not None:
            ok &= t <= deadline[s] + 1e-12
        pen += thermal_penalty(inst, s, t)
        prev = j
    d += inst.dist[prev, depots]
    ok &= t + inst.time[prev, depots] < inst.tw[depots, 1]
    ok &= d <= inst.dist_limit + 1e-9
    return d, pen, ok


def _objective(d, pen, objective):
    return d + pen if objective == "total" else d


# ---------------------------------------------------------------------------
# Exact optimum by set partitioning
# ---------------------------------------------------------------------------
def enumerate_trips(inst: Instance, objective="total", max_stops=None):
    """List every capacity-feasible group of up to max_stops stores, find its best depot and
    visiting order, and keep the feasible ones. Returns a list of dicts."""
    p = inst.params
    k_max = inst.max_stores_per_trip() if max_stops is None else max_stops
    too_many = ValueError(f"Vans can hold up to {k_max} stores here, which gives too many possible trips "
                          "for the exact search.")
    if any(math.comb(inst.N, k) > MAX_GROUPS for k in range(1, k_max + 1)):
        raise too_many
    deadline = _zero_spoilage_deadline(inst) if objective == "zero_spoilage" else None
    dem = inst.demand_kg
    cap = np.array(p.cat_capacity, float)
    cols = []
    for k in range(1, k_max + 1):
        groups = np.array(list(itertools.combinations(range(inst.N), k)), dtype=int)
        if len(groups) == 0:
            continue
        load = dem[groups].sum(1)                                  # [G, 4]
        fit = (load.sum(1) <= p.vehicle_capacity + 1e-9) & (load <= cap + 1e-9).all(1)
        groups = groups[fit]
        if len(groups) == 0:
            continue
        perms = np.array(list(itertools.permutations(range(k))), dtype=int)   # [P, k]
        G, P = len(groups), len(perms)
        if G * P > MAX_SEQUENCES:
            raise too_many
        seqs = groups[:, perms].reshape(G * P, k)                  # every order of every group
        best = np.full(G, np.inf)
        best_dep = np.zeros(G, int)
        best_perm = np.zeros(G, int)
        best_d = np.zeros(G)
        best_pen = np.zeros(G)
        for h in range(inst.D):
            d, pen, ok = _sequences(inst, np.full(G * P, h), seqs, deadline)
            obj = np.where(ok, _objective(d, pen, objective), np.inf).reshape(G, P)
            arg = obj.argmin(1)
            val = obj[np.arange(G), arg]
            better = val < best
            best = np.where(better, val, best)
            best_dep = np.where(better, h, best_dep)
            best_perm = np.where(better, arg, best_perm)
            best_d = np.where(better, d.reshape(G, P)[np.arange(G), arg], best_d)
            best_pen = np.where(better, pen.reshape(G, P)[np.arange(G), arg], best_pen)
        for g in np.flatnonzero(np.isfinite(best)):
            cols.append(dict(stores=groups[g][perms[best_perm[g]]].tolist(), depot=int(best_dep[g]),
                             cost=float(best[g]), distance=float(best_d[g]), penalty=float(best_pen[g])))
    return cols


def exact_plan(inst: Instance, objective="total", time_limit=cfg.MILP_TIME_LIMIT, return_info=False):
    """Optimal plan for the chosen objective (set partitioning solved by HiGHS).
    Raises ValueError when no plan exists or the search would be too large."""
    t0 = time.perf_counter()
    cols = enumerate_trips(inst, objective)
    covered = {s for c in cols for s in c["stores"]}
    if len(covered) < inst.N:
        missing = [inst.node_name(inst.node(s)) for s in range(inst.N) if s not in covered]
        raise ValueError("No feasible trip can serve " + ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
                         + " (capacity, deadline, return time or trip length).")
    rows, colidx = [], []
    for c, col in enumerate(cols):
        rows += col["stores"]
        colidx += [c] * len(col["stores"])
    A = csc_matrix((np.ones(len(rows)), (rows, colidx)), shape=(inst.N, len(cols)))
    cost = np.array([c["cost"] for c in cols])
    res = milp(cost, constraints=LinearConstraint(A, 1, 1), integrality=np.ones(len(cols)),
               bounds=Bounds(0, 1), options=dict(time_limit=time_limit))
    if res.x is None:
        if res.status == 2:
            raise ValueError("No plan can serve every store exactly once with these settings.")
        raise RuntimeError(f"Exact solver failed: {res.message}")
    chosen = [cols[i] for i in np.flatnonzero(res.x > 0.5)]
    trips = [(c["depot"], c["stores"]) for c in chosen]
    if return_info:
        return trips, dict(columns=len(cols), seconds=time.perf_counter() - t0,
                           optimal=res.status == 0, bound=getattr(res, "mip_dual_bound", None))
    return trips


# ---------------------------------------------------------------------------
# Fast heuristic: savings + local search (also used by the website)
# ---------------------------------------------------------------------------
class _TripCache:
    """Best depot and order for a group of stores, remembered after the first call."""

    def __init__(self, inst: Instance, objective: str, k_max: int):
        self.inst, self.objective, self.k_max = inst, objective, k_max
        self.deadline = _zero_spoilage_deadline(inst) if objective == "zero_spoilage" else None
        p = inst.params
        self.cap = np.array(p.cat_capacity, float)
        self.Q = p.vehicle_capacity
        self.memo = {}

    def best(self, group):
        key = frozenset(group)
        if key in self.memo:
            return self.memo[key]
        res = None
        group = sorted(group)
        load = self.inst.demand_kg[group].sum(0)
        if len(group) <= self.k_max and load.sum() <= self.Q + 1e-9 and (load <= self.cap + 1e-9).all():
            orders = (np.array(list(itertools.permutations(group)), int) if len(group) <= 5
                      else np.array([_greedy_order(self.inst, group)], int))
            for h in range(self.inst.D):
                d, pen, ok = _sequences(self.inst, np.full(len(orders), h), orders, self.deadline)
                obj = np.where(ok, _objective(d, pen, self.objective), np.inf)
                i = int(obj.argmin())
                if np.isfinite(obj[i]) and (res is None or obj[i] < res[0]):
                    res = (float(obj[i]), h, orders[i].tolist())
        self.memo[key] = res
        return res


def _greedy_order(inst, group):
    """Visiting order for big groups: earliest-deadline / nearest-next."""
    left = list(group)
    order = [min(left, key=lambda s: inst.dist[:inst.D, inst.node(s)].min())]
    left.remove(order[0])
    while left:
        nxt = min(left, key=lambda s: inst.dist[inst.node(order[-1]), inst.node(s)])
        order.append(nxt)
        left.remove(nxt)
    return order


def savings_plan(inst: Instance, objective="total", max_rounds=50):
    """Clarke-Wright style savings for multiple depots + relocate/swap local search."""
    k_max = inst.max_stores_per_trip()
    cache = _TripCache(inst, objective, k_max)
    trips = []
    for s in range(inst.N):
        if cache.best([s]) is None:
            raise ValueError(f"{inst.node_name(inst.node(s))} cannot be served even by a direct trip.")
        trips.append(frozenset([s]))
    cost = lambda g: cache.best(g)[0]

    # 1) savings: repeatedly apply the merge that saves the most
    while True:
        best_gain, pair = 1e-9, None
        for a, b in itertools.combinations(range(len(trips)), 2):
            if len(trips[a]) + len(trips[b]) > k_max:
                continue
            merged = cache.best(trips[a] | trips[b])
            if merged is None:
                continue
            gain = cost(trips[a]) + cost(trips[b]) - merged[0]
            if gain > best_gain:
                best_gain, pair = gain, (a, b)
        if pair is None:
            break
        a, b = pair
        new = trips[a] | trips[b]
        trips = [t for i, t in enumerate(trips) if i not in pair] + [new]

    # 2) local search: move one store, or swap two stores, between trips
    for _ in range(max_rounds):
        improved = False
        for a, b in itertools.permutations(range(len(trips)), 2):
            if a >= len(trips) or b >= len(trips):
                break
            A, B = trips[a], trips[b]
            base = cost(A) + cost(B)
            for s in sorted(A):                                   # relocate s from A to B
                A2, B2 = A - {s}, B | {s}
                cb = cache.best(B2)
                if cb is None:
                    continue
                new = (cost(A2) if A2 else 0.0) + cb[0]
                if new < base - 1e-9:
                    trips[a], trips[b] = A2, B2
                    trips = [t for t in trips if t]
                    improved = True
                    break
            if improved:
                break
            for s in sorted(A):                                   # swap s (in A) with u (in B)
                for u in sorted(B):
                    A2, B2 = (A - {s}) | {u}, (B - {u}) | {s}
                    ca, cb = cache.best(A2), cache.best(B2)
                    if ca is None or cb is None:
                        continue
                    if ca[0] + cb[0] < base - 1e-9:
                        trips[a], trips[b] = A2, B2
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    out = []
    for g in trips:
        _, h, order = cache.best(g)
        out.append((h, order))
    return out


# ---------------------------------------------------------------------------
# Simple baselines (as in the report)
# ---------------------------------------------------------------------------
def nearest_neighbour(inst: Instance):
    """The repo's greedy baseline (routefinder.utils.greedy_policy) rebuilt step by step:
    from the current node go to the nearest feasible store; from a store the depots are
    also candidates, and choosing a depot (or having no feasible store) ends the trip.
    The van returns to its own start depot, and the next trip starts from the chosen depot.
    As in the repo, depot A (index 0) is skipped while the van still has free space."""
    p = inst.params
    Q, cap = p.vehicle_capacity, np.array(p.cat_capacity, float)
    unvisited = set(range(inst.N))
    trips, depot, stuck = [], 0, set()
    while unvisited:
        seq, t, d, prev = [], 0.0, 0.0, depot
        load = np.zeros(4)
        next_depot = None
        while True:
            best, best_dist = None, np.inf
            for s in unvisited:
                j = inst.node(s)
                arr = t + inst.time[prev, j]
                if not arr < inst.tw[j, 1]:
                    continue
                end = max(arr, inst.tw[j, 0]) + inst.service[j]
                if not end + inst.time[j, depot] < inst.tw[depot, 1]:
                    continue
                if d + inst.dist[prev, j] + inst.dist[j, depot] > inst.dist_limit + 1e-9:
                    continue
                new_load = load + inst.demand_kg[s]
                if new_load.sum() > Q + 1e-9 or (new_load > cap + 1e-9).any():
                    continue
                if inst.dist[prev, j] < best_dist:
                    best, best_dist = ("store", s), inst.dist[prev, j]
            allowed = [h for h in range(inst.D) if not (h == 0 and load.sum() < Q)]
            if seq:                                  # at a store, depots compete too
                for h in allowed:
                    if inst.dist[prev, h] < best_dist:
                        best, best_dist = ("depot", h), inst.dist[prev, h]
            if best is None or best[0] == "depot":
                if best is not None:
                    next_depot = best[1]
                elif seq and allowed:
                    next_depot = min(allowed, key=lambda h: inst.dist[prev, h])
                break
            s = best[1]
            j = inst.node(s)
            d += inst.dist[prev, j]
            t = max(t + inst.time[prev, j], inst.tw[j, 0]) + inst.service[j]
            load += inst.demand_kg[s]
            seq.append(s)
            unvisited.remove(s)
            prev = j
        if seq:
            trips.append((depot, seq))
            stuck.clear()
            if next_depot is not None:
                depot = next_depot
        else:  # stuck at this depot: move to the depot closest to a remaining store
            stuck.add(depot)
            s0 = min(unvisited, key=lambda s: inst.dist[:inst.D, inst.node(s)].min())
            order = sorted(range(inst.D), key=lambda h: inst.dist[h, inst.node(s0)])
            fresh = [h for h in order if h not in stuck]
            if fresh:
                depot = fresh[0]
            else:  # no depot can start a greedy trip (extreme settings): serve s0 directly
                options = [evaluate_trip(inst, h, [s0]) for h in range(inst.D)]
                options = [e for e in options if e["feasible"]]
                if not options:
                    raise ValueError(f"{inst.node_name(inst.node(s0))} cannot be served in time from any depot.")
                e = min(options, key=lambda e: e["distance"] + e["penalty"])
                trips.append((e["depot"], [s0]))
                unvisited.remove(s0)
                stuck.clear()
    return trips


def one_store_per_trip(inst: Instance):
    """A direct trip for every store from the depot with the lowest distance + spoilage."""
    trips = []
    for s in range(inst.N):
        best = None
        for h in range(inst.D):
            e = evaluate_trip(inst, h, [s])
            if e["feasible"] and (best is None or e["distance"] + e["penalty"] < best[0]):
                best = (e["distance"] + e["penalty"], h)
        if best is None:
            raise ValueError(f"{inst.node_name(inst.node(s))} cannot be served by any depot.")
        trips.append((best[1], [s]))
    return trips


# ---------------------------------------------------------------------------
# One entry point for scripts and the app
# ---------------------------------------------------------------------------
METHODS = {
    "Optimal (spoilage-aware)": lambda i: exact_plan(i, "total"),
    "Fast planner (spoilage-aware)": lambda i: savings_plan(i, "total"),
    "Optimal, distance only": lambda i: exact_plan(i, "distance"),
    "Optimal, zero spoilage": lambda i: exact_plan(i, "zero_spoilage"),
    "Nearest neighbour": nearest_neighbour,
    "One store per trip": one_store_per_trip,
}


def plan(inst: Instance, method: str):
    t0 = time.perf_counter()
    trips = METHODS[method](inst)
    return trips, time.perf_counter() - t0
