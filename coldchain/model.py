"""
model.py - the cold-chain routing model: parameters, instances, travel time,
thermal spoilage penalty, trip evaluation and the independent validator.

Notation follows the paper:
  t_ij = d_ij / v * phi_ij                      travel time with traffic     Eq. (1)
  a_j  = max(e_j, c_i + t_ij), c_j = a_j + s_j  start / end of service       Eq. (2)
  P_j  = S * sum_c q_jc r_c w_c (1 - exp(-beta_c max(0, c_j - T_c)))       Eq. (3)
  C    = sum of trip distances + sum_j P_j      total cost (objective)        Eq. (5)
Constraints (6)-(10): van and category capacity, store deadline (strict <),
return to the start depot before it closes (strict <), trip length <= L.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

import config as cfg


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class Params:
    speed: float = cfg.SPEED
    vehicle_capacity: float = cfg.VEHICLE_CAPACITY
    cat_capacity: tuple = tuple(cfg.CAT_CAPACITY)
    safe_time: tuple = tuple(cfg.SAFE_TIME)
    beta: tuple = tuple(cfg.BETA)
    weight: tuple = tuple(cfg.WEIGHT)
    thermal_scale: float = cfg.THERMAL_SCALE
    km_per_unit: float = cfg.KM_PER_UNIT
    cost_per_km: float = cfg.COST_PER_KM_INR

    @property
    def cat_share(self) -> np.ndarray:
        """r_c = Q_c / Q rounded to 2 decimals (repo: 0.12, 0.19, 0.28, 0.42)."""
        return np.round(np.array(self.cat_capacity, float) / self.vehicle_capacity, 2)

    @property
    def inr_per_unit(self) -> float:
        """Rupees per distance unit (also per penalty unit)."""
        return self.km_per_unit * self.cost_per_km

    @property
    def spoilage_inr_per_kg(self) -> float:
        """Baseline spoilage cost per kg implied by S (S = Q * cost_kg / cost_unit)."""
        return self.thermal_scale * self.inr_per_unit / self.vehicle_capacity


# ---------------------------------------------------------------------------
# Instance
# ---------------------------------------------------------------------------
@dataclass
class Instance:
    """One planning problem. Nodes 0..D-1 are depots, D..D+N-1 are stores."""
    locs: np.ndarray            # [D+N, 2] grid units
    num_depots: int
    demand_kg: np.ndarray       # [N, 4] kg per category
    service: np.ndarray         # [D+N] hours (0 at depots)
    tw: np.ndarray              # [D+N, 2] hours
    traffic: np.ndarray         # [D+N, D+N] delay factor phi_ij (1 = free flow)
    dist_limit: float           # L, grid units
    params: Params = field(default_factory=Params)
    names: list | None = None   # optional node names
    latlon: np.ndarray | None = None  # optional [D+N, 2] (lat, lon) for real maps
    title: str = "instance"

    def __post_init__(self):
        self.locs = np.asarray(self.locs, float)
        self.demand_kg = np.asarray(self.demand_kg, float)
        self.service = np.asarray(self.service, float)
        self.tw = np.asarray(self.tw, float)
        self.traffic = np.asarray(self.traffic, float)
        self.dist = np.linalg.norm(self.locs[:, None] - self.locs[None], axis=-1)
        self.time = self.dist / self.params.speed * self.traffic          # Eq. (1)

    @property
    def D(self) -> int:
        return self.num_depots

    @property
    def N(self) -> int:
        return self.demand_kg.shape[0]

    def node(self, store: int) -> int:
        return self.num_depots + store

    def node_name(self, node: int) -> str:
        if self.names:
            return self.names[node]
        return f"Depot {chr(65 + node)}" if node < self.D else f"Store {node - self.D + 1}"

    def with_params(self, **changes) -> "Instance":
        """Copy of the instance with some parameters changed (for what-if studies)."""
        p = replace(self.params, **changes)
        return Instance(self.locs, self.D, self.demand_kg, self.service, self.tw, self.traffic,
                        self.dist_limit, p, self.names, self.latlon, self.title)

    def max_stores_per_trip(self) -> int:
        """Largest number of stores that could ever fit one van (capacity check only)."""
        p = self.params
        k_tot = int(np.searchsorted(np.cumsum(np.sort(self.demand_kg.sum(1))), p.vehicle_capacity, "right"))
        k_cat = [int(np.searchsorted(np.cumsum(np.sort(self.demand_kg[:, c])), p.cat_capacity[c], "right"))
                 for c in range(4)]
        return max(1, min([k_tot] + k_cat))


# ---------------------------------------------------------------------------
# Thermal penalty
# ---------------------------------------------------------------------------
def lost_fraction(params: Params, end_time):
    """Fraction of value lost per category: 1 - exp(-beta_c * max(0, c_j - T_c)).
    end_time: array [...]; returns [..., 4]. Overtime is clipped at 5 h as in the repo."""
    end = np.asarray(end_time, float)[..., None]
    over = np.clip(end - np.array(params.safe_time), 0.0, 5.0)
    return 1.0 - np.exp(-np.array(params.beta) * over)


def thermal_penalty(inst: Instance, stores, end_time):
    """P_j of Eq. (3) for stores (indices 0..N-1) served at end_time (same shape)."""
    p = inst.params
    q = inst.demand_kg[np.asarray(stores)] / np.array(p.cat_capacity, float)   # q_jc
    f = lost_fraction(p, end_time)
    return p.thermal_scale * (q * p.cat_share * np.array(p.weight) * f).sum(-1)


def kg_lost(inst: Instance, stores, end_time):
    """Kilograms of goods whose value is lost (demand x lost fraction, all categories)."""
    return (inst.demand_kg[np.asarray(stores)] * lost_fraction(inst.params, end_time)).sum(-1)


# ---------------------------------------------------------------------------
# Trip evaluation (exact rules of the environment)
# ---------------------------------------------------------------------------
def evaluate_trip(inst: Instance, depot: int, stores: list) -> dict:
    """Simulate one van trip: depot -> stores (in order) -> same depot.
    Returns distance, penalty, times and the list of broken rules (empty = feasible)."""
    p = inst.params
    broken = []
    load = inst.demand_kg[stores].sum(0) if stores else np.zeros(4)
    if load.sum() > p.vehicle_capacity + 1e-9:
        broken.append("vehicle capacity")
    for c in range(4):
        if load[c] > p.cat_capacity[c] + 1e-9:
            broken.append(f"{cfg.CATEGORIES[c]} capacity")
    t = d = 0.0
    prev = depot
    arrivals, ends = [], []
    for s in stores:
        j = inst.node(s)
        d += inst.dist[prev, j]
        arr = t + inst.time[prev, j]
        if not arr < inst.tw[j, 1]:                       # Eq. (8), strict
            broken.append(f"late at {inst.node_name(j)}")
        start = max(arr, inst.tw[j, 0])
        t = start + inst.service[j]
        arrivals.append(start)
        ends.append(t)
        prev = j
    d += inst.dist[prev, depot]
    back = t + inst.time[prev, depot]
    if stores and not back < inst.tw[depot, 1]:          # Eq. (9), strict
        broken.append("late back at depot")
    if d > inst.dist_limit + 1e-9:                        # Eq. (10)
        broken.append("trip too long")
    pen = thermal_penalty(inst, stores, ends) if stores else np.zeros(0)
    lost = kg_lost(inst, stores, ends) if stores else np.zeros(0)
    return dict(depot=depot, stores=list(stores), distance=d, penalty=float(pen.sum()),
                store_penalty=pen, kg_lost=float(lost.sum()), arrivals=np.array(arrivals),
                ends=np.array(ends), return_time=back, load=load, broken=broken,
                feasible=not broken)


def evaluate_solution(inst: Instance, trips: list) -> dict:
    """Independent validator + KPIs for a full plan [(depot, [stores]), ...]."""
    p = inst.params
    problems = []
    clean = []
    for dep, seq in trips:                     # reject unknown depots or stores before simulating
        dep, seq = int(dep), [int(s) for s in seq]
        bad = [s for s in seq if not 0 <= s < inst.N]
        if not 0 <= dep < inst.D:
            problems.append(f"unknown depot {dep} (depots are 0-{inst.D - 1})")
        elif bad:
            problems.append(f"unknown store index {bad[0]} (stores are 0-{inst.N - 1}; "
                            "model routes number stores after the depots, so subtract the number of depots)")
        else:
            clean.append((dep, seq))
    served = sorted(s for _, seq in clean for s in seq)
    if served != list(range(inst.N)):
        missing = sorted(set(range(inst.N)) - set(served))
        dup = len(served) - len(set(served))
        problems.append(f"coverage: {len(missing)} missing, {dup} duplicated")
    evals = [evaluate_trip(inst, dep, seq) for dep, seq in clean if seq]
    for e in evals:
        problems += e["broken"]
    dist = sum(e["distance"] for e in evals)
    pen = sum(e["penalty"] for e in evals)
    ends = np.zeros(inst.N)
    for e in evals:
        ends[e["stores"]] = e["ends"]
    late = (ends[:, None] > np.array(p.safe_time)[None] + 1e-12).mean(0) * 100
    sizes = [len(e["stores"]) for e in evals]
    return dict(
        feasible=not problems, problems=problems, trips=evals,
        distance=dist, penalty=pen, total=dist + pen,
        km=dist * p.km_per_unit, cost_inr=(dist + pen) * p.inr_per_unit,
        transport_inr=dist * p.inr_per_unit, spoilage_inr=pen * p.inr_per_unit,
        kg_lost=sum(e["kg_lost"] for e in evals), num_trips=len(evals),
        trips_by_size={k: sizes.count(k) for k in range(1, max(sizes, default=0) + 1)},
        late_share=dict(zip(cfg.CATEGORIES, late)), end_times=ends,
    )
