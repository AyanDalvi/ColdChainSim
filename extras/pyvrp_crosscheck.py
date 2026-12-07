"""
Optional cross-check against the project's PyVRP reference (needs `pip install pyvrp==0.11.3`).

Re-builds the repo's PyVRP model (routefinder/baselines/pyvrp_coldchain.py) without torch,
solves the first N test instances in both modes ("distance", "thermal_cap"), keeps the
better true cost (as in the report) and compares it with the exact optimum of this simulator.
Run:  python extras/pyvrp_crosscheck.py --n 30 --runtime 2
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pyvrp import Client, Depot, ProblemData, VehicleType  # noqa: E402
from pyvrp import solve as pyvrp_solve  # noqa: E402
from pyvrp.stop import MaxRuntime  # noqa: E402

import config as cfg  # noqa: E402
from coldchain.instances import repo_test_set  # noqa: E402
from coldchain.model import evaluate_solution  # noqa: E402
from coldchain.planners import exact_plan  # noqa: E402

SCALE = 10_000


def to_pyvrp(inst, mode):
    D, N = inst.D, inst.N
    dist_i = np.round(inst.dist * SCALE).astype(np.int64)
    time_i = np.ceil(inst.time * SCALE).astype(np.int64)
    np.fill_diagonal(dist_i, 0)
    np.fill_diagonal(time_i, 0)
    service_i = np.ceil(inst.service * SCALE).astype(np.int64)
    late = inst.tw[:, 1].copy()
    if mode == "thermal_cap":
        cap = min(cfg.SAFE_TIME) - inst.service
        direct = inst.time[:D, :]
        back_ok = direct + inst.service[None] + inst.time[:, :D].T <= late[:D, None]
        direct = np.where(back_ok, direct, np.inf).min(0)
        late[D:] = np.minimum(late[D:], np.maximum(cap[D:], direct[D:] + 1e-4))
    late_i = np.floor(late * SCALE).astype(np.int64) - 1
    max_dist = int(math.floor(inst.dist_limit * SCALE)) - 4
    kg = np.rint(inst.demand_kg).astype(np.int64)
    xy = np.rint(inst.locs * SCALE).astype(np.int64)
    depots = [Depot(x=int(xy[d, 0]), y=int(xy[d, 1])) for d in range(D)]
    clients = [Client(x=int(xy[j, 0]), y=int(xy[j, 1]), delivery=[int(kg[j - D].sum()), *map(int, kg[j - D])],
                      service_duration=int(service_i[j]), tw_early=0, tw_late=int(late_i[j]))
               for j in range(D, D + N)]
    vts = [VehicleType(num_available=N, capacity=[cfg.VEHICLE_CAPACITY, *cfg.CAT_CAPACITY], start_depot=d,
                       end_depot=d, tw_early=0, tw_late=int(late_i[d]), max_distance=max_dist) for d in range(D)]
    return ProblemData(clients, depots, vts, [dist_i], [time_i])


def pyvrp_best(inst, runtime):
    best = None
    for mode in ("distance", "thermal_cap"):
        res = pyvrp_solve(to_pyvrp(inst, mode), stop=MaxRuntime(runtime), seed=0, display=False)
        trips = [(int(r.start_depot()), [int(v) - inst.D for v in r.visits()]) for r in res.best.routes()]
        ev = evaluate_solution(inst, trips)
        if ev["feasible"] and (best is None or ev["total"] < best["total"]):
            best = ev
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--runtime", type=float, default=2.0)
    a = ap.parse_args()
    gaps = []
    for b, inst in enumerate(repo_test_set(a.n)):
        opt = evaluate_solution(inst, exact_plan(inst, "total"))["total"]
        pv = pyvrp_best(inst, a.runtime)["total"]
        gaps.append((pv / opt - 1) * 100)
        print(f"instance {b:3d}: optimum {opt:7.3f}   PyVRP {pv:7.3f}   PyVRP above optimum {gaps[-1]:5.2f}%")
    print(f"\nMean: PyVRP reference is {np.mean(gaps):.2f}% above the true optimum "
          f"(never below: {min(gaps) >= -1e-6}).")
