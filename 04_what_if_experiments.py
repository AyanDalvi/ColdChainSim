"""
Step 4 - What-if experiments: practical questions a cold-chain manager would ask.

  gel_pack    Better or worse gel packs: safe time of frozen + dairy x 0.6 ... 1.6
  traffic     More congestion: share of jammed road links 0% ... 50%
  depots      Network design: 1 ... 5 warehouses
  frozen_box  Extra frozen boxes per van: 75 ... 105 kg of frozen space

For every level, the same base instances are solved twice with the exact planner:
spoilage-aware (the project's objective) and distance-only (a conventional planner).
Writes outputs/what_if_results.csv.  Run:  python 04_what_if_experiments.py  [--n 60] [--workers 4]
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as cfg
from coldchain.instances import _kmeans_pp, distance_limit, random_instance, random_traffic
from coldchain.model import Instance, evaluate_solution
from coldchain.planners import exact_plan


def base_instances(n, seed=cfg.WHAT_IF_SEED):
    rng = np.random.default_rng(seed)
    return [random_instance(rng, title=f"what-if #{i}") for i in range(n)]


def variant(inst: Instance, study: str, level, seed: int) -> Instance:
    """The same stores and demands with one factor changed."""
    p = inst.params
    if study == "gel_pack":
        T = list(p.safe_time)
        T[0], T[1] = T[0] * level, T[1] * level          # frozen and dairy ride in gel-pack boxes
        return inst.with_params(safe_time=tuple(T))
    if study == "frozen_box":
        caps = list(p.cat_capacity)
        caps[0] = level
        return inst.with_params(cat_capacity=tuple(caps))
    rng = np.random.default_rng(seed)
    if study == "traffic":
        traffic = random_traffic(rng, inst.D + inst.N, level)
        return Instance(inst.locs, inst.D, inst.demand_kg, inst.service, inst.tw, traffic,
                        inst.dist_limit, p, title=inst.title)
    if study == "depots":
        stores = inst.locs[inst.D:]
        depots = _kmeans_pp(stores, level, rng)
        locs = np.concatenate([depots, stores])
        tw = np.concatenate([np.tile([0, cfg.DEPOT_TW[1]], (level, 1)), inst.tw[inst.D:]])
        service = np.concatenate([np.zeros(level), inst.service[inst.D:]])
        traffic = random_traffic(rng, level + inst.N, cfg.P_CONGESTED)
        return Instance(locs, level, inst.demand_kg, service, tw, traffic,
                        distance_limit(locs, level, rng), p, title=inst.title)
    raise ValueError(study)


def run_one(args):
    study, level, i, inst = args
    v = variant(inst, study, level, seed=1000 * i + 7)
    rows = []
    for objective, label in (("total", "Spoilage-aware optimum"), ("distance", "Distance-only optimum")):
        ev = evaluate_solution(v, exact_plan(v, objective))
        assert ev["feasible"], ev["problems"]
        s = ev["trips_by_size"]
        rows.append(dict(study=study, level=level, instance=i, planner=label, distance=ev["distance"],
                         penalty=ev["penalty"], total=ev["total"], cost_inr=ev["cost_inr"],
                         kg_lost=ev["kg_lost"], trips=ev["num_trips"], three_stop=s.get(3, 0),
                         km=ev["km"]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg.N_WHAT_IF, help="instances per level")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    t0 = time.time()
    bases = base_instances(args.n)
    jobs = [(study, level, i, inst) for study, levels in cfg.WHAT_IF_LEVELS.items()
            for level in levels for i, inst in enumerate(bases)]
    rows = []
    if args.workers <= 1:               # one process: breakpoints work in the VS Code debugger
        results, pool = map(run_one, jobs), None
    else:
        pool = Pool(args.workers)
        results = pool.imap_unordered(run_one, jobs, chunksize=8)
    for k, r in enumerate(results):
        rows += r
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(jobs)} solved ({time.time() - t0:.0f} s)")
    if pool is not None:
        pool.close()
        pool.join()
    df = pd.DataFrame(rows).sort_values(["study", "level", "instance", "planner"])
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(cfg.OUTPUT_DIR, "what_if_results.csv"), index=False)
    summ = df.groupby(["study", "level", "planner"])[["total", "penalty", "kg_lost", "trips", "three_stop"]].mean()
    print(summ.round(3).to_string())
    print(f"Saved outputs/what_if_results.csv ({len(jobs)} instance-levels, {args.n} instances per level, "
          f"{time.time() - t0:.0f} s)")
