"""
Step 2 - Plan routes for the repo's test instances with every planner.

Saves outputs/routes_benchmark.json (one record per instance and method).
Run:  python 02_plan_routes.py            (all 1,000 instances, as in the report)
      python 02_plan_routes.py --n 200    (first 200 only, a quick check)
      python 02_plan_routes.py --workers 1  (one process, so breakpoints work in the debugger)
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import config as cfg
from coldchain.instances import repo_test_set
from coldchain.planners import METHODS

_INSTS = None


def _init(n):
    global _INSTS
    _INSTS = repo_test_set(n)


def _solve(b):
    out = []
    for method, fn in METHODS.items():
        t0 = time.perf_counter()
        trips = fn(_INSTS[b])
        out.append(dict(instance=b, method=method, seconds=round(time.perf_counter() - t0, 4),
                        trips=[[int(h), [int(s) for s in seq]] for h, seq in trips]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg.N_BENCHMARK)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    t0 = time.time()
    records = []
    if args.workers <= 1:              # one process: breakpoints work in the VS Code debugger
        _init(args.n)
        results = map(_solve, range(args.n))
        pool = None
    else:
        pool = Pool(args.workers, initializer=_init, initargs=(args.n,))
        results = pool.imap(_solve, range(args.n), chunksize=4)
    for i, rec in enumerate(results):
        records += rec
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{args.n} instances planned ({time.time() - t0:.0f} s)")
    if pool is not None:
        pool.close()
        pool.join()
    path = os.path.join(cfg.OUTPUT_DIR, "routes_benchmark.json")
    with open(path, "w") as f:
        json.dump(dict(n=args.n, seed=cfg.TEST_SEED, records=records), f)
    print(f"Saved {len(records)} plans -> outputs/routes_benchmark.json  ({time.time() - t0:.0f} s)")
