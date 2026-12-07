"""
Write web/data.js for the showcase website: two preset networks with their exact optimum,
and the research findings from steps 3 and 4.  Run after run_all.py:
    python extras/export_web_data.py           (needs results for all 1,000 test instances)
    python extras/export_web_data.py --force   (write it even from a quick run)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402
from coldchain.instances import from_table, repo_test_set  # noqa: E402
from coldchain.model import evaluate_solution  # noqa: E402
from coldchain.planners import exact_plan, savings_plan  # noqa: E402

OUT = cfg.OUTPUT_DIR


def pack(inst, latlon=None):
    names = inst.names or [inst.node_name(j) for j in range(inst.D + inst.N)]
    d = dict(D=inst.D, locs=np.round(inst.locs, 7).tolist(), dem=inst.demand_kg.astype(int).tolist(),
             svc=[round(float(x), 7) for x in inst.service], traffic=[round(float(x), 7) for x in inst.traffic.ravel()],
             L=round(float(inst.dist_limit), 7), names=names)
    if latlon is not None:
        d["latlon"] = np.round(latlon, 5).tolist()
    return d


def rounded(inst):
    """Re-build the instance from the rounded numbers the website will use."""
    from coldchain.model import Instance
    p = pack(inst)
    n = p["D"] + len(p["dem"])
    return Instance(np.array(p["locs"]), p["D"], np.array(p["dem"], float), np.array(p["svc"]),
                    inst.tw, np.array(p["traffic"]).reshape(n, n), p["L"], inst.params, inst.names, inst.latlon)


def preset(inst, speed_kmh, label, latlon=None):
    r = rounded(inst)
    opt = exact_plan(r, "total")
    fast = savings_plan(r, "total")
    e_opt, e_fast = evaluate_solution(r, opt), evaluate_solution(r, fast)
    return dict(label=label, speedKmh=speed_kmh, data=pack(r, latlon),
                optimum=[[int(h), [int(s) for s in seq]] for h, seq in opt],
                check=dict(optimum_total=round(float(e_opt["total"]), 6), fast_total=round(float(e_fast["total"]), 6)))


if __name__ == "__main__":
    sc = pd.read_csv(os.path.join(OUT, "scores_benchmark.csv"))
    if sc.instance.nunique() < 1000 and "--force" not in sys.argv:
        print(f"Kept the existing web/data.js: the results cover {sc.instance.nunique()} of the 1,000 test "
              "instances, so the website would mix them with the report's 1,000-instance figures.\n"
              "Run  python run_all.py  (full set) to refresh it, or add --force.")
        sys.exit(0)
    t351 = repo_test_set(352)[351]
    mum = from_table(pd.read_csv(os.path.join(cfg.DATA_DIR, "mumbai_network.csv")), speed_kmh=30,
                     title="Mumbai demo")
    presets = dict(test351=preset(t351, 35, "Report test instance #351"),
                   mumbai=preset(mum, 30, "Mumbai demo network", mum.latlon))
    comp = pd.read_csv(os.path.join(OUT, "report_comparison.csv"))
    summ = pd.read_csv(os.path.join(OUT, "summary_benchmark.csv"), index_col=0)
    wi = pd.read_csv(os.path.join(OUT, "what_if_results.csv"))
    wim = (wi.groupby(["study", "level", "planner"])[["total", "distance", "penalty", "kg_lost", "trips", "three_stop"]]
             .mean().round(4).reset_index())
    fast_gap = sc[sc.method == "Fast planner (spoilage-aware)"]["gap_pct"]
    findings = dict(
        report=comp.round(4).to_dict("records"),
        planners=summ.reset_index().round(4).to_dict("records"),
        whatif=wim.to_dict("records"),
        fastGap=dict(mean=round(float(fast_gap.mean()), 3), median=round(float(fast_gap.median()), 3),
                     p90=round(float(fast_gap.quantile(0.9)), 3)),
        n=int(sc.instance.nunique()), nWhatIf=int(wi.instance.nunique()))
    os.makedirs(cfg.WEB_DIR, exist_ok=True)
    path = os.path.join(cfg.WEB_DIR, "data.js")
    with open(path, "w", encoding="utf-8") as f:
        f.write("window.CC_DATA = " + json.dumps(dict(presets=presets, findings=findings), separators=(",", ":")) + ";\n")
    print("Wrote web/data.js", os.path.getsize(path) // 1024, "KB")
    for k, v in presets.items():
        print(k, v["check"])
