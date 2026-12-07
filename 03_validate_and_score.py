"""
Step 3 - Check every plan with the independent validator and score it.

Reads  outputs/routes_benchmark.json
Writes outputs/scores_benchmark.csv   (one row per instance and method)
       outputs/summary_benchmark.csv  (means per method, gap to the optimum, Rs per day)
       outputs/report_comparison.csv  (report results set against the true optimum)
Run:  python 03_validate_and_score.py
"""
import json
import os

import pandas as pd

import config as cfg
from coldchain.instances import repo_test_set
from coldchain.model import evaluate_solution

# Published results of the project report (same 1,000 test instances, mean per instance)
REPORT = {
    "PyVRP reference (report)": 12.70,
    "Fine-tuned RouteFinder (report)": 13.43,
    "PyVRP distance only (report)": 15.11,
    "One store per trip (report)": 21.79,
    "Nearest neighbour (report)": 27.14,
    "Pretrained, before fine-tuning (report)": 39.33,
}

if __name__ == "__main__":
    with open(os.path.join(cfg.OUTPUT_DIR, "routes_benchmark.json")) as f:
        data = json.load(f)
    insts = repo_test_set(data["n"])
    rows, bad = [], 0
    for r in data["records"]:
        inst = insts[r["instance"]]
        ev = evaluate_solution(inst, [(h, seq) for h, seq in r["trips"]])
        bad += not ev["feasible"]
        sizes = ev["trips_by_size"]
        rows.append(dict(instance=r["instance"], method=r["method"], feasible=ev["feasible"],
                         distance=ev["distance"], penalty=ev["penalty"], total=ev["total"],
                         km=ev["km"], cost_inr=ev["cost_inr"], kg_lost=ev["kg_lost"],
                         trips=ev["num_trips"], one_stop=sizes.get(1, 0), two_stop=sizes.get(2, 0),
                         three_stop=sizes.get(3, 0), late_frozen_pct=ev["late_share"]["Frozen"],
                         late_dairy_pct=ev["late_share"]["Dairy"], seconds=r["seconds"]))
    df = pd.DataFrame(rows)
    if bad:
        raise SystemExit(f"{bad} plans failed validation - check the planners.")
    opt = df[df.method == "Optimal (spoilage-aware)"].set_index("instance")["total"]
    df["gap_pct"] = (df["total"] / df["instance"].map(opt) - 1) * 100
    df.to_csv(os.path.join(cfg.OUTPUT_DIR, "scores_benchmark.csv"), index=False)

    order = list(dict.fromkeys(df.method))
    summ = (df.groupby("method")
              .agg(distance=("distance", "mean"), penalty=("penalty", "mean"), total=("total", "mean"),
                   gap_mean_pct=("gap_pct", "mean"), gap_median_pct=("gap_pct", "median"),
                   kg_lost=("kg_lost", "mean"), cost_inr=("cost_inr", "mean"), trips=("trips", "mean"),
                   three_stop=("three_stop", "mean"), one_stop=("one_stop", "mean"),
                   late_frozen_pct=("late_frozen_pct", "mean"), seconds=("seconds", "mean"))
              .loc[order])
    summ["annual_cost_lakh_inr"] = summ["cost_inr"] * cfg.WAVES_PER_DAY * cfg.DAYS_PER_YEAR / 1e5
    summ.round(4).to_csv(os.path.join(cfg.OUTPUT_DIR, "summary_benchmark.csv"))

    opt_mean = summ.loc["Optimal (spoilage-aware)", "total"]
    comp = pd.DataFrame([dict(method="True optimum (this simulation)", mean_cost=opt_mean, above_optimum_pct=0.0)] +
                        [dict(method=k, mean_cost=v, above_optimum_pct=(v / opt_mean - 1) * 100)
                         for k, v in REPORT.items()])
    comp.round(3).to_csv(os.path.join(cfg.OUTPUT_DIR, "report_comparison.csv"), index=False)

    pd.set_option("display.width", 160)
    print(f"All {len(df)} plans passed the validator ({data['n']} instances).\n")
    if data["n"] < 1000:
        print(f"NOTE: only {data['n']} of the 1,000 test instances were planned. The report's figures are means "
              "over all 1,000,\nso the comparison below is only indicative. Run  python run_all.py  for the full set.\n")
    print(summ[["distance", "penalty", "total", "gap_mean_pct", "trips", "three_stop", "kg_lost", "seconds"]].round(3))
    print("\nReport results against the true optimum (ratio of means):")
    print(comp.round(2).to_string(index=False))
    saving = (summ.loc["Optimal, distance only", "cost_inr"] - summ.loc["Optimal (spoilage-aware)", "cost_inr"])
    print(f"\nSpoilage-aware planning saves Rs {saving:,.0f} per wave against distance-only planning, "
          f"about Rs {saving * cfg.DAYS_PER_YEAR * cfg.WAVES_PER_DAY / 1e5:,.1f} lakh a year.")
