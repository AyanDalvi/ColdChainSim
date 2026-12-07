"""
Run the whole pipeline in order:
  1 scenarios -> 2 plans -> 3 validation and scores -> 4 what-if -> 5 figures -> website data

Run:  python run_all.py            all 1,000 test instances, as in the report
                                   (about 3-6 minutes on a 4-8 core laptop)
      python run_all.py --quick    first 200 instances and a smaller what-if study, for a fast
                                   check (about 1-2 minutes); keeps the website data unchanged
Works from any folder: the scripts and results are found next to this file.
"""
import os
import subprocess
import sys
import time

import config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))
quick = "--quick" in sys.argv

steps = [
    ["01_generate_scenarios.py"],
    ["02_plan_routes.py", "--n", str(cfg.N_QUICK if quick else cfg.N_BENCHMARK)],
    ["03_validate_and_score.py"],
    ["04_what_if_experiments.py", "--n", str(cfg.N_WHAT_IF_QUICK if quick else cfg.N_WHAT_IF)],
    ["05_make_figures.py"],
    ["extras/export_web_data.py"],
]
t0 = time.time()
for s in steps:
    print(f"\n=== {' '.join(s)} ===", flush=True)
    t = time.time()
    subprocess.run([sys.executable, os.path.join(HERE, s[0])] + s[1:], check=True, cwd=HERE)
    print(f"    ({time.time() - t:.0f} s)", flush=True)
print(f"\nDone in {time.time() - t0:.0f} s. Open the dashboard with:  streamlit run app.py")
if quick:
    print("Quick run: results cover the first 200 test instances only. Run  python run_all.py  for the full set.")
