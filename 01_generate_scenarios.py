"""
Step 1 - Generate the scenarios.

  data/test_set_seed1234.npz   the repo's 1,000 test instances (same seed, same generator)
  data/mumbai_network.csv      a hypothetical Mumbai network: 3 warehouses + 30 dark stores
                               (approximate neighbourhood coordinates; demands drawn from
                               the report's distributions). Edit it to try your own network.
Run:  python 01_generate_scenarios.py
"""
import os

import numpy as np
import pandas as pd

import config as cfg
from coldchain.instances import _repo_arrays

MUMBAI = [  # name, type, lat, lon  (approximate, for demonstration only)
    ("DC Andheri East", "depot", 19.1150, 72.8700),
    ("DC Wadala", "depot", 19.0200, 72.8650),
    ("DC Turbhe", "depot", 19.0760, 73.0170),
    ("Colaba", "store", 18.9067, 72.8147), ("Churchgate", "store", 18.9322, 72.8264),
    ("Byculla", "store", 18.9790, 72.8340), ("Worli", "store", 19.0000, 72.8150),
    ("Lower Parel", "store", 18.9950, 72.8300), ("Dadar", "store", 19.0180, 72.8430),
    ("Matunga", "store", 19.0270, 72.8570), ("Sion", "store", 19.0400, 72.8620),
    ("Bandra West", "store", 19.0596, 72.8295), ("Santacruz", "store", 19.0810, 72.8410),
    ("Juhu", "store", 19.1075, 72.8263), ("Versova", "store", 19.1350, 72.8150),
    ("Andheri West", "store", 19.1360, 72.8296), ("Goregaon", "store", 19.1640, 72.8490),
    ("Malad", "store", 19.1870, 72.8480), ("Kandivali", "store", 19.2050, 72.8520),
    ("Borivali", "store", 19.2290, 72.8570), ("Kurla", "store", 19.0726, 72.8845),
    ("Chembur", "store", 19.0622, 72.9005), ("Ghatkopar", "store", 19.0860, 72.9080),
    ("Vikhroli", "store", 19.1110, 72.9280), ("Powai", "store", 19.1176, 72.9060),
    ("Bhandup", "store", 19.1430, 72.9380), ("Mulund", "store", 19.1720, 72.9560),
    ("Thane", "store", 19.2183, 72.9781), ("Airoli", "store", 19.1570, 72.9990),
    ("Vashi", "store", 19.0771, 72.9986), ("Nerul", "store", 19.0330, 73.0180),
    ("Belapur", "store", 19.0230, 73.0390), ("Kharghar", "store", 19.0470, 73.0700),
]


def make_mumbai(seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for name, kind, lat, lon in MUMBAI:
        if kind == "store":
            d = [int(np.clip(round(rng.normal(m, cfg.DEMAND_SD)), lo, hi))
                 for m, (lo, hi) in zip(cfg.DEMAND_MEAN, cfg.DEMAND_RANGE)]
            svc = round(rng.uniform(9, 11), 1)
        else:
            d, svc = [0, 0, 0, 0], 0
        rows.append(dict(name=name, type=kind, lat=lat, lon=lon, frozen=d[0], dairy=d[1],
                         fruit=d[2], vegetables=d[3], service_min=svc))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs(cfg.DATA_DIR, exist_ok=True)
    np.random.seed(cfg.TEST_SEED)
    arrays = _repo_arrays(1000)
    np.savez_compressed(os.path.join(cfg.DATA_DIR, "test_set_seed1234.npz"), **arrays)
    print("Saved 1,000 test instances  -> data/test_set_seed1234.npz")
    df = make_mumbai()
    df.to_csv(os.path.join(cfg.DATA_DIR, "mumbai_network.csv"), index=False)
    print(f"Saved Mumbai demo network   -> data/mumbai_network.csv "
          f"({(df.type == 'depot').sum()} warehouses, {(df.type == 'store').sum()} stores)")
