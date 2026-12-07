"""
instances.py - where planning problems come from.

1. repo_test_set():  an exact copy of the repo's generator (routefinder/data/generate.py),
   so seed 1234 gives the same 1,000 test instances the report used.
2. random_instance(): the same model with any parameters changed (for what-if studies
   and the web app).
3. from_table(): a real network typed in by the user (names, latitude, longitude,
   demand per category), converted to the model's grid units.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

import config as cfg
from coldchain.model import Instance, Params


# ---------------------------------------------------------------------------
# 1. Exact copy of the repo generator (same random draws, same order)
# ---------------------------------------------------------------------------
def _repo_arrays(dataset_size, num_loc=50, num_depots=3, max_time=4.6, max_distance_limit=2.8,
                 speed=0.7):
    dark_stores = np.random.uniform(0.0, 1.0, (dataset_size, num_loc, 2))
    depots = np.zeros((dataset_size, num_depots, 2))
    for i in range(dataset_size):
        depots[i] = _kmeans2_global(dark_stores[i], num_depots)
    locs = np.concatenate([depots, dark_stores], axis=1)
    raw = []
    for mean, (lo, hi) in zip(cfg.DEMAND_MEAN, cfg.DEMAND_RANGE):
        r = np.random.normal(loc=mean, scale=2.5, size=(dataset_size, num_loc))
        raw.append(np.clip(np.round(r), lo, hi).astype(int))
    demand = np.stack(raw, -1)
    tw = np.zeros((dataset_size, num_depots + num_loc, 2))
    tw[:, :num_depots, 1] = max_time
    tw[:, num_depots:, 1] = 3
    service = 0.15 + (0.18 - 0.15) * np.random.rand(dataset_size, num_loc)
    service = np.pad(service, ((0, 0), (num_depots, 0)))
    d2s = np.linalg.norm(locs[:, :num_depots, None] - locs[:, None, num_depots:], axis=-1)
    lower = 2 * d2s.max(-1).min(-1) + 1e-6
    upper = np.maximum(max_distance_limit, lower + 1e-6)
    dist_limit = np.random.uniform(lower, np.full_like(lower, upper), (dataset_size,))
    n = num_depots + num_loc
    traffic = np.ones((dataset_size, n, n), dtype=np.float32)
    congested = np.random.choice([True, False], size=(dataset_size, n, n), p=[0.20, 0.80])
    delay = np.random.uniform(1.4, 2.5, size=(dataset_size, n, n)).astype(np.float32)
    traffic = np.where(congested, delay, traffic)
    for i in range(n):
        traffic[:, i, i] = 1.0
    # the repo stores float32; keep the same precision
    return dict(locs=locs.astype(np.float32), demand=demand, tw=tw.astype(np.float32),
                service=service.astype(np.float32), dist_limit=dist_limit.astype(np.float32),
                traffic=traffic.astype(np.float32), speed=np.float32(speed))


def _kmeans2_global(points, k):
    """scipy kmeans2(minit='++') drawing from numpy's global random state, as the repo did.
    The state is passed explicitly so a future SciPy default cannot change the test set."""
    try:
        return kmeans2(points, k, minit="++", seed=np.random.mtrand._rand)[0]
    except TypeError:                       # a SciPy without the 'seed' keyword
        return kmeans2(points, k, minit="++")[0]


def repo_test_set(n=None, seed=cfg.TEST_SEED, size=1000):
    """The repo's test set (1,000 instances, seed 1234). Returns the first n instances."""
    np.random.seed(seed)
    a = _repo_arrays(size)
    p = Params(speed=float(a["speed"]))
    out = []
    for b in range(size if n is None else n):
        out.append(Instance(a["locs"][b], cfg.NUM_DEPOTS, a["demand"][b], a["service"][b],
                            a["tw"][b], a["traffic"][b], float(a["dist_limit"][b]), p,
                            title=f"test #{b}"))
    return out


# ---------------------------------------------------------------------------
# 2. General generator for what-if studies and the app
# ---------------------------------------------------------------------------
def random_instance(rng: np.random.Generator, num_stores=cfg.NUM_STORES, num_depots=cfg.NUM_DEPOTS,
                    p_congested=cfg.P_CONGESTED, params: Params | None = None,
                    store_deadline=cfg.STORE_TW[1], depot_close=cfg.DEPOT_TW[1],
                    demand_scale=1.0, title="random") -> Instance:
    params = params or Params()
    stores = rng.uniform(0, 1, (num_stores, 2))
    depots = _kmeans_pp(stores, num_depots, rng)
    locs = np.concatenate([depots, stores])
    dem = np.stack([np.clip(np.round(rng.normal(m * demand_scale, cfg.DEMAND_SD, num_stores)),
                            lo * demand_scale, hi * demand_scale)
                    for m, (lo, hi) in zip(cfg.DEMAND_MEAN, cfg.DEMAND_RANGE)], -1)
    n = num_depots + num_stores
    tw = np.zeros((n, 2))
    tw[:num_depots, 1] = depot_close
    tw[num_depots:, 1] = store_deadline
    service = np.concatenate([np.zeros(num_depots), rng.uniform(*cfg.SERVICE_RANGE, num_stores)])
    traffic = random_traffic(rng, n, p_congested)
    L = distance_limit(locs, num_depots, rng)
    return Instance(locs, num_depots, dem, service, tw, traffic, L, params, title=title)


def random_traffic(rng, n, p_congested):
    """Delay factor per directed link: 1 (free) or U(1.4, 2.5) with probability p."""
    t = np.where(rng.random((n, n)) < p_congested, rng.uniform(*cfg.CONGESTION_RANGE, (n, n)), 1.0)
    np.fill_diagonal(t, 1.0)
    return t


def distance_limit(locs, num_depots, rng):
    """L ~ U(2 D*, max(2.8, 2 D*)): every store can be reached by a direct trip."""
    d2s = np.linalg.norm(locs[:num_depots, None] - locs[None, num_depots:], axis=-1)
    lower = 2 * d2s.max(1).min() + 1e-6
    return float(rng.uniform(lower, max(cfg.DIST_LIMIT_FLOOR, lower + 1e-6)))


def _kmeans_pp(points, k, rng, iters=50):
    """k-means++ seeding + Lloyd iterations (same idea as scipy kmeans2 minit='++')."""
    centres = [points[rng.integers(len(points))]]
    for _ in range(1, k):
        d2 = np.min(((points[:, None] - np.array(centres)[None]) ** 2).sum(-1), 1)
        centres.append(points[rng.choice(len(points), p=d2 / d2.sum())])
    c = np.array(centres)
    for _ in range(iters):
        lab = ((points[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        new = np.array([points[lab == h].mean(0) if (lab == h).any() else c[h] for h in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return c


# ---------------------------------------------------------------------------
# 3. Real network from a table (lat/lon) -> grid units
# ---------------------------------------------------------------------------
def latlon_to_km(lat, lon, lat0, lon0):
    """Flat-earth projection, accurate to well under 1% across a city."""
    x = (np.asarray(lon) - lon0) * 111.320 * np.cos(np.radians(lat0))
    y = (np.asarray(lat) - lat0) * 110.574
    return np.stack([x, y], -1)


TABLE_COLUMNS = ["name", "type", "lat", "lon", "frozen", "dairy", "fruit", "vegetables", "service_min"]
_ALIASES = {"latitude": "lat", "longitude": "lon", "lng": "lon", "long": "lon", "fruits": "fruit",
            "tropical fruit": "fruit", "tropical_fruit": "fruit", "vegetable": "vegetables", "veg": "vegetables",
            "service": "service_min", "service (min)": "service_min", "kind": "type"}


def clean_table(df: pd.DataFrame) -> pd.DataFrame:
    """Check a network table and return a clean copy; raise ValueError with plain-language
    reasons (missing columns, empty or non-numeric cells, impossible values)."""
    df = df.copy()
    df.columns = [_ALIASES.get(str(c).replace("\ufeff", "").strip().lower(),
                               str(c).replace("\ufeff", "").strip().lower()) for c in df.columns]
    missing = [c for c in TABLE_COLUMNS[:8] if c not in df.columns]
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(missing) + ". Needed: " + ", ".join(TABLE_COLUMNS[:8])
                         + " (service_min is optional).")
    df = df.dropna(how="all")
    df["name"] = df["name"].astype(str).str.strip()
    df["type"] = df["type"].astype(str).str.strip().str.lower()
    problems = []
    wrong_type = df.loc[~df["type"].isin(["depot", "store"]), "name"].tolist()
    if wrong_type:
        problems.append("type must be 'depot' or 'store' for: " + ", ".join(wrong_type[:5]))
    num_cols = ["lat", "lon", "frozen", "dairy", "fruit", "vegetables"] + (["service_min"] if "service_min" in df else [])
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        bad = df.loc[df[c].isna(), "name"].tolist()
        if bad and not (c == "service_min"):
            problems.append(f"{c} is empty or not a number for: " + ", ".join(bad[:5]))
    if "service_min" in df:
        df.loc[df["type"] == "depot", "service_min"] = 0.0
        if df["service_min"].isna().any():
            df["service_min"] = df["service_min"].fillna(df["service_min"].median() if df["service_min"].notna().any()
                                                         else 10.0)
    if df["lat"].abs().gt(90).any() or df["lon"].abs().gt(180).any():
        problems.append("lat must be between -90 and 90 and lon between -180 and 180 (decimal degrees)")
    if (df[["frozen", "dairy", "fruit", "vegetables"]] < 0).any().any():
        problems.append("orders cannot be negative")
    if df["name"].duplicated().any():
        problems.append("names must be unique; repeated: " + ", ".join(df.loc[df["name"].duplicated(), "name"][:5]))
    if not (df["type"] == "depot").any() or not (df["type"] == "store").any():
        problems.append("the table needs at least one depot and one store")
    if problems:
        raise ValueError("; ".join(problems) + ".")
    return df


def from_table(df: pd.DataFrame, speed_kmh=35.0, p_congested=cfg.P_CONGESTED, seed=7,
               store_deadline=cfg.STORE_TW[1], depot_close=cfg.DEPOT_TW[1],
               dist_limit_km=None, params: Params | None = None, title="real network") -> Instance:
    """df columns: name, type ('depot' or 'store'), lat, lon, frozen, dairy, fruit, vegetables.
    Optional column service_min (minutes). Depots first in the result. Invalid tables raise
    ValueError (see clean_table)."""
    params = params or Params()
    km = params.km_per_unit
    df = clean_table(df)
    dep = df[df["type"] == "depot"]
    sto = df[df["type"] == "store"]
    allrows = pd.concat([dep, sto])
    lat0, lon0 = allrows["lat"].mean(), allrows["lon"].mean()
    xy_km = latlon_to_km(allrows["lat"].values, allrows["lon"].values, lat0, lon0)
    locs = (xy_km - xy_km.min(0)) / km                     # grid units, origin at the corner
    D, N = len(dep), len(sto)
    demand = sto[["frozen", "dairy", "fruit", "vegetables"]].to_numpy(float)
    rng = np.random.default_rng(seed)
    if "service_min" in sto:
        service = np.concatenate([np.zeros(D), sto["service_min"].to_numpy(float) / 60])
    else:
        service = np.concatenate([np.zeros(D), rng.uniform(*cfg.SERVICE_RANGE, N)])
    tw = np.zeros((D + N, 2))
    tw[:D, 1] = depot_close
    tw[D:, 1] = store_deadline
    traffic = random_traffic(rng, D + N, p_congested)
    if dist_limit_km is None:
        L = distance_limit(locs, D, rng)
    else:
        L = dist_limit_km / km
    params = Params(**{**params.__dict__, "speed": speed_kmh / km})
    return Instance(locs, D, demand, service, tw, traffic, L, params,
                    names=list(allrows["name"]), latlon=allrows[["lat", "lon"]].to_numpy(float),
                    title=title)
