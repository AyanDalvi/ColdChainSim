"""
config.py - every parameter of the cold-chain simulation in one place.

Section A repeats the values used in the project report and in the project code
(routefinder-cold-chain repo). Change them only for what-if studies.
Section B holds the extra assumptions added for the simulation and the web app
(money, annual figures, the Mumbai demo). Section C controls the experiments.
"""
import os

# ---------------------------------------------------------------------------
# A. Problem model (report Chapters 3-4; repo generate.py and env.py)
# ---------------------------------------------------------------------------
CATEGORIES = ["Frozen", "Dairy", "Tropical fruit", "Vegetables"]
CARRIER = ["Cold box", "Cold box", "Crate", "Crate"]

NUM_DEPOTS = 3              # depots placed at k-means centres of the stores
NUM_STORES = 50             # dark stores, uniform in the unit square
KM_PER_UNIT = 50.0          # 1 grid unit = 50 km (report Section 3.1)
SPEED = 0.7                 # grid units per hour  -> 0.7 x 50 = 35 km/h

P_CONGESTED = 0.20          # share of directed road links that are congested
CONGESTION_RANGE = (1.4, 2.5)  # delay factor phi_ij ~ U(1.4, 2.5) on congested links

STORE_TW = (0.0, 3.0)       # [e_j, l_j] in hours; service must START before l_j (strict "<")
DEPOT_TW = (0.0, 4.6)       # van must be back at its own depot before 4.6 h (strict "<")
SERVICE_RANGE = (0.15, 0.18)  # service time per store, hours (about 9-11 min)

VEHICLE_CAPACITY = 645                  # Q, kg
CAT_CAPACITY = [75, 120, 180, 270]      # Q_c, kg (cold boxes / crates per van)

DEMAND_MEAN = [25, 40, 60, 90]          # kg per store and category
DEMAND_SD = 2.5                         # kg
DEMAND_RANGE = [(18, 30), (30, 50), (50, 70), (80, 100)]  # clip limits, kg

# Thermal spoilage penalty, Equation (3) of the paper:
# P_j = S * sum_c (m_jc / Q_c) * r_c * w_c * [1 - exp(-beta_c * max(0, c_j - T_c))]
SAFE_TIME = [1.5, 2.0, 2.6, 2.2]        # T_c, hours of safe transit
BETA = [1.8, 1.4, 0.5, 0.9]             # beta_c, spoilage sensitivity per hour
WEIGHT = [3.0, 2.0, 0.8, 1.0]           # w_c, value weight (unit cost x (1 - salvage) / base)
THERMAL_SCALE = 25.8                    # S, converts spoilage into distance units
# r_c = Q_c / Q rounded to 2 decimals, exactly as in the repo: (0.12, 0.19, 0.28, 0.42)

DIST_LIMIT_FLOOR = 2.8      # L ~ U(2 D*, max(2.8, 2 D*)), Equation (11)

# ---------------------------------------------------------------------------
# B. Extra assumptions for the simulation and the web app (editable)
# ---------------------------------------------------------------------------
COST_PER_KM_INR = 20.0      # transport cost, Rs per km (fuel + driver + wear, assumed)
# Money conversion: 1 distance unit = KM_PER_UNIT km = 50 x 20 = Rs 1,000.
# The thermal penalty is already in distance units, so it converts at the same rate.
# With S = 25.8 this implies a baseline spoilage cost of 25.8 x 1000 / 645 = Rs 40 per kg.
DEPOT_AFTER_DEADLINE = 1.6  # app: vans must be back this long after the store deadline
                            # (report: stores 3.0 h, depots 4.6 h -> 1.6 h)
WAVES_PER_DAY = 1           # replenishment waves per day
DAYS_PER_YEAR = 365

TRAFFIC_PRESETS = {         # share of congested links used by the app
    "Night / off-peak": 0.05,
    "Normal (report)": 0.20,
    "Morning peak": 0.35,
    "Monsoon / heavy jam": 0.50,
}

# ---------------------------------------------------------------------------
# C. Experiments
# ---------------------------------------------------------------------------
TEST_SEED = 1234            # same seed as the repo's test set (scripts/generate_data.py)
N_BENCHMARK = 1000          # test instances planned in step 02 (all 1,000, as in the report)
N_QUICK = 200               # python run_all.py --quick: first 200 only, for a fast check
N_WHAT_IF = 60              # instances per level in the what-if studies (step 04)
N_WHAT_IF_QUICK = 20
WHAT_IF_SEED = 2026
MILP_TIME_LIMIT = 60        # seconds per exact solve (HiGHS)

WHAT_IF_LEVELS = {
    "gel_pack": [0.6, 0.8, 1.0, 1.2, 1.4, 1.6],      # x safe time of frozen + dairy
    "traffic": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],        # share of congested links
    "depots": [1, 2, 3, 4, 5],                        # number of depots
    "frozen_box": [75, 85, 95, 105],                  # frozen capacity per van, kg
}

# Folders, as full paths, so every script works from any working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DATA_DIR = os.path.join(BASE_DIR, "data")
WEB_DIR = os.path.join(BASE_DIR, "web")
