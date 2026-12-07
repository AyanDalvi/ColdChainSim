"""Automated checks. Run:  python -m pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402
import pandas as pd  # noqa: E402

from coldchain.instances import clean_table, from_table, random_instance, repo_test_set  # noqa: E402
from coldchain.model import Instance, Params, evaluate_solution, evaluate_trip, thermal_penalty  # noqa: E402
from coldchain.planners import METHODS, exact_plan, nearest_neighbour, savings_plan  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def inst351():
    return repo_test_set(352)[351]


def test_repo_instance_matches_report(inst351):
    """Instance #351 is the report's route-map example: PyVRP found 10.93 with 23 trips."""
    ev = evaluate_solution(inst351, exact_plan(inst351, "total"))
    assert ev["feasible"]
    assert abs(ev["total"] - 10.93) < 0.005 and ev["num_trips"] == 23


def test_penalty_of_average_store_at_deadline():
    """Report: an average store served at t = 3.0 costs about 7.5 units (about 375 km)."""
    inst = Instance(np.zeros((2, 2)), 1, np.array([cfg.DEMAND_MEAN], float), np.zeros(2),
                    np.array([[0, 9], [0, 9]]), np.ones((2, 2)), 9.0)
    assert abs(float(thermal_penalty(inst, [0], [3.0])[0]) - 7.55) < 0.05
    assert float(thermal_penalty(inst, [0], [1.4])[0]) == 0.0      # before the frozen safe time


def test_no_van_holds_four_stores(inst351):
    assert inst351.max_stores_per_trip() == 3


def test_all_planners_feasible(inst351):
    for name, fn in METHODS.items():
        assert evaluate_solution(inst351, fn(inst351))["feasible"], name


def test_optimum_is_never_beaten(inst351):
    best = evaluate_solution(inst351, exact_plan(inst351, "total"))["total"]
    for name, fn in METHODS.items():
        assert evaluate_solution(inst351, fn(inst351))["total"] >= best - 1e-9, name


def test_validator_catches_broken_rules(inst351):
    trips = exact_plan(inst351, "total")
    assert not evaluate_solution(inst351, trips[1:])["feasible"]               # a store missing
    assert "vehicle capacity" in evaluate_trip(inst351, 0, list(range(4)))["broken"]   # 4 stores: over capacity
    slow = inst351.with_params(speed=0.05)                                      # 2.5 km/h: every stop is late
    assert any(b.startswith("late at") for b in evaluate_trip(slow, 0, [0])["broken"])
    far = max(range(inst351.N), key=lambda s: inst351.dist[0, inst351.node(s)])
    tight = inst351.with_params()                                               # a copy
    tight.dist_limit = 0.01                                                     # every trip is too long
    assert "trip too long" in evaluate_trip(tight, 0, [far])["broken"]
    bad = evaluate_solution(inst351, [(0, [inst351.N + 3])])                    # unknown store index
    assert not bad["feasible"] and "unknown store" in bad["problems"][0]


def test_distance_only_pays_spoilage_on_average():
    rng = np.random.default_rng(3)
    gap = []
    for _ in range(5):
        i = random_instance(rng)
        a = evaluate_solution(i, exact_plan(i, "total"))["total"]
        d = evaluate_solution(i, exact_plan(i, "distance"))["total"]
        assert d >= a - 1e-9
        gap.append(d - a)
    assert np.mean(gap) > 0


def test_fast_planner_close_to_optimum():
    rng = np.random.default_rng(5)
    for _ in range(3):
        i = random_instance(rng)
        opt = evaluate_solution(i, exact_plan(i, "total"))["total"]
        fast = evaluate_solution(i, savings_plan(i, "total"))["total"]
        assert fast <= opt * 1.08


def test_money_conversion():
    p = Params()
    assert p.inr_per_unit == 1000 and abs(p.spoilage_inr_per_kg - 40.0) < 1e-9


def test_network_table_checks():
    good = pd.read_csv(os.path.join(ROOT, "data", "mumbai_network.csv")) if os.path.exists(
        os.path.join(ROOT, "data", "mumbai_network.csv")) else None
    if good is not None:
        inst = from_table(good, speed_kmh=30)
        assert inst.D == 3 and inst.N == 30
    table = pd.DataFrame(dict(name=["W", "S1", "S2"], type=["Depot", "store", "store"], latitude=[19.0, 19.1, 19.2],
                              lon=[72.8, 72.9, "x"], frozen=[0, 20, 25], dairy=[0, 40, 40], fruit=[0, 60, 60],
                              veg=[0, 90, 90]))
    with pytest.raises(ValueError, match="lon is empty or not a number"):   # aliases accepted, bad number caught
        clean_table(table)
    with pytest.raises(ValueError, match="Missing column"):
        clean_table(table.drop(columns=["frozen"]))


def test_exact_search_too_large_falls_back():
    inst = random_instance(np.random.default_rng(1), 30, 2, demand_scale=0.3)   # tiny orders: 10 stores fit a van
    with pytest.raises(ValueError):
        exact_plan(inst)
    assert evaluate_solution(inst, savings_plan(inst))["feasible"]


def test_nearest_neighbour_finishes_in_hard_settings():
    inst = random_instance(np.random.default_rng(4), 40, 3, p_congested=0.6, store_deadline=2.0)
    try:
        assert evaluate_solution(inst, nearest_neighbour(inst))["feasible"]
    except ValueError:                       # a store that nobody can reach is reported, not looped on
        pass


def test_dashboard_runs_and_gel_packs_change_safe_time():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300).run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.metric and at.metric[0].value.startswith("Rs ")
    gel = [s for s in at.sidebar.slider if s.label.startswith("Gel")][0]
    gel.set_value(0.6).run()
    at.sidebar.button[0].click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert abs(at.session_state["inst"].params.safe_time[0] - 0.9) < 1e-9      # 1.5 h x 0.6