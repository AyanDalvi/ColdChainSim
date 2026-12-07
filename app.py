"""
Cold-Chain Route Planner - Streamlit dashboard.

Run:  streamlit run app.py
Enter a network (random city, a report test instance, the Mumbai demo or your own CSV),
set the vans, gel packs, traffic and costs, and the app plans the routes with the chosen
planners, checks every plan with the validator and shows the map, costs and what-ifs.
"""
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # find config.py and coldchain/
import config as cfg  # noqa: E402
from coldchain.instances import TABLE_COLUMNS, from_table, random_instance, random_traffic, repo_test_set  # noqa: E402
from coldchain.model import Instance, Params, evaluate_solution, evaluate_trip, thermal_penalty  # noqa: E402
from coldchain.planners import METHODS, savings_plan  # noqa: E402
from coldchain.plots import CAT_COLOURS, plotly_routes, thermal_curves  # noqa: E402

st.set_page_config(page_title="Cold-Chain Route Planner", layout="wide")


# ---------------------------------------------------------------------------
# Cached builders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_test_instance(idx):
    return repo_test_set(idx + 1)[idx]


@st.cache_data(show_spinner=False)
def mumbai_table():
    path = os.path.join(cfg.DATA_DIR, "mumbai_network.csv")
    if not os.path.exists(path):
        import importlib
        df = importlib.import_module("01_generate_scenarios").make_mumbai()
        os.makedirs(cfg.DATA_DIR, exist_ok=True)
        df.to_csv(path, index=False)
    return pd.read_csv(path)


def run_planner(inst, method):
    """The chosen planner; if the exact search is too large here, the fast planner instead."""
    try:
        return METHODS[method](inst), None
    except ValueError as e:
        objective = "distance" if "distance" in method else "total"
        return savings_plan(inst, objective), f"{method}: {e} Used the fast planner instead."


def read_uploaded_csv(up):
    """Read an uploaded CSV: comma or semicolon separated, UTF-8 (with or without BOM) or Windows encoding."""
    for enc in ("utf-8-sig", "cp1252"):
        try:
            up.seek(0)
            return pd.read_csv(up, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
        except Exception as e:                                  # not a readable table
            st.sidebar.error(f"Could not read the file as CSV: {e}")
            return None
    st.sidebar.error("Could not read the file: save it from Excel as 'CSV UTF-8 (Comma delimited)'.")
    return None


def unreachable(inst):
    """Stores that no van can serve in time even on a direct trip."""
    return [inst.node_name(inst.node(s)) for s in range(inst.N)
            if not any(evaluate_trip(inst, h, [s])["feasible"] for h in range(inst.D))]


def inr(x):
    return f"Rs {x:,.0f}"


# ---------------------------------------------------------------------------
# Sidebar: inputs
# ---------------------------------------------------------------------------
st.sidebar.title("Cold-Chain Route Planner")
st.sidebar.caption("VJTI B.Tech project R5PE4801P - simulation of the multi-depot cold-chain model")

st.sidebar.header("1. Network")
source = st.sidebar.radio("Where do the stores come from?",
                          ["Random city (report model)", "Report test instance", "Mumbai demo", "Upload CSV"])
num_stores = num_depots = seed = test_idx = None
table = None
if source == "Random city (report model)":
    num_stores = st.sidebar.slider("Dark stores", 10, 80, cfg.NUM_STORES, 5)
    num_depots = st.sidebar.slider("Warehouses (depots)", 1, 5, cfg.NUM_DEPOTS)
    seed = st.sidebar.number_input("Random seed", 0, 99999, 42)
elif source == "Report test instance":
    test_idx = st.sidebar.number_input("Test instance (0-999)", 0, 999, 351)
elif source == "Mumbai demo":
    table = mumbai_table()
else:
    up = st.sidebar.file_uploader("CSV with columns: " + ", ".join(TABLE_COLUMNS), type="csv")
    template = mumbai_table().head(8).to_csv(index=False).encode()
    st.sidebar.download_button("Download a template CSV", template, "network_template.csv", "text/csv")
    if up is not None:
        table = read_uploaded_csv(up)

st.sidebar.header("2. Vans")
Q = st.sidebar.number_input("Van capacity (kg)", 200, 2000, cfg.VEHICLE_CAPACITY, 5)
c1, c2 = st.sidebar.columns(2)
cap_f = c1.number_input("Frozen box (kg)", 10, 500, cfg.CAT_CAPACITY[0], 5)
cap_d = c2.number_input("Dairy box (kg)", 10, 500, cfg.CAT_CAPACITY[1], 5)
cap_t = c1.number_input("Fruit crates (kg)", 10, 800, cfg.CAT_CAPACITY[2], 5)
cap_v = c2.number_input("Veg crates (kg)", 10, 800, cfg.CAT_CAPACITY[3], 5)
speed_kmh = st.sidebar.slider("Average speed without traffic (km/h)", 15, 60,
                              30 if source in ("Mumbai demo", "Upload CSV") else 35)

st.sidebar.header("3. Cold chain")
gel = st.sidebar.slider("Gel-pack hold time (x report value)", 0.5, 2.0, 1.0, 0.1,
                        help="Multiplies the safe time of frozen and dairy goods, which ride in gel-pack cold boxes.")
with st.sidebar.expander("Safe time and sensitivity per category"):
    st.caption("Safe time T before the gel-pack multiplier (report values); beta = how fast value is lost after T.")
    base_safe, beta = [], []
    for c, name in enumerate(cfg.CATEGORIES):
        a, b = st.columns(2)
        base_safe.append(a.number_input(f"{name} T (h)", 0.1, 8.0, float(cfg.SAFE_TIME[c]), 0.1, key=f"T{c}"))
        beta.append(b.number_input(f"{name} beta", 0.05, 5.0, float(cfg.BETA[c]), 0.05, key=f"b{c}"))
safe = [t * gel if c < 2 else t for c, t in enumerate(base_safe)]      # gel packs: frozen and dairy
deadline = st.sidebar.slider("Store delivery deadline (h after dispatch)", 1.5, 6.0, cfg.STORE_TW[1], 0.1,
                             help=f"Vans must be back at their warehouse {cfg.DEPOT_AFTER_DEADLINE} h after the "
                                  "store deadline (report: 3.0 h and 4.6 h).")
depot_close = max(cfg.DEPOT_TW[1], deadline + cfg.DEPOT_AFTER_DEADLINE)

st.sidebar.header("4. Traffic")
preset = st.sidebar.selectbox("Traffic situation", list(cfg.TRAFFIC_PRESETS), index=1)
p_cong = st.sidebar.slider("Share of jammed road links", 0.0, 0.8, cfg.TRAFFIC_PRESETS[preset], 0.05)

st.sidebar.header("5. Costs")
cost_km = st.sidebar.number_input("Transport cost (Rs per km)", 5.0, 100.0, cfg.COST_PER_KM_INR, 1.0)

st.sidebar.header("6. Planners")
methods = st.sidebar.multiselect("Compare", list(METHODS),
                                 default=["Optimal (spoilage-aware)", "Optimal, distance only",
                                          "Fast planner (spoilage-aware)", "Nearest neighbour"])
go_btn = st.sidebar.button("Plan routes", type="primary", width="stretch")


# ---------------------------------------------------------------------------
# Build the instance from the inputs
# ---------------------------------------------------------------------------
def build_instance():
    params = Params(speed=speed_kmh / cfg.KM_PER_UNIT, vehicle_capacity=Q,
                    cat_capacity=(cap_f, cap_d, cap_t, cap_v), safe_time=tuple(safe), beta=tuple(beta),
                    cost_per_km=cost_km)
    if source == "Random city (report model)":
        rng = np.random.default_rng(int(seed))
        inst = random_instance(rng, num_stores, num_depots, p_cong, params, store_deadline=deadline,
                               depot_close=depot_close, title=f"Random city (seed {seed})")
    elif source == "Report test instance":
        base = load_test_instance(int(test_idx))
        tw = base.tw.copy()
        tw[base.D:, 1] = deadline
        tw[:base.D, 1] = depot_close
        traffic = base.traffic if abs(p_cong - cfg.P_CONGESTED) < 1e-9 else \
            random_traffic(np.random.default_rng(int(test_idx)), base.D + base.N, p_cong)
        inst = Instance(base.locs, base.D, base.demand_kg, base.service, tw, traffic, base.dist_limit, params,
                        title=f"Report test instance #{test_idx}")
    else:
        if table is None:
            return None
        try:
            inst = from_table(table, speed_kmh=speed_kmh, p_congested=p_cong, store_deadline=deadline,
                              depot_close=depot_close, params=params, title=source)
        except (ValueError, KeyError) as e:
            st.error(f"Please fix the network table: {e}")
            st.stop()
    return inst


if source == "Mumbai demo":
    with st.expander("Edit the Mumbai network (hypothetical stores near real neighbourhoods)"):
        table = st.data_editor(table, num_rows="dynamic", width="stretch")

inst = build_instance()
key = (source, num_stores, num_depots, seed, test_idx, Q, cap_f, cap_d, cap_t, cap_v, speed_kmh, gel, tuple(safe),
       tuple(beta), deadline, p_cong, cost_km, tuple(methods),
       None if table is None else pd.util.hash_pandas_object(table).sum())

if go_btn or ("result" not in st.session_state and inst is not None):
    if inst is None:
        st.warning("Upload a CSV first.")
        st.stop()
    bad = unreachable(inst)
    if bad:
        st.error(f"{len(bad)} store(s) cannot be served in time from any warehouse, even by a direct trip: "
                 f"{', '.join(bad[:10])}{' ...' if len(bad) > 10 else ''}. Raise the speed or the store deadline, "
                 "or reduce the order (or enlarge the van boxes).")
        st.stop()
    res, notes = {}, []
    with st.spinner("Planning routes and checking every plan..."):
        for m in methods or ["Optimal (spoilage-aware)"]:
            trips, note = run_planner(inst, m)
            if note:
                notes.append(note)
            res[m] = (trips, evaluate_solution(inst, trips))
    st.session_state.update(result=res, inst=inst, key=key, notes=notes)

if "result" not in st.session_state:
    st.info("Set the inputs on the left and press **Plan routes**.")
    st.stop()

res, inst = st.session_state.result, st.session_state.inst
if st.session_state.key != key:
    st.warning("Inputs changed - press **Plan routes** to update the results.")
for n in st.session_state.notes:
    st.info(n)
P = inst.params

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
st.title("Cold-Chain Route Planner")
st.caption(f"{inst.title}: {inst.D} warehouses, {inst.N} dark stores, "
           f"van {P.vehicle_capacity:.0f} kg, {p_cong:.0%} of links jammed, Rs {P.cost_per_km:.0f}/km")
tab_plan, tab_cmp, tab_what, tab_model, tab_find, tab_about = st.tabs(
    ["Route plan", "Compare planners", "What-if", "Spoilage model", "Research findings", "About"])

with tab_plan:
    method = st.selectbox("Show the plan of", list(res), index=0)
    trips, ev = res[method]
    k = st.columns(6)
    k[0].metric("Total cost", inr(ev["cost_inr"]))
    k[1].metric("Distance", f"{ev['km']:,.0f} km")
    k[2].metric("Spoilage cost", inr(ev["spoilage_inr"]))
    k[3].metric("Goods lost", f"{ev['kg_lost']:.1f} kg")
    k[4].metric("Trips (vans)", ev["num_trips"])
    k[5].metric("Frozen late", f"{ev['late_share']['Frozen']:.0f}% of stores")
    st.success("Validator: every store served once; capacity, deadlines, depot return and trip length all hold."
               if ev["feasible"] else "Validator found problems: " + "; ".join(ev["problems"][:5]))
    left, right = st.columns([3, 2])
    left.plotly_chart(plotly_routes(inst, trips), width="stretch")
    rows = []
    for i, e in enumerate(ev["trips"]):
        load = e["load"]
        rows.append({"Trip": i + 1, "From": inst.node_name(e["depot"]),
                     "Stops": " > ".join(inst.node_name(inst.node(s)) for s in e["stores"]),
                     "km": round(e["distance"] * P.km_per_unit, 1),
                     "Last drop (h)": round(float(e["ends"].max()), 2), "Back (h)": round(e["return_time"], 2),
                     "Frozen kg": int(load[0]), "Dairy kg": int(load[1]), "Fruit kg": int(load[2]),
                     "Veg kg": int(load[3]), "Spoilage Rs": round(e["penalty"] * P.inr_per_unit)})
    trip_df = pd.DataFrame(rows)
    right.dataframe(trip_df, hide_index=True, width="stretch", height=520)
    right.download_button("Download trip sheet (CSV)", trip_df.to_csv(index=False).encode(), "trip_sheet.csv")
    st.caption("Legs are drawn as straight lines between stops; the model uses straight-line distance with "
               "traffic delay factors, not a road network.")

with tab_cmp:
    cmp = pd.DataFrame([{"Planner": m, "Transport Rs": e["transport_inr"], "Spoilage Rs": e["spoilage_inr"],
                         "Total Rs": e["cost_inr"], "km": e["km"], "Goods lost kg": e["kg_lost"],
                         "Trips": e["num_trips"], "3-store trips": e["trips_by_size"].get(3, 0),
                         "Frozen late %": e["late_share"]["Frozen"]} for m, (_, e) in res.items()])
    cmp = cmp.sort_values("Total Rs")
    best = cmp["Total Rs"].min()
    cmp["Above best %"] = (cmp["Total Rs"] / best - 1) * 100
    fig = go.Figure()
    fig.add_bar(y=cmp.Planner, x=cmp["Transport Rs"], orientation="h", name="Transport", marker_color="#a0aec0")
    fig.add_bar(y=cmp.Planner, x=cmp["Spoilage Rs"], orientation="h", name="Spoilage", marker_color="#fc8181")
    fig.update_layout(barmode="stack", height=60 + 55 * len(cmp), margin=dict(l=10, r=10, t=10, b=10),
                      yaxis=dict(autorange="reversed"), xaxis_title="Cost per delivery wave (Rs)",
                      legend=dict(orientation="h"), plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(cmp.round(1), hide_index=True, width="stretch")
    if "Optimal (spoilage-aware)" in res and "Optimal, distance only" in res:
        d = res["Optimal, distance only"][1]["cost_inr"] - res["Optimal (spoilage-aware)"][1]["cost_inr"]
        st.info(f"Planning for distance alone costs {inr(d)} more per wave on this network, about "
                f"Rs {d * cfg.DAYS_PER_YEAR * cfg.WAVES_PER_DAY / 1e5:,.1f} lakh a year "
                f"({cfg.WAVES_PER_DAY} wave a day, {cfg.DAYS_PER_YEAR} days).")

with tab_what:
    st.write("Change one factor on the current network and re-plan with the exact spoilage-aware and "
             "distance-only planners.")
    factor = st.selectbox("Factor", ["Gel-pack hold time (x)", "Share of jammed links", "Frozen box (kg)",
                                     "Average speed (km/h)", "Store deadline (h)"])
    grid = {"Gel-pack hold time (x)": [0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
            "Share of jammed links": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "Frozen box (kg)": [60, 75, 90, 105, 120],
            "Average speed (km/h)": [20, 25, 30, 35, 40, 45],
            "Store deadline (h)": [2.0, 2.5, 3.0, 3.5, 4.0]}[factor]
    if st.button("Run what-if"):
        out, skipped = [], []
        bar = st.progress(0.0)
        for i, v in enumerate(grid):
            if factor.startswith("Gel"):
                T = list(inst.params.safe_time)
                T[0], T[1] = base_safe[0] * v, base_safe[1] * v
                x = inst.with_params(safe_time=tuple(T))
            elif factor.startswith("Share"):
                x = Instance(inst.locs, inst.D, inst.demand_kg, inst.service, inst.tw,
                             random_traffic(np.random.default_rng(5), inst.D + inst.N, v), inst.dist_limit,
                             inst.params, inst.names, inst.latlon, inst.title)
            elif factor.startswith("Frozen"):
                caps = list(inst.params.cat_capacity)
                caps[0] = v
                x = inst.with_params(cat_capacity=tuple(caps))
            elif factor.startswith("Average"):
                x = inst.with_params(speed=v / cfg.KM_PER_UNIT)
            else:
                tw = inst.tw.copy()
                tw[inst.D:, 1] = v
                tw[:inst.D, 1] = max(cfg.DEPOT_TW[1], v + cfg.DEPOT_AFTER_DEADLINE)
                x = Instance(inst.locs, inst.D, inst.demand_kg, inst.service, tw, inst.traffic, inst.dist_limit,
                             inst.params, inst.names, inst.latlon, inst.title)
            if unreachable(x):                                   # this level leaves some store unservable
                skipped.append(v)
                bar.progress((i + 1) / len(grid))
                continue
            for obj, lab in (("total", "Spoilage-aware"), ("distance", "Distance-only")):
                t, _ = run_planner(x, "Optimal (spoilage-aware)" if obj == "total" else "Optimal, distance only")
                e = evaluate_solution(x, t)
                out.append(dict(value=v, planner=lab, transport=e["transport_inr"], spoilage=e["spoilage_inr"],
                                total=e["cost_inr"], kg_lost=e["kg_lost"], trips=e["num_trips"]))
            bar.progress((i + 1) / len(grid))
        if skipped:
            st.warning("No feasible plan at " + ", ".join(str(v) for v in skipped) + ": some stores cannot be "
                       "served in time at that setting, so it is left out.")
        w = pd.DataFrame(out) if out else None
        if w is not None:
            a, d = w[w.planner == "Spoilage-aware"], w[w.planner == "Distance-only"]
            fig = go.Figure()
            fig.add_scatter(x=a.value, y=a.transport, stackgroup="one", name="Optimum: transport", line_color="#a0aec0")
            fig.add_scatter(x=a.value, y=a.spoilage, stackgroup="one", name="Optimum: spoilage", line_color="#fc8181")
            fig.add_scatter(x=d.value, y=d.total, name="Distance-only plan: total", line=dict(color="#2d3748", dash="dash"))
            fig.update_layout(height=420, xaxis_title=factor, yaxis_title="Cost per wave (Rs)", plot_bgcolor="white",
                              legend=dict(orientation="h"))
            st.plotly_chart(fig, width="stretch")
            st.dataframe(w.round(1), hide_index=True, width="stretch")

with tab_model:
    st.write("Spoilage model of the project (Equation 3): no loss until the safe time T, then the lost share "
             "grows as 1 - exp(-beta (t - T)) and levels off.")
    t, f = thermal_curves(P, tmax=max(4.0, deadline + 1))
    fig = go.Figure()
    for c in range(4):
        fig.add_scatter(x=t, y=f[:, c] * 100, name=f"{cfg.CATEGORIES[c]} (T={P.safe_time[c]:.2f} h)",
                        line=dict(color=CAT_COLOURS[c], width=2.5))
    fig.add_vline(x=deadline, line_dash="dash", annotation_text="store deadline")
    fig.update_layout(height=380, xaxis_title="Hours from dispatch to end of service", yaxis_title="Value lost (%)",
                      plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    avg = Instance(np.zeros((2, 2)), 1, np.array([cfg.DEMAND_MEAN], float), np.zeros(2),
                   np.array([[0, 9], [0, 9]]), np.ones((2, 2)), 9.0, P)
    hrs = st.slider("Serve an average store after (h)", 0.0, 4.0, 3.0, 0.1)
    pen = float(thermal_penalty(avg, [0], [hrs])[0])
    st.metric("Spoilage cost of that store", inr(pen * P.inr_per_unit),
              help=f"{pen:.2f} distance units = {pen * P.km_per_unit:.0f} km of driving")
    st.caption(f"Money conversion: 1 distance unit = {P.km_per_unit:.0f} km x Rs {P.cost_per_km:.0f} = "
               f"{inr(P.inr_per_unit)}. With S = {P.thermal_scale} this means a baseline spoilage cost of "
               f"Rs {P.spoilage_inr_per_kg:.0f} per kg.")

with tab_find:
    out = cfg.OUTPUT_DIR
    if os.path.exists(os.path.join(out, "report_comparison.csv")):
        n_done = pd.read_csv(os.path.join(out, "scores_benchmark.csv"), usecols=["instance"]).instance.nunique()
        st.subheader("Report results against the true optimum (same 1,000 test instances)" if n_done >= 1000 else
                     f"Report results against the optimum of the first {n_done} test instances (indicative; "
                     "run python run_all.py for all 1,000)")
        st.dataframe(pd.read_csv(os.path.join(out, "report_comparison.csv")).round(2), hide_index=True)
        for fig_name, cap in [("fig1_report_vs_optimum.png", "Report vs true optimum"),
                              ("fig2_planners_cost_split.png", "Simulated planners"),
                              ("fig5_what_if.png", "What-if studies"),
                              ("fig4_route_example.png", "Route example")]:
            p = os.path.join(out, fig_name)
            if os.path.exists(p):
                st.image(p, caption=cap)
    else:
        st.info("Run `python run_all.py` once to create the research figures.")

with tab_about:
    st.markdown("""
**Project:** Multi-Depot Cold-Chain Vehicle Routing with Thermal Spoilage Penalty using a Fine-Tuned Neural
Routing Foundation Model (R5PE4801P, B.Tech Production Engineering, VJTI Mumbai, 2026-27).

**Team:** Akshay Yogesh Athawale, Ayan Dalvi, Kaustubha Gawas, Kadambari Khairnar, Shubhangi Jamadade.
**Guide:** Dr. Vishwadeep C. Handikherkar.

**What this app does:** it rebuilds the project's problem model (category capacities, time windows,
trip-length limit, traffic delays and the thermal spoilage penalty) and plans routes with:
- *Optimal* planners: every feasible trip (at most 3 stores fit a van) is listed and an integer
  program picks the cheapest set that serves each store once.
- *Fast planner*: savings merges plus move/swap improvements.
- *Nearest neighbour* and *one store per trip* baselines from the report.

The fine-tuned RouteFinder model itself needs its trained checkpoint and PyTorch; its published
results appear under *Research findings*. Code: github.com/Kaustubhagawas47/routefinder-cold-chain
""")
