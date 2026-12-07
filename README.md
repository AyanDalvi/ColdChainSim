# ColdChainSim: simulation and web planner for the cold-chain routing project

A simulation of the B.Tech project *Multi-Depot Cold-Chain Vehicle Routing with Thermal Spoilage
Penalty using a Fine-Tuned Neural Routing Foundation Model* (VJTI, R5PE4801P, 2026-27).
It rebuilds the project's problem model in plain Python, finds the **true optimum** of every test
instance, tests practical what-if questions and gives a dashboard where anyone can enter a network
and get optimised cold-chain routes.

Team: Akshay Yogesh Athawale, Ayan Dalvi, Kaustubha Gawas, Kadambari Khairnar, Shubhangi Jamadade.
Guide: Dr. Vishwadeep C. Handikherkar. Project code: https://github.com/Kaustubhagawas47/routefinder-cold-chain

## Folder layout (same five-step style as the AirWatch project)

```
ColdChainSim/
  config.py                    all parameters (report values + new assumptions)
  coldchain/
    model.py                   travel time, spoilage penalty, trip simulation, validator, KPIs
    instances.py               repo test-set generator (exact copy), random cities, CSV networks + checks
    planners.py                exact optimum, fast planner, distance-only, nearest neighbour, one store per trip
    plots.py                   matplotlib and plotly drawing helpers
  01_generate_scenarios.py     the 1,000 test instances + the Mumbai demo network
  02_plan_routes.py            every planner on every test instance
  03_validate_and_score.py     independent validator, scores, comparison with the report
  04_what_if_experiments.py    gel packs, traffic, number of warehouses, frozen space
  05_make_figures.py           figures for the report, slides and website
  run_all.py                   runs steps 1-5 and exports the website data
  app.py                       Streamlit dashboard (user input -> routes, costs, what-ifs)
  web/index.html               showcase website (runs in any browser, no install)
  web/sim.js, web/data.js      the website's planner (same formulas) and research data
  extras/pyvrp_crosscheck.py   optional check against the project's PyVRP model
  extras/export_web_data.py    writes web/data.js
  tests/test_coldchain.py      13 automated checks (model, planners, validator, CSV checks, dashboard)
  data/                        generated scenarios; edit mumbai_network.csv to try your own
  outputs/                     CSV results and figures (full 1,000-instance run included)
  .vscode/                     ready-made debug configurations, test settings, recommended extensions
  setup_windows.bat            one-click set-up on Windows (environment, packages, pipeline, tests)
  start_dashboard.bat          one-click dashboard start on Windows
```

## Set-up in VS Code (Windows)

**One click:** double-click `setup_windows.bat` (needs Python already installed), then `start_dashboard.bat`.

**Step by step:**

1. Install **Python 3.12 or 3.13 (64-bit)** from python.org (tick "Add python.exe to PATH") and
   **VS Code**. When VS Code opens the folder it offers the recommended extensions (Python,
   Pylance, Python Debugger, Live Server, Rainbow CSV): click **Install**.
2. Unzip the folder, then in VS Code: **File > Open Folder > ColdChainSim**.
3. Open a terminal (**Terminal > New Terminal**) and create a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   (macOS/Linux: `source .venv/bin/activate`.) Pick the `.venv` interpreter when VS Code asks.
4. Run the pipeline and the tests:
   ```
   python run_all.py          # all 1,000 test instances: about 3-6 minutes on a 4-8 core laptop
   python run_all.py --quick  # first 200 only, about 1-2 minutes (website data is kept)
   python -m pytest -q        # 13 passed
   ```
5. Start the dashboard: `streamlit run app.py` (opens http://localhost:8501).
6. Open `web/index.html` in a browser for the showcase website (works offline).

The scripts find their files next to `config.py`, so they also work when started from another folder.

## The model (formulas from the report)

| Item | Formula or value |
| --- | --- |
| Travel time, Eq. (1) | t_ij = d_ij / v x phi_ij; v = 0.7 units/h (35 km/h); phi = 1, or U(1.4, 2.5) on 20% of links |
| Service times, Eq. (2) | a_j = max(e_j, c_i + t_ij); c_j = a_j + s_j; s_j ~ U(0.15, 0.18) h |
| Spoilage, Eq. (3) | P_j = S x sum_c (m_jc / Q_c) r_c w_c [1 - exp(-beta_c max(0, c_j - T_c))], S = 25.8 |
| Objective, Eq. (5) | minimise total distance + sum of P_j |
| Constraints, Eq. (6)-(10) | van 645 kg; frozen 75, dairy 120, fruit 180, veg 270 kg; service starts before 3.0 h (strict); back at the depot before 4.6 h (strict); trip length <= L |
| Category parameters | T = 1.5 / 2.0 / 2.6 / 2.2 h; beta = 1.8 / 1.4 / 0.5 / 0.9; w = 3.0 / 2.0 / 0.8 / 1.0; r_c = Q_c / Q rounded (0.12 / 0.19 / 0.28 / 0.42) |
| Money (new) | Rs 20 per km, so 1 unit (50 km) = Rs 1,000; S = 25.8 then means Rs 40 per kg of goods |

**Why an exact optimum is possible.** The smallest possible store order is 18 + 30 + 50 + 80 = 178 kg,
and 4 x 178 = 712 kg > 645 kg, so no van can ever serve four stores. Every feasible trip has 1-3
stores, so the simulator lists them all (about 3,000 per instance), finds each trip's best depot and
order, and an integer program (HiGHS, inside SciPy) picks the cheapest set that serves every store
exactly once. This takes about 0.1 s per instance.

## Results (all 1,000 test instances of the report, seed 1234)

| Planner | Mean cost | Above optimum | Spoilage | 3-store trips | Frozen late |
| --- | --- | --- | --- | --- | --- |
| True optimum (spoilage-aware) | 12.69 | - | 0.003 | 4.84 | 0.08% |
| PyVRP reference (report) | 12.70 | +0.1% | - | 4.72 | 0% |
| Fine-tuned RouteFinder (report) | 13.43 | +5.8% | 0.06 | 2.15 | 0.3% |
| Fast planner (this simulator) | 12.93 | +1.9% | 0.002 | 3.26 | 0.06% |
| Distance-only optimum | 15.11 | +18.9% | 2.47 | 5.08 | 4.2% |
| One store per trip | 21.79 | +71.7% | 0.02 | 0 | 0.13% |
| Nearest neighbour (repo greedy rebuilt) | 25.66 | +102% | 7.03 | 3.39 | 8.2% |

Findings:
1. The simulator reproduces the report: the distance-only (15.11) and one-store (21.79) results match
   exactly, and test instance #351 gives 10.93 with 23 trips, as in the report's route map.
2. The PyVRP reference was only 0.1% above the true optimum, so the fine-tuned model's 5.8% gap is
   its real distance from the best possible plan.
3. Ignoring spoilage costs Rs 2,421 per delivery wave on a 50-store city (Rs 15,111 against Rs 12,690),
   about **Rs 8.8 lakh a year** at one wave a day, and wastes about 22 kg of goods per wave.
4. The optimum makes 4.8 three-store trips per instance, the fine-tuned model 2.15: consolidation is
   the main thing to improve in the model, as the report said.

What-if results (60 instances per level, exact optimum):

| Question | Finding |
| --- | --- |
| Weaker gel packs (hold time x 0.6) | optimum cost +16% (12.80 to 14.89); a distance-only plan costs 36.4, 2.4x the optimum |
| Better gel packs (x 1.2 to 1.6) | under 1% saving: the report's packs are already sufficient |
| Traffic, 0% to 50% of links jammed | optimum only +1.4%; distance-only plans +46% |
| Warehouses 1 / 2 / 3 / 4 / 5 | 20.16 / 15.64 / 12.76 / 11.02 / 9.99: the 3rd warehouse saves 18%, the 4th 14% |
| Frozen space 75 to 85 kg | 2.1% saving; more than 85 kg gives nothing (the 645 kg limit binds) |

## Using your own network

Edit `data/mumbai_network.csv` or upload a CSV in the dashboard with columns
`name, type (depot/store), lat, lon, frozen, dairy, fruit, vegetables, service_min` (service_min optional).
Comma or semicolon separators, Excel's "CSV UTF-8" and capitalised headers (Latitude, Longitude, Veg)
are accepted; the dashboard names any empty or non-numeric cell instead of failing.
Coordinates are converted to the model's grid (1 unit = 50 km). Legs are straight lines with traffic
delay factors; the model does not use a road network.

In the dashboard, vans must be back at their warehouse 1.6 h after the store deadline (the report's
3.0 h and 4.6 h), so a later deadline also gives the vans more time to return.

## Connecting the RouteFinder model

The dashboard does not run the neural model because it needs the trained checkpoint and PyTorch.
To show its routes, export them from the repo (`scripts/validate_ckpt.py` gives routes as
`[(start_depot, [store node ids])]`), subtract the number of depots from each store id, and pass them to
`coldchain.model.evaluate_solution` - the same validator scores every method. A store or depot number
outside the instance is reported as a problem, so an off-by-the-number-of-depots mistake shows at once.

## Putting the dashboard online

Push this folder to GitHub and deploy `app.py` on Streamlit Community Cloud, or on a Hugging Face Space
(Docker template for Streamlit). The `web/` folder can be hosted as a static site (for example GitHub Pages).
