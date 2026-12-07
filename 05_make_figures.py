"""
Step 5 - Make the figures for the report, the slides and the website.

Reads outputs/*.csv from steps 3 and 4; writes outputs/fig*.png.
Run:  python 05_make_figures.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as cfg  # noqa: E402
from coldchain.instances import from_table, repo_test_set  # noqa: E402
from coldchain.model import Instance, Params, thermal_penalty  # noqa: E402
from coldchain.planners import exact_plan  # noqa: E402
from coldchain.plots import CAT_COLOURS, GREY, draw_routes, mpl_style, thermal_curves  # noqa: E402

OUT = cfg.OUTPUT_DIR
ACCENT = "#2b6cb0"
RED = "#e53e3e"


def n_planned():
    """Number of test instances in the current results (1,000 for the full run)."""
    sc = pd.read_csv(os.path.join(OUT, "scores_benchmark.csv"), usecols=["instance"])
    return sc.instance.nunique()


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("  saved", name)


def fig_report_vs_optimum():
    comp = pd.read_csv(os.path.join(OUT, "report_comparison.csv"))
    comp = comp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    cols = [ACCENT if "optimum" in m else ("#63b3ed" if "Fine-tuned" in m else GREY) for m in comp.method]
    ax.barh(comp.method, comp.mean_cost, color=cols)
    for y, (v, g) in enumerate(zip(comp.mean_cost, comp.above_optimum_pct)):
        ax.text(v + 0.4, y, f"{v:.2f}" + ("" if g == 0 else f"  ({g:+.1f}%)"), va="center", fontsize=9)
    ax.set_xlabel("Mean cost per test instance (distance units; x Rs 1,000)")
    ax.set_xlim(0, comp.mean_cost.max() * 1.25)
    n = n_planned()
    ax.set_title("Report results measured against the true optimum (same 1,000 instances)" if n >= 1000 else
                 f"Report results (1,000 instances) against the optimum of the first {n} only - indicative")
    save(fig, "fig1_report_vs_optimum.png")


def fig_cost_split():
    s = pd.read_csv(os.path.join(OUT, "summary_benchmark.csv"), index_col=0).sort_values("total")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    y = np.arange(len(s))
    ax.barh(y, s.distance, color=GREY, label="Distance")
    ax.barh(y, s.penalty, left=s.distance, color=RED, alpha=0.6, label="Spoilage")
    for i, (t, g) in enumerate(zip(s.total, s.gap_mean_pct)):
        ax.text(t + 0.3, i, f"{t:.2f}" + ("" if abs(g) < 1e-9 else f"  ({g:+.1f}%)"), va="center", fontsize=9)
    ax.set_yticks(y, s.index)
    ax.invert_yaxis()
    ax.set_xlim(0, s.total.max() * 1.25)
    ax.set_xlabel("Mean cost per instance (distance units)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"Simulated planners on the {n_planned():,} test instances")
    save(fig, "fig2_planners_cost_split.png")


def fig_thermal():
    t, f = thermal_curves()
    p = Params()
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    for c in range(4):
        axs[0].plot(t, f[:, c] * 100, color=CAT_COLOURS[c], label=f"{cfg.CATEGORIES[c]} (T={p.safe_time[c]} h)")
    axs[0].axvline(3.0, color="#718096", ls="--", lw=1)
    axs[0].set(xlabel="End of service (h after leaving depot)", ylabel="Value lost (%)",
               title="Value lost per category")
    axs[0].legend(frameon=False, fontsize=8)
    # mean store penalty
    inst = Instance(np.zeros((2, 2)), 1, np.array([cfg.DEMAND_MEAN], float), np.zeros(2),
                    np.array([[0, 4.6], [0, 3]]), np.ones((2, 2)), 9.0)
    pen = thermal_penalty(inst, np.zeros(len(t), int), t)
    axs[1].plot(t, pen, color=ACCENT)
    axs[1].fill_between(t, pen, color=ACCENT, alpha=0.12)
    p3 = float(thermal_penalty(inst, [0], [3.0])[0])
    axs[1].annotate(f"Served at 3.0 h: {p3:.1f} units\n= {p3 * cfg.KM_PER_UNIT:.0f} km of driving = Rs {p3 * p.inr_per_unit:,.0f}",
                    (3.0, p3), xytext=(0.05, pen.max() * 1.08), fontsize=8.5,
                    arrowprops=dict(arrowstyle="->", color="#4a5568"))
    axs[1].set_ylim(0, pen.max() * 1.3)
    axs[1].set(xlabel="End of service (h)", ylabel="Penalty (distance units)", title="Penalty of an average store")
    save(fig, "fig3_spoilage_model.png")


def fig_route_example(idx=351):
    inst = repo_test_set(idx + 1)[idx]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.6))
    draw_routes(axs[0], inst, exact_plan(inst, "total"), "Spoilage-aware optimum")
    draw_routes(axs[1], inst, exact_plan(inst, "distance"), "Distance-only optimum")
    fig.suptitle(f"Test instance #{idx}: ignoring spoilage saves a little distance but makes frozen goods late"
                 " (red rings)", fontsize=9.5, x=0.02, ha="left")
    save(fig, "fig4_route_example.png")


def fig_what_if():
    df = pd.read_csv(os.path.join(OUT, "what_if_results.csv"))
    m = df.groupby(["study", "planner", "level"])[["total", "distance", "penalty", "kg_lost"]].mean().reset_index()
    titles = {"gel_pack": ("Gel-pack hold time (x frozen and dairy safe time)", "x safe time"),
              "traffic": ("Congested road links", "share of links congested"),
              "depots": ("Number of warehouses", "warehouses"),
              "frozen_box": ("Frozen space per van", "kg of frozen capacity")}
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.2))
    for ax, (study, (title, xl)) in zip(axs.flat, titles.items()):
        a = m[(m.study == study) & (m.planner == "Spoilage-aware optimum")]
        d = m[(m.study == study) & (m.planner == "Distance-only optimum")]
        ax.stackplot(a.level, a.distance, a.penalty, colors=[GREY, RED], alpha=0.55,
                     labels=["Optimum: distance", "Optimum: spoilage"])
        ax.plot(d.level, d.total, "--", color="#2d3748", lw=1.6, marker="o", ms=3, label="Distance-only plan: total")
        ax.plot(a.level, a.total, color=ACCENT, lw=2, marker="o", ms=3, label="Spoilage-aware optimum: total")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel(xl)
        ax.set_ylabel("Mean cost (units)")
        ax.set_ylim(0, max(d.total.max(), a.total.max()) * 1.15)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"What-if studies (exact optimum, {df.instance.nunique()} instances per level)", x=0.02, ha="left",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig5_what_if.png")


def fig_mumbai():
    df = pd.read_csv(os.path.join(cfg.DATA_DIR, "mumbai_network.csv"))
    inst = from_table(df, speed_kmh=30, title="Mumbai demo")
    fig, ax = plt.subplots(figsize=(6, 7))
    draw_routes(ax, inst, exact_plan(inst, "total"), "Mumbai demo network: spoilage-aware optimum",
                use_latlon=True, label_stores=True)
    save(fig, "fig6_mumbai_plan.png")


if __name__ == "__main__":
    mpl_style()
    fig_report_vs_optimum()
    fig_cost_split()
    fig_thermal()
    fig_route_example()
    if os.path.exists(os.path.join(OUT, "what_if_results.csv")):
        fig_what_if()
    fig_mumbai()
