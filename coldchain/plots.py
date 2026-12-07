"""
plots.py - shared drawing helpers (matplotlib for report figures, plotly for the app).
"""
from __future__ import annotations

import numpy as np

from coldchain.model import Instance, evaluate_solution, lost_fraction, Params

DEPOT_COLOURS = ["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5", "#b83280", "#2c7a7b"]
CAT_COLOURS = ["#3182ce", "#38a169", "#d69e2e", "#e53e3e"]
GREY = "#a0aec0"


def mpl_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 150,
                         "savefig.bbox": "tight"})


# ---------------------------------------------------------------------------
# Matplotlib
# ---------------------------------------------------------------------------
def draw_routes(ax, inst: Instance, trips, title="", use_latlon=False, label_stores=False):
    ev = evaluate_solution(inst, trips)
    xy = inst.latlon[:, ::-1] if (use_latlon and inst.latlon is not None) else inst.locs * inst.params.km_per_unit
    frozen_late = ev["end_times"] > inst.params.safe_time[0] + 1e-12
    for e in ev["trips"]:
        col = DEPOT_COLOURS[e["depot"] % len(DEPOT_COLOURS)]
        path = [e["depot"]] + [inst.node(s) for s in e["stores"]] + [e["depot"]]
        ax.plot(xy[path, 0], xy[path, 1], "-", color=col, lw=1.4, alpha=0.85, zorder=1)
    st = xy[inst.D:]
    ax.scatter(st[:, 0], st[:, 1], s=26, facecolor="white", edgecolor="#2d3748", lw=1, zorder=2)
    if frozen_late.any():
        ax.scatter(st[frozen_late, 0], st[frozen_late, 1], s=130, facecolor="none",
                   edgecolor="#e53e3e", lw=1.8, zorder=3)
    for h in range(inst.D):
        ax.scatter(*xy[h], s=110, marker="s", color=DEPOT_COLOURS[h % len(DEPOT_COLOURS)], edgecolor="white", lw=1.2,
                   zorder=4)
    if label_stores and inst.names:
        for j in range(inst.D + inst.N):
            ax.annotate(inst.names[j], xy[j], xytext=(5, -11) if j < inst.D else (3, 3), textcoords="offset points",
                        fontsize=7 if j < inst.D else 6.5,
                        color="#2d3748" if j >= inst.D else "black", weight="bold" if j < inst.D else "normal")
    ax.set_aspect("equal" if not use_latlon else 1 / np.cos(np.radians(xy[:, 1].mean())))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#e2e8f0")
    ax.set_title(title, loc="left")
    ax.text(0.0, -0.04, f"cost {ev['total']:.2f} = distance {ev['distance']:.2f} + spoilage {ev['penalty']:.2f}\n"
            f"{ev['num_trips']} trips, {int(frozen_late.sum())} stores with late frozen goods",
            transform=ax.transAxes, va="top", fontsize=8.5, color="#4a5568")
    return ev


def thermal_curves(params: Params = None, tmax=4.0):
    params = params or Params()
    t = np.linspace(0, tmax, 241)
    return t, lost_fraction(params, t)        # [T], [T, 4]


# ---------------------------------------------------------------------------
# Plotly (Streamlit app)
# ---------------------------------------------------------------------------
def plotly_routes(inst: Instance, trips, height=560):
    import plotly.graph_objects as go
    ev = evaluate_solution(inst, trips)
    real = inst.latlon is not None
    fig = go.Figure()
    late = ev["end_times"] > inst.params.safe_time[0] + 1e-12
    for k, e in enumerate(ev["trips"]):
        col = DEPOT_COLOURS[e["depot"] % len(DEPOT_COLOURS)]
        path = [e["depot"]] + [inst.node(s) for s in e["stores"]] + [e["depot"]]
        hover = (f"Trip {k + 1} from {inst.node_name(e['depot'])}<br>" +
                 " → ".join(inst.node_name(inst.node(s)) for s in e["stores"]) +
                 f"<br>{e['distance'] * inst.params.km_per_unit:.1f} km, back at "
                 f"{e['return_time']:.2f} h, spoilage {e['penalty']:.2f}")
        if real:
            fig.add_trace(go.Scattermap(lat=inst.latlon[path, 0], lon=inst.latlon[path, 1], mode="lines",
                                        line=dict(color=col, width=3), hoverinfo="text", text=hover,
                                        showlegend=False))
        else:
            xy = inst.locs[path] * inst.params.km_per_unit
            fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", line=dict(color=col, width=2.5),
                                     hoverinfo="text", text=hover, showlegend=False))
    stores = np.arange(inst.D, inst.D + inst.N)
    depot_cols = [DEPOT_COLOURS[h % len(DEPOT_COLOURS)] for h in range(inst.D)]
    s_text = [f"<b>{inst.node_name(j)}</b><br>done at {ev['end_times'][j - inst.D]:.2f} h<br>"
              f"demand {inst.demand_kg[j - inst.D].astype(int).tolist()} kg" for j in stores]
    s_col = np.where(late, "#e53e3e", "#ffffff")
    if real:
        fig.add_trace(go.Scattermap(lat=inst.latlon[stores, 0], lon=inst.latlon[stores, 1], mode="markers",
                                    marker=dict(size=11, color=s_col.tolist()), text=s_text, hoverinfo="text",
                                    name="Dark store"))
        fig.add_trace(go.Scattermap(lat=inst.latlon[:inst.D, 0], lon=inst.latlon[:inst.D, 1],
                                    mode="markers+text", marker=dict(size=18, color=depot_cols),
                                    text=[inst.node_name(h) for h in range(inst.D)], textposition="top right",
                                    name="Warehouse"))
        span = max(np.ptp(inst.latlon[:, 0]), np.ptp(inst.latlon[:, 1]), 1e-3)     # degrees
        zoom = float(np.clip(np.log2(400 / span), 3, 14))                           # fit a ~560 px map
        fig.update_layout(map=dict(style="open-street-map", zoom=zoom,
                                   center=dict(lat=float(inst.latlon[:, 0].mean()), lon=float(inst.latlon[:, 1].mean()))))
    else:
        xy = inst.locs * inst.params.km_per_unit
        fig.add_trace(go.Scatter(x=xy[stores, 0], y=xy[stores, 1], mode="markers", text=s_text, hoverinfo="text",
                                 marker=dict(size=10, color=s_col.tolist(), line=dict(color="#2d3748", width=1.2)),
                                 name="Dark store (red = frozen late)"))
        fig.add_trace(go.Scatter(x=xy[:inst.D, 0], y=xy[:inst.D, 1], mode="markers", name="Depot",
                                 marker=dict(size=16, symbol="square", color=depot_cols,
                                             line=dict(color="white", width=1.5)),
                                 text=[inst.node_name(h) for h in range(inst.D)], hoverinfo="text"))
        fig.update_xaxes(title="km", range=[-1, 51], showgrid=True, gridcolor="#edf2f7")
        fig.update_yaxes(title="km", range=[-1, 51], scaleanchor="x", showgrid=True, gridcolor="#edf2f7")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.08))
    return fig
