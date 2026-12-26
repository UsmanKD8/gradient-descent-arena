"""
plots.py - every Plotly figure in the app.

The main figure is one Plotly figure with two panels side by side:
left = 3D surface (a "scene"), right = contour map (normal x-y axes).
Because both panels are in ONE figure, a single Play button animates both together.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Colours (dark theme). Surface is cool blue so the bright optimizer paths stand out.
BG = "#0b1020"
PANEL = "#111833"
GRID = "#24305e"
TEXT = "#dbe4ff"
SURFACE_SCALE = [[0, "#1a237e"], [0.25, "#2f3fb0"], [0.5, "#2563eb"], [0.75, "#22d3ee"], [1, "#e0fbff"]]
PATH_COLORS = {"Gradient Descent": "#ff4d8d", "Momentum": "#ffb000", "Adam": "#7dff8a"}
POINT_STYLE = {  # critical point type -> (colour, 3D symbol, 2D symbol)
    "minimum": ("#7dff8a", "circle", "circle"),
    "maximum": ("#ff4d4d", "diamond", "diamond"),
    "saddle": ("#ffb000", "x", "x"),
}
MAX_FRAMES = 80           # animation frames (more = smoother but slower to load)
MAX_PATH_POINTS = 400     # points drawn per path (long runs are thinned out)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def make_grid(L, xr, yr, n: int = 70):
    """Evaluate f on an n x n grid. Non-real / infinite values become NaN (Plotly leaves a hole)."""
    xs, ys = np.linspace(*xr, n), np.linspace(*yr, n)
    X, Y = np.meshgrid(xs, ys)
    Z = L.f(X, Y)
    Z[~np.isfinite(Z)] = np.nan
    return xs, ys, Z


def _z_range(Z):
    """Min and max height of the surface, ignoring holes."""
    lo, hi = np.nanmin(Z), np.nanmax(Z)
    return (lo, hi) if hi > lo else (lo - 1, hi + 1)


def _style(fig, height=560):
    """Shared dark styling for every figure."""
    fig.update_layout(
        height=height, paper_bgcolor=BG, plot_bgcolor=PANEL, font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=10, r=10, t=70, b=10),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.1, yanchor="bottom", bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=PANEL, font_color=TEXT),
    )
    return fig


def landscape_figure(L, xr, yr, height=560):
    """3D surface (left) + contour map (right). Returns (fig, grid) so callers can add traces."""
    xs, ys, Z = make_grid(L, xr, yr)
    zlo, zhi = _z_range(Z)
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "xy"}]],
                        column_widths=[0.55, 0.45], horizontal_spacing=0.04,
                        subplot_titles=("3D surface  z = f(x, y)", "Contour map (top view)"))

    # Left: the surface.
    fig.add_trace(go.Surface(x=xs, y=ys, z=Z, colorscale=SURFACE_SCALE, opacity=0.88, showscale=False,
                             name="f(x, y)", hovertemplate="x=%{x:.2f}<br>y=%{y:.2f}<br>f=%{z:.3f}<extra></extra>",
                             contours=dict(z=dict(show=True, usecolormap=True, project_z=False, width=1))),
                  row=1, col=1)

    # Right: contours. Very steep surfaces (e.g. Rosenbrock) get log-spaced contours so the valley shows.
    steep = (zhi - zlo) > 100
    cz = np.log1p(Z - zlo) if steep else Z
    fig.add_trace(go.Contour(x=xs, y=ys, z=cz, colorscale=SURFACE_SCALE, ncontours=30, showscale=False,
                             contours=dict(coloring="fill", showlines=True), line=dict(width=0.6, color="rgba(255,255,255,0.3)"),
                             name="log(1 + f - min)" if steep else "f", customdata=Z,
                             hovertemplate="x=%{x:.2f}<br>y=%{y:.2f}<br>f=%{customdata:.3f}<extra></extra>"),
                  row=1, col=2)

    axis3d = dict(backgroundcolor=BG, gridcolor=GRID, color=TEXT, showspikes=False)
    fig.update_scenes(xaxis=dict(axis3d, title="x", range=list(xr)), yaxis=dict(axis3d, title="y", range=list(yr)),
                      zaxis=dict(axis3d, title="f", range=[zlo, zhi + 0.05 * (zhi - zlo)]),
                      camera=dict(eye=dict(x=1.25, y=-1.35, z=1.45)), aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.7))
    # Equal x/y scale (so circles look like circles); "domain" shrinks the panel instead of widening the range.
    fig.update_xaxes(range=list(xr), title="x", gridcolor=GRID, constrain="domain", row=1, col=2)
    fig.update_yaxes(range=list(yr), title="y", gridcolor=GRID, constrain="domain", scaleanchor="x", scaleratio=1, row=1, col=2)
    return _style(fig, height), (xs, ys, Z)


def _lift(L, pts, Z):
    """Heights for points drawn on the 3D surface, lifted slightly so the ball sits on top."""
    zlo, zhi = _z_range(Z)
    return L.f(pts[:, 0], pts[:, 1]) + 0.015 * (zhi - zlo)


def _clip_to_box(pts, xr, yr):
    """Keep the path only while it is inside the plot. A diverging path flies off the edge;
    drawing points at 10^9 would squash the whole plot."""
    inside = (pts[:, 0] >= xr[0]) & (pts[:, 0] <= xr[1]) & (pts[:, 1] >= yr[0]) & (pts[:, 1] <= yr[1])
    out = np.flatnonzero(~inside)
    return pts[: out[0]] if len(out) else pts


def add_markers(fig, L, Z, pts, color, name, symbol="circle", size=7, text=None):
    """Draw the same points on both panels (3D surface and contour map)."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=_lift(L, pts, Z), mode="markers", name=name,
                               marker=dict(size=size, color=color, symbol=symbol, line=dict(width=1, color="white")),
                               text=text, hovertemplate="%{text}<extra></extra>" if text else None),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=pts[:, 0], y=pts[:, 1], mode="markers", name=name, showlegend=False,
                             marker=dict(size=size + 5, color=color, symbol=symbol, line=dict(width=1, color="white")),
                             text=text, hovertemplate="%{text}<extra></extra>" if text else None),
                  row=1, col=2)


# ---------------------------------------------------------------------------
# Animated optimizer paths (Features 2, 3 and 4)
# ---------------------------------------------------------------------------
def _path_traces(L, Z, run, upto, stride, xr, yr):
    """The 4 traces for one optimizer at step `upto`: 3D path, 3D ball, 2D path, 2D ball."""
    k = min(upto, len(run.path) - 1)
    pts = np.vstack([run.path[: k + 1 : stride], run.path[k]])   # thinned path + exact current point
    pts = _clip_to_box(pts, xr, yr)
    color = PATH_COLORS.get(run.method, "#ff4d8d")
    if len(pts) == 0:                                            # already off the plot
        pts = np.full((1, 2), np.nan)
    z = _lift(L, pts, Z)
    ball = pts[-1:]
    return [
        go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=z, mode="lines", line=dict(color=color, width=6), name=run.method),
        go.Scatter3d(x=ball[:, 0], y=ball[:, 1], z=z[-1:], mode="markers", showlegend=False, name=run.method,
                     marker=dict(size=7, color=color, line=dict(width=2, color="white"))),
        # Scattergl (not Scatter) on purpose: when one frame moves both 3D and plain 2D traces,
        # Plotly blanks the contour map while playing. WebGL 2D traces avoid that.
        go.Scattergl(x=pts[:, 0], y=pts[:, 1], mode="lines+markers", line=dict(color=color, width=2.5), showlegend=False,
                     marker=dict(size=3, color=color), name=run.method),
        go.Scattergl(x=ball[:, 0], y=ball[:, 1], mode="markers", showlegend=False, name=run.method,
                     marker=dict(size=13, color=color, line=dict(width=2, color="white"))),
    ]


def animated_paths_figure(L, xr, yr, runs, highlight=None, height=600):
    """Landscape + animated paths for one or more optimizer runs (all move together, step by step).
    `highlight` = (x, y) of the step shown in the live math panel, drawn as a white ring."""
    fig, (_, _, Z) = landscape_figure(L, xr, yr, height)
    longest = max(r.steps for r in runs)
    stride = max(1, int(np.ceil(longest / MAX_PATH_POINTS)))
    frame_steps = np.unique(np.linspace(0, longest, min(longest + 1, MAX_FRAMES)).astype(int))

    # Start points (static) and the starting state of every path trace.
    add_markers(fig, L, Z, runs[0].path[0], "white", "start", symbol="circle-open", size=6)
    first_trace = len(fig.data)
    for run in runs:
        for i, tr in enumerate(_path_traces(L, Z, run, longest, stride, xr, yr)):
            fig.add_trace(tr, row=1, col=1 if i < 2 else 2)
    path_ids = list(range(first_trace, len(fig.data)))

    if highlight is not None:
        add_markers(fig, L, Z, highlight, "white", "inspected step", symbol="diamond-open", size=8)

    # One frame per chosen step: only the path traces change.
    fig.frames = [go.Frame(name=str(s), traces=path_ids,
                           data=[tr for run in runs for tr in _path_traces(L, Z, run, s, stride, xr, yr)])
                  for s in frame_steps]

    # Play / Pause buttons and a step slider under the plot.
    play = dict(frame=dict(duration=60, redraw=True), transition=dict(duration=0), fromcurrent=True, mode="immediate")
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.02, xanchor="left", yanchor="top",
                          bgcolor=PANEL, bordercolor=GRID, font=dict(color=TEXT), pad=dict(t=0, r=8),
                          buttons=[dict(label="▶ Play", method="animate", args=[None, play]),
                                   dict(label="⏸ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=len(frame_steps) - 1, x=0.16, y=-0.02, len=0.84, xanchor="left", yanchor="top",
                      currentvalue=dict(prefix="step ", font=dict(color=TEXT)), font=dict(color=TEXT),
                      bgcolor=GRID, activebgcolor="#22d3ee", bordercolor=GRID, pad=dict(t=0),
                      steps=[dict(label=str(s), method="animate",
                                  args=[[str(s)], dict(frame=dict(duration=0, redraw=True), mode="immediate")])
                             for s in frame_steps])],
        margin=dict(b=80),
    )
    return fig


def loss_chart(runs, height=340):
    """Loss f(x, y) versus iteration for each run. Log scale when every value is positive."""
    fig = go.Figure()
    for run in runs:
        fig.add_trace(go.Scatter(y=run.losses, mode="lines", name=run.method,
                                 line=dict(color=PATH_COLORS.get(run.method, "#ff4d8d"), width=2.5)))
    values = np.concatenate([r.losses for r in runs])
    log = bool(np.all(np.isfinite(values)) and np.all(values > 0))
    _style(fig, height)
    fig.update_layout(title="Loss f(x, y) vs iteration" + ("  (log scale)" if log else ""), margin=dict(l=60, t=50),
                      legend=dict(orientation="v", x=1, xanchor="right", y=1, yanchor="top", bgcolor="rgba(17,24,51,0.8)"),
                      xaxis=dict(title="iteration", gridcolor=GRID), yaxis=dict(title="f", gridcolor=GRID, type="log" if log else "linear", exponentformat="e"))
    return fig


def lr_sweep_chart(lrs, finals, statuses, chosen_lr, height=320):
    """Final loss after N steps for many learning rates; divergent runs drawn as red crosses."""
    lrs, finals = np.asarray(lrs), np.asarray(finals, dtype=float)
    bad = np.array([s in ("diverged",) for s in statuses])
    shown = np.where(np.isfinite(finals), np.abs(finals) + 1e-16, np.nan)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lrs[~bad], y=shown[~bad], mode="lines+markers", name="ok",
                             line=dict(color="#22d3ee"), marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=lrs[bad], y=np.full(bad.sum(), np.nanmax(shown[~bad]) if (~bad).any() else 1.0),
                             mode="markers", name="diverged", marker=dict(color="#ff4d4d", symbol="x", size=10)))
    fig.add_vline(x=chosen_lr, line=dict(color="white", dash="dash"), annotation_text="your lr", annotation_font_color=TEXT)
    _style(fig, height)
    fig.update_layout(title="Learning-rate sweep (40 runs)", margin=dict(l=60, t=50),
                      legend=dict(orientation="v", x=0, xanchor="left", y=1, yanchor="top", bgcolor="rgba(17,24,51,0.8)"), xaxis=dict(title="learning rate (log)", type="log", gridcolor=GRID),
                      yaxis=dict(title="|final f|  (log)", type="log", gridcolor=GRID, exponentformat="e"))
    return fig


# ---------------------------------------------------------------------------
# Critical points (Feature 5) and tangent plane (Feature 6)
# ---------------------------------------------------------------------------
def critical_points_figure(L, xr, yr, rows, height=560):
    """Landscape with every critical point marked by type."""
    fig, (_, _, Z) = landscape_figure(L, xr, yr, height)
    for kind, (color, symbol, _) in POINT_STYLE.items():
        pts = [(r["x"], r["y"]) for r in rows if r["type"] == kind]
        if pts:
            text = [f"{kind} ({a:.3f}, {b:.3f})" for a, b in pts]
            add_markers(fig, L, Z, pts, color, kind, symbol=symbol, size=8, text=text)
    other = [(r["x"], r["y"]) for r in rows if r["type"] not in POINT_STYLE]
    if other:
        add_markers(fig, L, Z, other, "#c084fc", "inconclusive", symbol="square", size=8)
    return fig


def tangent_plane_figure(L, xr, yr, a, b, f0, fx, fy, height=560):
    """Surface with the tangent plane at (a, b) and, on the contour map, the gradient arrow."""
    fig, (_, _, Z) = landscape_figure(L, xr, yr, height)

    # Tangent plane on a small square patch around (a, b):  z = f0 + fx(x - a) + fy(y - b)
    r = 0.22 * max(xr[1] - xr[0], yr[1] - yr[0])
    px, py = np.meshgrid(np.linspace(a - r, a + r, 12), np.linspace(b - r, b + r, 12))
    pz = f0 + fx * (px - a) + fy * (py - b)
    fig.add_trace(go.Surface(x=px, y=py, z=pz, opacity=0.75, showscale=False, name="tangent plane",
                             colorscale=[[0, "#ff4d8d"], [1, "#ff4d8d"]], hoverinfo="skip"), row=1, col=1)
    add_markers(fig, L, Z, (a, b), "#ff4d8d", "point (a, b)", size=7)

    # Gradient arrow (uphill, steepest ascent) and negative gradient (downhill, what descent follows).
    norm = np.hypot(fx, fy)
    if norm > 1e-12:
        length = 0.18 * min(xr[1] - xr[0], yr[1] - yr[0])
        ux, uy = fx / norm * length, fy / norm * length
        sub = fig.get_subplot(1, 2)
        xref, yref = sub.xaxis.plotly_name.replace("axis", ""), sub.yaxis.plotly_name.replace("axis", "")
        for sign, color, label in [(1, "#ffb000", "∇f (uphill)"), (-1, "#7dff8a", "−∇f (downhill)")]:
            fig.add_annotation(x=a + sign * ux, y=b + sign * uy, ax=a, ay=b, xref=xref, yref=yref, axref=xref, ayref=yref,
                               showarrow=True, arrowhead=3, arrowsize=1.4, arrowwidth=3, arrowcolor=color,
                               text=label, font=dict(color=color, size=13), xanchor="left" if sign * ux >= 0 else "right")
    return fig
