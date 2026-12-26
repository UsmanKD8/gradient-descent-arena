"""
app.py - Gradient Descent Arena (Streamlit user interface).

Run with:  streamlit run app.py
The maths lives in functions.py (derivatives, critical points, tangent plane) and
optimizers.py (GD, Momentum, Adam). The pictures live in plots.py. This file only
builds the page: sidebar, six tabs, inputs, and the live math panel.
"""
import base64
import sys

import numpy as np
import pandas as pd
import sympy as sp
import streamlit as st

import plots
from functions import PRESETS, build_landscape, critical_points, tangent_plane
from optimizers import MAX_STEPS, METHODS, run_optimizer

st.set_page_config(page_title="Gradient Descent Arena", page_icon="⛰️", layout="wide")

# ---------------------------------------------------------------------------
# Custom CSS: hero header, cards, status badges, tab styling.
# ---------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1500px;}
.hero {padding: 1.2rem 1.6rem; border-radius: 18px; margin-bottom: 1rem;
       background: radial-gradient(circle at 15% 20%, rgba(34,211,238,.25), transparent 45%),
                   radial-gradient(circle at 85% 0%, rgba(255,77,141,.25), transparent 40%), #111833;
       border: 1px solid #24305e;}
.hero h1 {margin: 0; font-size: 2.3rem; letter-spacing: -0.5px;
          background: linear-gradient(90deg, #22d3ee, #7dff8a 45%, #ffb000 70%, #ff4d8d);
          -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {margin: .3rem 0 0; color: #9fb0e0;}
.label {color: #22d3ee; font-weight: 700; font-size: .8rem; text-transform: uppercase; letter-spacing: .08em;
         border-left: 3px solid #22d3ee; padding-left: .6rem; margin: .6rem 0 .2rem;}
.katex-display {overflow-x: auto; overflow-y: hidden; padding: .2rem 0;}
.badge {display: inline-block; padding: .45rem 1rem; border-radius: 999px; font-weight: 700; font-size: 1.05rem;}
.ok {background: rgba(125,255,138,.15); color: #7dff8a; border: 1px solid #7dff8a;}
.warn {background: rgba(255,176,0,.15); color: #ffb000; border: 1px solid #ffb000;}
.bad {background: rgba(255,77,77,.18); color: #ff6b6b; border: 2px solid #ff4d4d; animation: pulse 1.2s infinite;}
.down {background: rgba(192,132,252,.15); color: #c084fc; border: 1px solid #c084fc;}
@keyframes pulse {50% {box-shadow: 0 0 18px rgba(255,77,77,.6);}}
div[data-testid="stMetricValue"] {font-size: 1.25rem;}
div[data-testid="stMetric"] {background: #111833; border: 1px solid #24305e; border-radius: 12px; padding: .5rem .8rem;}
button[data-baseweb="tab"] {font-size: 1rem; padding: .5rem 1rem;}
button[data-baseweb="tab"][aria-selected="true"] {color: #22d3ee;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>⛰️ Gradient Descent Arena</h1>'
            '<p>How AI optimizers use partial derivatives to roll downhill on 3D surfaces.</p></div>',
            unsafe_allow_html=True)

# Status of a run -> (css class, label) for the coloured badge.
STATUS_BADGE = {
    "converged": ("ok", "✅ Converged: gradient ≈ 0, reached a critical point"),
    "max steps reached": ("warn", "⏱ Max steps reached: still moving, give it more steps"),
    "diverged": ("bad", "💥 DIVERGED: values blew up (learning rate too large) or left the function's domain"),
    "unbounded below": ("down", "↘ Unbounded below: loss fell rapidly; the landscape may be unbounded below"),
}
CUSTOM_DEFAULTS = dict(start=(2.0, 1.5), lr=0.05, steps=300, point=(1.0, 0.5),
                       race_lr={"Gradient Descent": 0.05, "Momentum": 0.02, "Adam": 0.1},
                       note="Your own function. Derivatives are computed symbolically by SymPy.")


def fmt(v) -> str:
    """Short number format used everywhere in the UI."""
    return f"{v:.4g}" if np.isfinite(v) else str(v)


def signed(v) -> str:
    """'+ 3' or '- 3', so formulas read x - 1.5 instead of x + -1.5."""
    return f"- {fmt(-v)}" if v < 0 else f"+ {fmt(v)}"


def label(text: str):
    """Small coloured section heading."""
    st.markdown(f'<div class="label">{text}</div>', unsafe_allow_html=True)


def badge(status: str, extra: str = ""):
    """Coloured status pill for an optimizer run."""
    cls, label = STATUS_BADGE[status]
    st.markdown(f'<span class="badge {cls}">{label}{extra}</span>', unsafe_allow_html=True)


def show(fig):
    """Render a Plotly figure with our own dark styling (not Streamlit's theme)."""
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False, "scrollZoom": False})


# ---------------------------------------------------------------------------
# Cached computations (Streamlit re-runs the script on every click, so cache the slow parts).
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_landscape(text: str):
    return build_landscape(text)


@st.cache_data(show_spinner="Solving fx = 0, fy = 0 with SymPy…")
def get_critical_points(text: str, xr, yr):
    return critical_points(get_landscape(text), xr, yr)


@st.cache_data(show_spinner=False)
def lr_sweep(text: str, start, steps: int):
    """Run plain GD for 40 learning rates (log-spaced) and keep the final loss and status of each."""
    L = get_landscape(text)
    lrs = np.logspace(-4, np.log10(2.0), 40)
    runs = [run_optimizer(L, "Gradient Descent", start, lr, steps) for lr in lrs]
    return lrs, [r.losses[-1] for r in runs], [r.status for r in runs]


# ---------------------------------------------------------------------------
# Sidebar: choose the landscape.
# ---------------------------------------------------------------------------
def sidebar():
    """Landscape picker. Returns (key, formula text, settings dict, x range, y range)."""
    st.sidebar.header("🗺️ Landscape")
    name = st.sidebar.selectbox("Choose a surface", list(PRESETS) + ["Custom f(x, y)"])
    if name in PRESETS:
        P = PRESETS[name]
        st.sidebar.caption(P["note"])
        return name, P["expr"], P, P["xr"], P["yr"]

    # Custom function: free text + a symmetric plot range.
    text = st.sidebar.text_input("f(x, y) =", "sin(x)*cos(y) + 0.1*(x^2 + y^2)",
                                 help="Use x, y, + - * / ^ and sin, cos, exp, log, sqrt. 2x and xy work too.")
    R = st.sidebar.slider("Plot range  (−R … R)", 1.0, 10.0, 4.0, 0.5)
    st.sidebar.caption(CUSTOM_DEFAULTS["note"])
    return f"custom:{text}:{R}", text, CUSTOM_DEFAULTS, (-R, R), (-R, R)


key, text, P, xr, yr = sidebar()
try:
    L = get_landscape(text)
except ValueError as err:                     # friendly message instead of a crash
    st.error(f"⚠️ {err}")
    st.stop()
except Exception:
    st.error("⚠️ SymPy could not work with that function. Try a simpler formula, e.g. x^2 + 3*y^2.")
    st.stop()

st.sidebar.latex(r"f(x,y) = " + sp.latex(L.expr))
st.sidebar.markdown("---")
st.sidebar.caption("Every tab has its own inputs, pre-filled with values that make a good demo.")
with st.sidebar.expander("Quick demo guide", expanded=False):
    st.markdown("""
1. **Bowl:** compute one gradient step by hand.
2. **Optimizer race:** compare GD, Momentum and Adam from the same point.
3. **Learning rate:** compare 0.9, 1.0 and 1.2 on Bowl.
4. **Himmelblau:** inspect four minima, one maximum and four saddles.
5. **Tangent plane:** use Bowl at (1, 2), where z = 2x + 4y - 5.
""")
    st.caption("The optimizer finds stationary points; only the Hessian test distinguishes local minima, maxima and saddles.")


def start_inputs(tab: str, cols):
    """Two number boxes for the start point. The key includes the landscape so defaults reset when you switch."""
    a = cols[0].number_input("start x", value=float(P["start"][0]), step=0.1, key=f"{tab}x{key}")
    b = cols[1].number_input("start y", value=float(P["start"][1]), step=0.1, key=f"{tab}y{key}")
    if not (xr[0] <= a <= xr[1] and yr[0] <= b <= yr[1]):
        st.warning("The start point is outside the plotted area, so its path may not be visible.")
    return (a, b)


# ---------------------------------------------------------------------------
# Tab 1: the landscape and its derivatives.
# ---------------------------------------------------------------------------
def tab_landscape():
    """The landscape and its symbolic derivatives."""
    c = st.columns([3, 2, 2])
    with c[0]:
        label("The function")
        st.latex(r"f = " + sp.latex(L.expr))
        st.caption(P["note"])
    with c[1]:
        label("First partial derivatives (SymPy)")
        st.latex(r"f_x = " + sp.latex(L.fx))
        st.latex(r"f_y = " + sp.latex(L.fy))
    with c[2]:
        label("Second partial derivatives")
        st.latex(r"f_{xx} = " + sp.latex(L.fxx) + r",\quad f_{yy} = " + sp.latex(L.fyy))
        st.latex(r"f_{xy} = " + sp.latex(L.fxy))
    show(plots.landscape_figure(L, xr, yr, height=600)[0])
    st.caption("Drag to rotate the 3D surface; zoom with the toolbar that appears on hover. The gradient ∇f = (fx, fy) points uphill; "
               "optimizers step the opposite way.")

# ---------------------------------------------------------------------------
# Tab 2: gradient descent animation + live math panel (Features 2 and 7).
# ---------------------------------------------------------------------------
def tab_descent():
    """Gradient descent animation + live math panel."""
    c = st.columns(4)
    start = start_inputs("gd", c)
    lr = c[2].number_input("learning rate (lr)", value=float(P["lr"]), min_value=0.00001, step=P["lr"] / 2,
                           format="%.4f", key=f"gdlr{key}")
    steps = c[3].slider("max steps", 1, MAX_STEPS, int(P["steps"]), key=f"gdsteps{key}")
    run = run_optimizer(L, "Gradient Descent", start, lr, steps)

    badge(run.status, f"  ·  {run.steps} steps  ·  final f = {fmt(run.losses[-1])}")
    k = 0
    if run.steps > 0:   # a slider needs at least two values
        k = st.slider("🔍 Inspect step k (live math panel below; white diamond on the plot)", 0, run.steps, 0,
                      key=f"gdk{key}{run.steps}")
    show(plots.animated_paths_figure(L, xr, yr, [run], highlight=run.path[k]))

    # Live math panel: the real numbers that go into step k -> k+1.
    xk, yk = run.path[k]
    fx, fy = L.grad(xk, yk)
    m = st.columns(5)
    m[0].metric("point (xₖ, yₖ)", f"({fmt(xk)}, {fmt(yk)})")
    m[1].metric("f(xₖ, yₖ)", fmt(run.losses[k]))
    m[2].metric("fx", fmt(fx))
    m[3].metric("fy", fmt(fy))
    m[4].metric("|∇f|", fmt(np.hypot(fx, fy)))
    st.latex(rf"\nabla f(x_k, y_k) = \left(f_x, f_y\right) = \left({fmt(fx)},\ {fmt(fy)}\right),\qquad"
             rf"|\nabla f| = \sqrt{{f_x^2 + f_y^2}} = {fmt(np.hypot(fx, fy))}")
    st.latex(rf"x_{{k+1}} = x_k - \text{{lr}}\cdot f_x = {fmt(xk)} - {fmt(lr)}\times({fmt(fx)}) = {fmt(xk - lr * fx)}")
    st.latex(rf"y_{{k+1}} = y_k - \text{{lr}}\cdot f_y = {fmt(yk)} - {fmt(lr)}\times({fmt(fy)}) = {fmt(yk - lr * fy)}")
    if run.status == "converged":
        from functions import classify
        h = [float(v) for v in L.hessian_parts(*run.path[-1])]
        if np.isfinite(h).all():
            _, kind = classify(*h)
            st.info(f"Hessian classification at the final stationary point: {kind}. A small gradient does not prove a global minimum.")
    if k == run.steps:
        st.caption(f"This is the last point: the run stopped here ({run.status}).")

# ---------------------------------------------------------------------------
# Tab 3: optimizer race (Feature 3).
# ---------------------------------------------------------------------------
def tab_race():
    """GD vs Momentum vs Adam from the same start."""
    c = st.columns(6)
    start = start_inputs("race", c)
    lrs = {name: c[2 + i].number_input(f"{name} lr", value=float(P["race_lr"][name]), min_value=0.00001,
                                       step=P["race_lr"][name] / 2, format="%.4f", key=f"race{name}{key}")
           for i, name in enumerate(METHODS)}
    steps = c[5].slider("max steps", 1, MAX_STEPS, int(P["steps"]), key=f"racesteps{key}")
    with st.expander("Momentum / Adam settings (β)"):
        beta = st.slider("β (momentum decay, also Adam's β1)", 0.0, 0.99, 0.9, 0.01, key=f"beta{key}")

    runs = [run_optimizer(L, name, start, lrs[name], steps, beta=beta) for name in METHODS]
    show(plots.animated_paths_figure(L, xr, yr, runs))

    show(plots.loss_chart(runs))
    label("Results")
    table = pd.DataFrame([{"Optimizer": r.method, "lr": lrs[r.method], "Steps taken": r.steps,
                           "Final x": r.path[-1][0], "Final y": r.path[-1][1], "Final f": r.losses[-1],
                           "Status": r.status} for r in runs])
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.5g") for c in ["lr", "Final x", "Final y", "Final f"]})
    ok = [r for r in runs if r.status not in ("diverged", "unbounded below")]
    if ok:
        best = min(ok, key=lambda r: r.losses[-1])
        st.success(f"🏆 Lowest final loss: **{best.method}** with f = {fmt(best.losses[-1])}")
    csv = table.to_csv(index=False)
    if sys.platform == "emscripten":  # browser version: no server for st.download_button to fetch from
        data = base64.b64encode(csv.encode()).decode()
        st.iframe(f'<a download="optimizer-race.csv" href="data:text/csv;base64,{data}" '
                  'style="display:inline-block;padding:8px 12px;border:1px solid #33406b;border-radius:8px;'
                  'color:#dbe4ff;background:#111833;font:14px sans-serif;text-decoration:none">'
                  'Download race results (CSV)</a>', height=56)
    else:
        st.download_button("Download race results (CSV)", csv,
                           file_name="optimizer-race.csv", mime="text/csv", key=f"racecsv{key}")
    st.caption("Compare final loss and number of steps together. Different learning rates and optimizer settings affect fairness; no method is universally fastest.")
    st.caption("GD: x ← x − lr·∇f.  Momentum: v ← βv + ∇f, x ← x − lr·v.  "
                   "Adam: scales each step by a running average of past gradients and squared gradients.")

# ---------------------------------------------------------------------------
# Tab 4: learning-rate demo with divergence detection (Feature 4).
# ---------------------------------------------------------------------------
def tab_learning_rate():
    """Learning-rate slider, divergence label, sweep chart and theory check."""
    LR_CHOICES = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.015, 0.02, 0.05, 0.1, 0.2,
                  0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.2, 1.5, 2.0]
    default_lr = min(LR_CHOICES, key=lambda v: abs(v - P["lr"]))
    c = st.columns([1, 1, 4])
    start = start_inputs("lr", c)
    lr = c[2].select_slider("learning rate (drag right to make it blow up)", LR_CHOICES, value=default_lr, key=f"lrsel{key}")
    steps = min(int(P["steps"]), 300)          # fixed and capped so the sweep below stays fast
    run = run_optimizer(L, "Gradient Descent", start, lr, steps)

    badge(run.status, f"  ·  lr = {lr}  ·  {run.steps} steps  ·  final f = {fmt(run.losses[-1])}")
    show(plots.animated_paths_figure(L, xr, yr, [run], height=520))

    left, right = st.columns(2)
    with left:
        show(plots.loss_chart([run], height=320))
    with right:
        show(plots.lr_sweep_chart(*lr_sweep(text, start, steps), chosen_lr=lr))

    # Theory: near a minimum, GD is stable only if lr < 2 / (largest eigenvalue of the Hessian).
    safe = run_optimizer(L, "Gradient Descent", start, P["lr"], P["steps"])
    if safe.status == "converged":
        a, b = safe.path[-1]
        fxx, fyy, fxy = (float(v) for v in L.hessian_parts(a, b))
        lam = np.linalg.eigvalsh([[fxx, fxy], [fxy, fyy]]).max()
        if np.linalg.eigvalsh([[fxx, fxy], [fxy, fyy]]).min() > 0:
            st.info(f"📏 **Theory check.** Near the minimum ({fmt(a)}, {fmt(b)}) the Hessian's largest eigenvalue is "
                    f"λmax = {fmt(lam)}. Gradient descent is stable only when lr < 2/λmax = **{fmt(2 / lam)}**. "
                    "This is a local quadratic stability condition, not a global convergence guarantee.")

# ---------------------------------------------------------------------------
# Tab 5: critical points and the second derivative test (Feature 5).
# ---------------------------------------------------------------------------
def tab_critical_points():
    """Critical points from SymPy, classified with the second derivative test."""
    rows, method = get_critical_points(text, tuple(xr), tuple(yr))
    left, right = st.columns(2)
    with left:
        label("1 · Solve both partial derivatives = 0")
        st.latex(sp.latex(L.fx) + " = 0")
        st.latex(sp.latex(L.fy) + " = 0")
        st.caption(f"Found {len(rows)} critical point(s) in the plotted area. Method: {method}.")
    with right:
        label("2 · Second derivative test")
        st.latex(r"D = f_{xx}f_{yy} - f_{xy}^2")
        st.markdown("- D > 0 and fxx > 0 → **minimum** 🟢\n- D > 0 and fxx < 0 → **maximum** 🔴\n"
                    "- D < 0 → **saddle point** 🟠\n- D = 0 → test is inconclusive")
    show(plots.critical_points_figure(L, xr, yr, rows))
    if rows:
        df = pd.DataFrame(rows).rename(columns={"type": "Type", "found_by": "Found by"})
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.5g") for c in ["x", "y", "f", "fxx", "fyy", "fxy", "D"]})
    else:
        st.info("No isolated critical points were found. A numerical search can miss roots, and flat curves of stationary points may need symbolic analysis.")

# ---------------------------------------------------------------------------
# Tab 6: tangent plane and gradient arrow (Feature 6).
# ---------------------------------------------------------------------------
def tab_tangent_plane():
    """Tangent plane equation and gradient arrow at a chosen point."""
    c = st.columns(2)
    a = c[0].number_input("point a (x)", value=float(P["point"][0]), step=0.1, key=f"tpa{key}")
    b = c[1].number_input("point b (y)", value=float(P["point"][1]), step=0.1, key=f"tpb{key}")
    f0, fx, fy = tangent_plane(L, a, b)
    if not all(np.isfinite([f0, fx, fy])):
        st.error("f or its derivatives are not defined at that point. Pick another point.")
    else:
        const = f0 - fx * a - fy * b
        st.latex(rf"z = f(a,b) + f_x(a,b)(x-a) + f_y(a,b)(y-b) = {fmt(f0)} + ({fmt(fx)})(x {signed(-a)}) + ({fmt(fy)})(y {signed(-b)})")
        st.latex(rf"\Rightarrow\quad z = {fmt(fx)}\,x {signed(fy)}\,y {signed(const)}")
        m = st.columns(4)
        m[0].metric("f(a, b)", fmt(f0))
        m[1].metric("∇f(a, b)", f"({fmt(fx)}, {fmt(fy)})")
        m[2].metric("|∇f| (steepest slope)", fmt(np.hypot(fx, fy)))
        m[3].metric("direction of ∇f", f"{np.degrees(np.arctan2(fy, fx)):.1f}°")
        show(plots.tangent_plane_figure(L, xr, yr, a, b, f0, fx, fy))
        st.caption("Pink: the tangent plane, the best flat approximation of the surface at (a, b). "
                   "Orange arrow: ∇f, steepest uphill. Green arrow: −∇f, the direction gradient descent moves. "
                   "The gradient is always perpendicular to the contour line through the point.")


# ---------------------------------------------------------------------------
# Draw the six tabs. Each runs inside try/except so one bad input can never crash the page.
# ---------------------------------------------------------------------------
TABS = {"🏔️ Landscape": tab_landscape, "⚽ Gradient descent": tab_descent, "🏁 Optimizer race": tab_race,
        "🎚️ Learning rate": tab_learning_rate, "📍 Critical points": tab_critical_points, "📐 Tangent plane": tab_tangent_plane}
for tab, draw in zip(st.tabs(list(TABS)), TABS.values()):
    with tab:
        try:
            draw()
        except Exception as err:
            st.error(f"⚠️ This tab could not be drawn for this function ({type(err).__name__}: {err}). "
                     "Try a different function, start point or a smaller learning rate.")
