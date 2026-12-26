"""
functions.py - the "landscapes" (surfaces z = f(x, y)) and all calculus on them.

Everything symbolic is done with SymPy (exact derivatives), then turned into fast
NumPy functions with sympy.lambdify so we can evaluate them on whole grids.
"""
import sys
import threading
import time
import re
from dataclasses import dataclass

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

# The two variables used everywhere. real=True tells SymPy to ignore complex answers.
x, y = sp.symbols("x y", real=True)

# ---------------------------------------------------------------------------
# Preset landscapes. Each one carries "good demo" defaults so every tab looks
# right on first open: plot range, start point, learning rate, step count,
# and a learning rate per optimizer for the race.
# ---------------------------------------------------------------------------
PRESETS = {
    "Himmelblau": dict(
        expr="(x^2 + y - 11)^2 + (x + y^2 - 7)^2",
        xr=(-5, 5), yr=(-5, 5), start=(0.0, -4.0), lr=0.003, steps=300, point=(1.0, 0.5),
        race_lr={"Gradient Descent": 0.004, "Momentum": 0.001, "Adam": 0.1},
        note="Four equal minima (f = 0), one maximum and four saddles. Where you end up depends on where you start.",
    ),
    "Bowl": dict(
        expr="x^2 + y^2",
        xr=(-3, 3), yr=(-3, 3), start=(2.5, 2.0), lr=0.1, steps=100, point=(1.0, 2.0),
        race_lr={"Gradient Descent": 0.05, "Momentum": 0.05, "Adam": 0.2},
        note="The simplest convex surface. One global minimum at (0, 0).",
    ),
    "Saddle": dict(
        expr="x^2 - y^2",
        xr=(-2, 2), yr=(-2, 2), start=(1.8, 0.05), lr=0.1, steps=40, point=(1.0, 0.5),
        race_lr={"Gradient Descent": 0.1, "Momentum": 0.05, "Adam": 0.1},
        note="A saddle at (0, 0): minimum along x, maximum along y. No minimum exists; descent slides off.",
    ),
    "Rosenbrock": dict(
        expr="(1 - x)^2 + 100*(y - x^2)^2",
        xr=(-2, 2), yr=(-1, 3), start=(-1.5, 2.5), lr=0.001, steps=2000, point=(-0.5, 1.5),
        race_lr={"Gradient Descent": 0.001, "Momentum": 0.0005, "Adam": 0.05},
        note="A long curved valley. Minimum at (1, 1). Easy to find the valley, hard to walk along it.",
    ),
}

# Hard limits that keep the app fast and safe.
MAX_EXPR_LENGTH = 200
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


@dataclass
class Landscape:
    """A surface f(x, y) with its symbolic derivatives and NumPy versions of them."""
    expr: sp.Expr      # f
    fx: sp.Expr        # df/dx
    fy: sp.Expr        # df/dy
    fxx: sp.Expr       # d2f/dx2
    fyy: sp.Expr       # d2f/dy2
    fxy: sp.Expr       # d2f/dxdy
    num: dict          # name -> NumPy function of (x, y)

    def f(self, a, b):
        """Height of the surface at (a, b). Works on numbers or whole arrays."""
        return self.num["f"](a, b)

    def grad(self, a, b):
        """Gradient vector [fx, fy] at the point (a, b)."""
        return np.array([self.num["fx"](a, b), self.num["fy"](a, b)], dtype=float)

    def hessian_parts(self, a, b):
        """Second derivatives (fxx, fyy, fxy) at (a, b), used by the second derivative test."""
        return self.num["fxx"](a, b), self.num["fyy"](a, b), self.num["fxy"](a, b)


def parse_function(text: str) -> sp.Expr:
    """Turn user text like 'x^2 + 3xy' into a SymPy expression, or raise a friendly ValueError."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Please type a function of x and y, for example  x^2 + y^2.")
    if len(text) > MAX_EXPR_LENGTH:
        raise ValueError(f"That formula is too long (max {MAX_EXPR_LENGTH} characters).")
    # Token-level allowlist before SymPy's parser (which otherwise evaluates Python).
    # Implicit multiplication of x/y is supported, but attribute access, strings,
    # containers, Python keywords and arbitrary function names are not.
    allowed = {"sin", "cos", "tan", "exp", "log", "sqrt", "abs", "pi", "E"}
    if not re.fullmatch(r"[0-9a-zA-Z+*/^().\- \t]+", text):
        raise ValueError("Only mathematical expressions are allowed.")
    for token in re.findall(r"[A-Za-z]+", text):
        if token not in allowed and not re.fullmatch(r"[xy]+", token):
            raise ValueError(f"Unknown variable or function: {token}. Use x and y.")
    if re.search(r"\.(?!\d)|(?<!\d)\.(?!\d)|\d{12,}|(?:\^|\*\*)\s*\(?\s*[-+]?\d{3,}", text):
        raise ValueError("Use moderate powers, no attribute access or very large numbers.")
    local = {"x": x, "y": y, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
             "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs,
             "pi": sp.pi, "E": sp.E}
    safe = {"Symbol": sp.Symbol, "Integer": sp.Integer, "Float": sp.Float,
            "Rational": sp.Rational, "Add": sp.Add, "Mul": sp.Mul, "Pow": sp.Pow,
            "__builtins__": {}}
    try:
        expr = parse_expr(text, local_dict=local, global_dict=safe,
                          transformations=_TRANSFORMS, evaluate=False)
    except Exception:
        raise ValueError("Could not read the formula. Check brackets and operators.")
    if not isinstance(expr, sp.Expr):
        raise ValueError("Type a single mathematical expression.")
    for power in expr.atoms(sp.Pow):
        if power.exp.is_number and not power.exp.free_symbols:
            try:
                if abs(float(power.exp)) > 100:
                    raise ValueError("Use powers between -100 and 100.")
            except (TypeError, OverflowError):
                raise ValueError("Power must be finite and real.")
    if not isinstance(expr, sp.Expr):
        raise ValueError("That is not a single formula. Type an expression like x^2 - y^2.")
    extra = expr.free_symbols - {x, y}
    if extra:
        names = ", ".join(sorted(str(s) for s in extra))
        raise ValueError(f"Unknown variable(s): {names}. Only x and y are allowed.")
    return sp.simplify(expr)


def _numpy_func(e: sp.Expr):
    """lambdify, but always return a float array the same shape as the input
    (a constant like fxx = 2 would otherwise come back as a single number)."""
    # Derivatives of abs(x) or sign(x) contain DiracDelta / Heaviside, which NumPy doesn't know.
    # DiracDelta is 0 everywhere except one line, so 0 is the right value on a grid.
    extras = {"DiracDelta": lambda v, *k: np.zeros_like(np.asarray(v, dtype=float)),
              "Heaviside": lambda v, h=0.5: np.heaviside(v, h)}
    raw = sp.lambdify((x, y), e, modules=[extras, "numpy"])

    def func(a, b):
        with np.errstate(all="ignore"):  # overflow / divide-by-zero become inf / nan, not crashes
            out = np.asarray(raw(a, b), dtype=float)
        return np.broadcast_to(out, np.broadcast(np.asarray(a), np.asarray(b)).shape).copy()

    return func


def build_landscape(text: str) -> Landscape:
    """Parse the formula and compute every derivative we need, symbolically, once."""
    f = parse_function(text)
    fx, fy = sp.diff(f, x), sp.diff(f, y)                      # first partial derivatives
    fxx, fyy, fxy = sp.diff(fx, x), sp.diff(fy, y), sp.diff(fx, y)  # second partial derivatives
    parts = {"f": f, "fx": fx, "fy": fy, "fxx": fxx, "fyy": fyy, "fxy": fxy}
    num = {name: _numpy_func(e) for name, e in parts.items()}

    # Sanity check: every part must evaluate, and f must give a real number somewhere sensible.
    a, b = np.array([0.3, 1.1]), np.array([0.7, -0.4])
    try:
        values = {name: fn(a, b) for name, fn in num.items()}
    except Exception:
        raise ValueError("NumPy cannot evaluate this function or its derivatives. Try a simpler formula.")
    if not np.isfinite(values["f"]).any():
        raise ValueError("That function gives no real values near the origin. Try another one.")
    return Landscape(f, fx, fy, fxx, fyy, fxy, num)


# ---------------------------------------------------------------------------
# Critical points: where fx = 0 and fy = 0 at the same time.
# ---------------------------------------------------------------------------
def classify(fxx: float, fyy: float, fxy: float, tol: float = 1e-9) -> tuple[float, str]:
    """Second derivative test. D = fxx*fyy - fxy^2.
    D > 0 and fxx > 0 -> minimum; D > 0 and fxx < 0 -> maximum; D < 0 -> saddle; D = 0 -> test fails."""
    D = fxx * fyy - fxy ** 2
    if D > tol:
        return D, "minimum" if fxx > 0 else "maximum"
    if D < -tol:
        return D, "saddle"
    return D, "inconclusive (D = 0)"


class _SolveTimeout(BaseException):
    """BaseException, so SymPy's own `except Exception` blocks can't swallow it."""


def _run_with_deadline(work, timeout: float) -> None:
    """Thread-free time limit, for the browser version (Pyodide can't start threads)."""
    deadline = time.monotonic() + timeout

    def check(frame, event, arg):
        if time.monotonic() > deadline:
            raise _SolveTimeout

    previous = sys.getprofile()
    sys.setprofile(check)
    try:
        work()
    except _SolveTimeout:
        pass
    finally:
        sys.setprofile(previous)


def _exact_solutions(L: Landscape, timeout: float) -> list[tuple[float, float]]:
    """Try sympy.solve on fx = 0, fy = 0. Runs in a background thread so a hard system
    can't freeze the app; if it takes longer than `timeout` seconds we just give up."""
    box = {}

    def work():
        try:
            box["sols"] = sp.solve([L.fx, L.fy], [x, y], dict=True)
        except Exception:
            box["sols"] = []

    # ponytail: a timed-out solve keeps running in its daemon thread until it finishes; fine for a local app.
    t = threading.Thread(target=work, daemon=True)
    try:
        t.start()
    except RuntimeError:  # no thread support in the browser
        _run_with_deadline(work, timeout)
    else:
        t.join(timeout)

    points = []
    for s in box.get("sols", []):
        if x not in s or y not in s:
            continue  # a whole line of solutions (e.g. f = x^2): skip, numeric search handles it
        try:
            a, b = complex(s[x].evalf()), complex(s[y].evalf())
        except (TypeError, ValueError):
            continue  # still contains a free symbol, e.g. x = 2*pi*n
        if abs(a.imag) < 1e-9 and abs(b.imag) < 1e-9:
            points.append((a.real, b.real))
    return points


def _numeric_solutions(L: Landscape, xr, yr, seeds: int = 15, iters: int = 60) -> list[tuple[float, float]]:
    """Newton's method for grad = 0, started from a grid of seed points across the plot.
    This finds the points that exact solving misses (e.g. Himmelblau has 9, sympy.solve finds 4).
    Newton step:  [dx, dy] = H^-1 * grad,  where H = [[fxx, fxy], [fxy, fyy]] is the Hessian."""
    a, b = (g.ravel() for g in np.meshgrid(np.linspace(*xr, seeds), np.linspace(*yr, seeds)))
    with np.errstate(all="ignore"):
        for _ in range(iters):                       # all seeds move at once (vectorised)
            gx, gy = L.grad(a, b)
            fxx, fyy, fxy = L.hessian_parts(a, b)
            det = fxx * fyy - fxy ** 2               # determinant of H (same D as the 2nd derivative test)
            a = a - (fyy * gx - fxy * gy) / det      # 2x2 inverse written out by hand
            b = b - (fxx * gy - fxy * gx) / det
        ok = np.isfinite(a) & np.isfinite(b) & (np.hypot(*L.grad(a, b)) < 1e-7)

    # Polish each distinct candidate to full precision with sympy.nsolve.
    points = []
    for a0, b0 in zip(a[ok], b[ok]):
        if any(np.hypot(a0 - c, b0 - d) < 1e-4 for c, d in points):
            continue
        try:
            sol = sp.nsolve([L.fx, L.fy], [x, y], [a0, b0], tol=1e-15)
            points.append((float(sol[0]), float(sol[1])))
        except Exception:
            points.append((float(a0), float(b0)))  # already accurate to 1e-7, keep it
    return points


def critical_points(L: Landscape, xr, yr, timeout: float = 1.5) -> tuple[list[dict], str]:
    """Numerically discovered and exact isolated critical points inside the plot range.
    Returns (rows, method) where method says how they were found."""
    exact = _exact_solutions(L, timeout)
    numeric = _numeric_solutions(L, xr, yr)

    # Merge both lists, dropping duplicates (points closer than 1e-5) and points off the plot.
    found: list[tuple[float, float, bool]] = []
    for (a, b), is_exact in [(p, True) for p in exact] + [(p, False) for p in numeric]:
        inside = xr[0] - 1e-9 <= a <= xr[1] + 1e-9 and yr[0] - 1e-9 <= b <= yr[1] + 1e-9
        if inside and all(np.hypot(a - c, b - d) > 1e-5 for c, d, _ in found):
            found.append((a, b, is_exact))

    rows = []
    for a, b, is_exact in sorted(found):
        fxx, fyy, fxy = (float(v) for v in L.hessian_parts(a, b))
        D, kind = classify(fxx, fyy, fxy)
        rows.append(dict(x=a, y=b, f=float(L.f(a, b)), fxx=fxx, fyy=fyy, fxy=fxy, D=D,
                         type=kind, found_by="sympy.solve" if is_exact else "sympy.nsolve"))
    numeric_only = sum(r["found_by"] == "sympy.nsolve" for r in rows)
    method = "exact (sympy.solve)" if not numeric_only else f"sympy.solve + Newton/sympy.nsolve ({numeric_only} found numerically)"
    return rows, method


def tangent_plane(L: Landscape, a: float, b: float) -> tuple[float, float, float]:
    """Tangent plane at (a, b):  z = f(a,b) + fx(a,b)(x - a) + fy(a,b)(y - b).
    Returns (f(a,b), fx(a,b), fy(a,b)), the three numbers that define it."""
    fx, fy = L.grad(a, b)
    return float(L.f(a, b)), float(fx), float(fy)
