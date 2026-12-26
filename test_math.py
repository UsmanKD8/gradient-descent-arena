"""
test_math.py - checks the maths against answers we know by hand.

Run:  python test_math.py      (prints a PASS/FAIL report, exits with 1 if anything fails)
"""
import sys

import numpy as np
import sympy as sp

from functions import PRESETS, build_landscape, classify, critical_points, parse_function, tangent_plane, x, y
from optimizers import run_optimizer

results = []


def check(name, ok, detail=""):
    """Record one test result and print it."""
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ->  {detail}" if detail else ""))


def near(p, q, tol=1e-6):
    return np.allclose(np.asarray(p, float), np.asarray(q, float), atol=tol)


bowl = build_landscape(PRESETS["Bowl"]["expr"])
saddle = build_landscape(PRESETS["Saddle"]["expr"])
rosen = build_landscape(PRESETS["Rosenbrock"]["expr"])
himmel = build_landscape(PRESETS["Himmelblau"]["expr"])

print("== 1. Symbolic derivatives ==")
check("bowl fx = 2x, fy = 2y", sp.simplify(bowl.fx - 2 * x) == 0 and sp.simplify(bowl.fy - 2 * y) == 0, f"{bowl.fx}, {bowl.fy}")
check("saddle fxx = 2, fyy = -2, fxy = 0", (saddle.fxx, saddle.fyy, saddle.fxy) == (2, -2, 0))
rx = -2 * (1 - x) - 400 * x * (y - x ** 2)
check("Rosenbrock fx = -2(1-x) - 400x(y-x^2)", sp.simplify(rosen.fx - rx) == 0, str(sp.expand(rosen.fx)))
check("Rosenbrock fy = 200(y-x^2)", sp.simplify(rosen.fy - 200 * (y - x ** 2)) == 0)
# Symbolic gradient vs a numerical finite difference at a random point.
a, b, h = 0.7, -1.3, 1e-6
fd = [(himmel.f(a + h, b) - himmel.f(a - h, b)) / (2 * h), (himmel.f(a, b + h) - himmel.f(a, b - h)) / (2 * h)]
check("Himmelblau gradient matches finite differences", near(himmel.grad(a, b), fd, 1e-4), f"{himmel.grad(a, b)} vs {np.round(fd, 6)}")

print("\n== 2. Critical points + second derivative test ==")
rows, _ = critical_points(bowl, (-3, 3), (-3, 3))
check("bowl: one minimum at (0, 0)", len(rows) == 1 and near((rows[0]["x"], rows[0]["y"]), (0, 0)) and rows[0]["type"] == "minimum",
      f"D = {rows[0]['D']}")
rows, _ = critical_points(saddle, (-2, 2), (-2, 2))
check("saddle: saddle point at (0, 0), D = -4", len(rows) == 1 and rows[0]["type"] == "saddle" and near(rows[0]["D"], -4))
rows, _ = critical_points(rosen, (-2, 2), (-1, 3))
check("Rosenbrock: one minimum at (1, 1)", len(rows) == 1 and near((rows[0]["x"], rows[0]["y"]), (1, 1)) and rows[0]["type"] == "minimum",
      f"f = {rows[0]['f']:.2e}")
rows, _ = critical_points(himmel, (-5, 5), (-5, 5))
kinds = sorted(r["type"] for r in rows)
check("Himmelblau: 4 minima, 1 maximum, 4 saddles", kinds == ["maximum"] + ["minimum"] * 4 + ["saddle"] * 4, str(kinds))
check("Himmelblau: (3, 2) is a minimum with f = 0",
      any(near((r["x"], r["y"]), (3, 2)) and r["type"] == "minimum" and abs(r["f"]) < 1e-9 for r in rows))
check("classify(): max and inconclusive", classify(-2, -2, 0)[1] == "maximum" and classify(0, 5, 0)[1].startswith("inconclusive"))
mx = build_landscape("-(x^2) - y^2 + 4")
rows, _ = critical_points(mx, (-2, 2), (-2, 2))
check("-(x^2+y^2)+4: maximum at (0, 0), f = 4", len(rows) == 1 and rows[0]["type"] == "maximum" and near(rows[0]["f"], 4))

print("\n== 3. Optimizer steps ==")
r = run_optimizer(bowl, "Gradient Descent", (2.0, 1.0), 0.1, 1)
# By hand: grad at (2,1) = (4, 2); x1 = 2 - 0.1*4 = 1.6, y1 = 1 - 0.1*2 = 0.8
check("one GD step on bowl from (2,1), lr 0.1 -> (1.6, 0.8)", near(r.path[1], (1.6, 0.8)), str(r.path[1]))
r = run_optimizer(bowl, "Momentum", (2.0, 1.0), 0.1, 2, beta=0.9)
# By hand: v1 = (4,2), p1 = (1.6,0.8); g1 = (3.2,1.6), v2 = 0.9*(4,2)+(3.2,1.6) = (6.8,3.4), p2 = (1.6,0.8) - 0.1*(6.8,3.4) = (0.92, 0.46)
check("two Momentum steps on bowl -> (0.92, 0.46)", near(r.path[2], (0.92, 0.46)), str(r.path[2]))
r = run_optimizer(bowl, "Adam", (2.0, 1.0), 0.1, 1)
# By hand: first Adam step has m_hat = g, s_hat = g^2, so step = lr * sign(g) = 0.1 in each coordinate.
check("first Adam step moves exactly lr per coordinate -> (1.9, 0.9)", near(r.path[1], (1.9, 0.9), 1e-6), str(r.path[1]))
r = run_optimizer(bowl, "Gradient Descent", (2.5, 2.0), 0.1, 500)
# Stops when |grad| = 2|p| < 1e-5, so the point is within 5e-6 of (0, 0).
check("GD on bowl converges to (0, 0)", r.status == "converged" and near(r.path[-1], (0, 0), 1e-5), f"{r.steps} steps")
for method, lr in [("Momentum", 0.0005), ("Adam", 0.05)]:
    r = run_optimizer(rosen, method, (-1.5, 2.5), lr, 5000)
    check(f"{method} on Rosenbrock reaches (1, 1)", near(r.path[-1], (1, 1), 1e-2), f"{np.round(r.path[-1], 4)}, f = {r.losses[-1]:.2e}")
r = run_optimizer(himmel, "Gradient Descent", (1, 1), 0.01, 2000)
check("GD on Himmelblau from (1,1) reaches the minimum (3, 2)", r.status == "converged" and near(r.path[-1], (3, 2), 1e-5))

print("\n== 4. Divergence detection ==")
# Bowl: x_new = (1 - 2*lr) x. Stable iff |1 - 2lr| < 1, i.e. lr < 1.
check("bowl lr = 0.9 converges", run_optimizer(bowl, "Gradient Descent", (2.5, 2), 0.9, 300).status == "converged")
r = run_optimizer(bowl, "Gradient Descent", (2.5, 2), 1.1, 300)
check("bowl lr = 1.1 is labelled DIVERGED", r.status == "diverged", f"stopped after {r.steps} steps")
r = run_optimizer(rosen, "Gradient Descent", (-1.5, 2.5), 0.01, 300)
check("Rosenbrock lr = 0.01 is labelled DIVERGED", r.status == "diverged", f"stopped after {r.steps} steps")
r = run_optimizer(saddle, "Gradient Descent", (1.8, 0.05), 0.1, 300)
check("saddle: descent is labelled 'unbounded below'", r.status == "unbounded below")

print("\n== 5. Tangent plane ==")
f0, fx, fy = tangent_plane(bowl, 1, 2)
check("bowl at (1,2): f = 5, fx = 2, fy = 4  (z = 2x + 4y - 5)", near((f0, fx, fy), (5, 2, 4)))

print("\n== 6. Friendly errors for bad input ==")
for bad in ["", "x +* ", "z + 1", "__import__('os')", "x" * 300]:
    try:
        parse_function(bad)
        check(f"rejects {bad[:20]!r}", False)
    except ValueError as e:
        check(f"rejects {bad[:20]!r}", True, str(e)[:70])
check("accepts 2xy + x^2 (implicit * and ^)", sp.simplify(parse_function("2xy + x^2") - (2 * x * y + x ** 2)) == 0)

print("\n== 7. Input robustness ==")
for bad in ["x.__class__", "sin(x).evalf()", "x[0]", "x ^ 1000", "()", "x + lambda"]:
    try:
        parse_function(bad)
        check(f"rejects {bad!r}", False)
    except ValueError:
        check(f"rejects {bad!r}", True)
check("Python-style power notation remains usable", sp.simplify(parse_function("x ** 2") - x**2) == 0)
check("allowed functions remain usable", near(build_landscape("sin(x)*cos(y)").f(0,0),0))
for lr in (0, -0.01, float("nan")):
    try:
        run_optimizer(bowl, "Gradient Descent", (1,1), lr, 10)
        check(f"rejects invalid rate {lr}", False)
    except ValueError:
        check(f"rejects invalid rate {lr}", True)
print(f"\n{sum(results)}/{len(results)} checks passed.")
sys.exit(0 if all(results) else 1)
