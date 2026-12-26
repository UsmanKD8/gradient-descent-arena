# Gradient Descent Arena: explained simply

This file explains every feature: the formula, a small example worked by hand, why it matters
for AI, and which function in the code does it. At the end there are 10 likely viva questions.

**The big idea in one paragraph.** Training an AI model means finding the weights that make the
*loss* (the error) as small as possible. The loss is a function of the weights, like a landscape
of hills and valleys. We can't see the whole landscape, but at any point we can compute the
**partial derivatives**, which tell us the slope in each direction. The gradient points uphill, so we
take a small step the opposite way, downhill, and repeat. That is gradient descent. Real models
have millions of weights; this app uses just two (x and y) so we can *see* the landscape in 3D.

---

## 1. Landscapes and partial derivatives

**Formulas**

- Partial derivative with respect to x, `fx`: differentiate f treating y as a constant.
- Partial derivative with respect to y, `fy`: differentiate f treating x as a constant.
- Gradient: `∇f = (fx, fy)`. It points in the direction of steepest **increase**.
- Second partials: `fxx`, `fyy`, `fxy` (derivative of fx with respect to y). They describe curvature.

The four built-in surfaces:

| Name | f(x, y) | What's special |
|---|---|---|
| Bowl | x² + y² | One minimum at (0, 0). The easy case. |
| Saddle | x² − y² | Goes up along x, down along y. No minimum. |
| Rosenbrock | (1 − x)² + 100(y − x²)² | Long curved valley, minimum at (1, 1). Hard for plain GD. |
| Himmelblau | (x² + y − 11)² + (x + y² − 7)² | Four minima. The answer depends on where you start. |

**Worked example.** f = x² + y² at the point (1, 2):
- fx = 2x = 2·1 = **2**, fy = 2y = 2·2 = **4**, so ∇f = (2, 4).
- fxx = 2, fyy = 2, fxy = 0.

**Why it matters for AI.** Every training step of a neural network computes exactly this: the partial
derivative of the loss with respect to every weight (backpropagation is the chain rule applied
to do it efficiently).

**In the code.**
- `functions.parse_function()` turns your text (e.g. `x^2 + 3xy`) into a SymPy expression, with friendly errors.
- `functions.build_landscape()` differentiates it with `sympy.diff` and turns each derivative into a fast NumPy function with `sympy.lambdify`.
- `plots.landscape_figure()` draws the 3D surface and the contour map side by side. Steep surfaces (Rosenbrock) get log-spaced contours so the valley is visible.
- `app.tab_landscape()` shows it all.

---

## 2. Gradient descent animation

**Formula** (lr = learning rate, the step size):

```
x_new = x − lr · fx(x, y)
y_new = y − lr · fy(x, y)
```

We subtract because the gradient points uphill and we want to go downhill. Repeat until the
gradient is almost zero (|∇f| < 0.00001), which means we're at a flat point.

**Worked example.** f = x² + y², start (2, 1), lr = 0.1.

| step | point | fx = 2x | fy = 2y | f |
|---|---|---|---|---|
| 0 | (2, 1) | 4 | 2 | 5 |
| 1 | (2 − 0.1·4, 1 − 0.1·2) = **(1.6, 0.8)** | 3.2 | 1.6 | 3.2 |
| 2 | (1.6 − 0.32, 0.8 − 0.16) = **(1.28, 0.64)** | 2.56 | 1.28 | 2.048 |

Each step multiplies the point by 0.8, so it slides smoothly to the minimum (0, 0).

**Why it matters for AI.** This is the basic training loop of machine learning: compute
gradient, step against it, repeat.

**In the code.**
- `optimizers.run_optimizer(L, "Gradient Descent", start, lr, steps)` runs the loop and records the path.
- `plots.animated_paths_figure()` builds one Plotly figure with both panels and one animation frame per chosen step, so Play/Pause moves the ball on the 3D surface and the contour map together.
- `app.tab_descent()` holds the inputs.

---

## 3. Optimizer race: GD vs Momentum vs Adam

**Formulas** (g = gradient at the current point, t = step number):

```
Gradient Descent:  p = p − lr·g

Momentum:          v = β·v + g              (β = 0.9: remember 90% of the old direction)
                   p = p − lr·v

Adam:              m = β1·m + (1 − β1)·g     (average gradient: the direction)
                   s = β2·s + (1 − β2)·g²    (average squared gradient: how big)
                   m̂ = m / (1 − β1^t),  ŝ = s / (1 − β2^t)   (bias correction, m and s start at 0)
                   p = p − lr · m̂ / (√ŝ + ε)
```

Plain-English version:
- **Momentum** is a heavy ball: it builds up speed in a consistent direction and rolls through small bumps.
- **Adam** gives each coordinate its own step size: steep directions get smaller steps, flat directions get bigger ones.

**Worked example.** f = x² + y², start (2, 1), lr = 0.1.
- Momentum step 1: v = (4, 2), p = (2, 1) − 0.1·(4, 2) = (1.6, 0.8) (same as GD).
- Momentum step 2: g = (3.2, 1.6), v = 0.9·(4, 2) + (3.2, 1.6) = (6.8, 3.4), p = (1.6, 0.8) − 0.1·(6.8, 3.4) = **(0.92, 0.46)**. GD was only at (1.28, 0.64): momentum is faster.
- Adam step 1: m̂ = g = (4, 2) and ŝ = g² = (16, 4), so the step is 0.1 · (4/4, 2/2) = (0.1, 0.1) and p = **(1.9, 0.9)**. Adam's first step is exactly lr in each coordinate, whatever the slope.

**What you'll see.** On Rosenbrock (default settings, 2000 steps): GD crawls along the valley and
stops around (0.50, 0.24); Momentum gets to about (0.99, 0.98); Adam reaches (1, 1). On
Himmelblau, Momentum shoots past the nearest valley and lands in a *different* minimum.

**Why it matters for AI.** Adam (and its variant AdamW) is the default optimizer for training
most modern neural networks, including large language models. Momentum is standard for image models.

**In the code.** `optimizers.run_optimizer()` has all three update rules side by side
(an `if / elif` on the method name). `plots.loss_chart()` draws loss vs iteration;
`app.tab_race()` builds the results table.

---

## 4. Learning rate and divergence

**Formula.** For the bowl, one coordinate: `x_new = x − lr·2x = (1 − 2·lr)·x`.

**Worked example.**

| lr | multiplier (1 − 2·lr) | what happens |
|---|---|---|
| 0.1 | 0.8 | smooth slide to 0 |
| 0.5 | 0 | lands on the minimum in one step |
| 0.9 | −0.8 | zig-zags across the minimum, but still converges |
| 1.0 | −1 | bounces between x and −x forever |
| 1.1 | −1.2 | every jump is 20% bigger: **diverges** |

So for the bowl, gradient descent works only if lr < 1. The general rule near a minimum is
`lr < 2 / λmax`, where λmax is the largest eigenvalue of the Hessian matrix
`[[fxx, fxy], [fxy, fyy]]` (for the bowl λmax = 2, so lr < 1). The app computes this limit live.

**How the app detects divergence.** A run is labelled:
- **DIVERGED** if any value becomes infinite / not a number, or |f|, |x| or |y| goes above 10¹⁰, or the loss ends up more than 1000× above where it started.
- **Unbounded below** if f keeps dropping forever (e.g. the saddle): not a learning-rate problem, the surface simply has no minimum.
- **Converged** if the gradient length drops below 0.00001.

**Why it matters for AI.** The learning rate is the most important setting when training a model.
Too small: training takes forever. Too large: the loss explodes (shows up as `NaN` in training logs).

**In the code.** The checks are in `optimizers.run_optimizer()` and `optimizers._final_status()`.
`app.lr_sweep()` runs GD for 40 learning rates and `plots.lr_sweep_chart()` plots them;
`app.tab_learning_rate()` shows the red DIVERGED badge and the 2/λmax theory check.

---

## 5. Critical points and the second derivative test

**Formulas.**
- A critical point is where **fx = 0 and fy = 0** at the same time (the surface is flat).
- Second derivative test: `D = fxx·fyy − fxy²` at that point.
  - D > 0 and fxx > 0 → **local minimum** (bowl shape)
  - D > 0 and fxx < 0 → **local maximum** (upside-down bowl)
  - D < 0 → **saddle point**
  - D = 0 → the test can't decide

**Worked example.** f = x³ − 3x + y².
- fx = 3x² − 3 = 0 → x = 1 or x = −1. fy = 2y = 0 → y = 0. Critical points: (1, 0) and (−1, 0).
- fxx = 6x, fyy = 2, fxy = 0.
- At (1, 0): D = 6·2 − 0 = 12 > 0 and fxx = 6 > 0 → **minimum**.
- At (−1, 0): D = −6·2 − 0 = −12 < 0 → **saddle**.

(Type `x^3 - 3x + y^2` as a custom function to see this in the app.)

**How the app solves it.** First `sympy.solve` tries to solve fx = 0, fy = 0 exactly (with a 1.5 s
time limit). Some systems are too hard to solve exactly, e.g. Himmelblau has 9 critical points
and an exact solve finds at most 4 of them, slowly. So the app also runs **Newton's method**
from a 15×15 grid of starting points: `p_new = p − H⁻¹·∇f` (H is the Hessian). Each point found
is polished with `sympy.nsolve`. Duplicates are removed, then every point is classified with D.

**Why it matters for AI.** Gradient descent stops at *any* point where the gradient is zero:
minimum, maximum or saddle. In high-dimensional AI models, saddle points are far more common than
bad local minima, which is one reason momentum and Adam (which keep moving) help.

**In the code.** `functions.critical_points()` (with helpers `_exact_solutions()` and
`_numeric_solutions()`), `functions.classify()` for the D test, `plots.critical_points_figure()`
to mark them (green = min, red = max, orange = saddle), `app.tab_critical_points()` for the table.

---

## 6. Tangent plane and gradient arrow

**Formula.** The tangent plane at (a, b):

```
z = f(a, b) + fx(a, b)·(x − a) + fy(a, b)·(y − b)
```

It is the best flat approximation of the surface near that point (a first-order Taylor expansion).

**Worked example.** f = x² + y² at (1, 2): f = 5, fx = 2, fy = 4.
- z = 5 + 2(x − 1) + 4(y − 2) = **2x + 4y − 5**.
- Check near the point: at (1.1, 2) the plane gives 5.2, the real surface gives 1.21 + 4 = 5.21. Very close.
- Gradient (2, 4): steepest uphill direction. Its length √(4 + 16) ≈ 4.47 is the steepest slope.
- The gradient is always **perpendicular to the contour line** through the point.

**Why it matters for AI.** Gradient descent trusts the tangent plane: it assumes the surface is
roughly flat near the current point and steps downhill on that plane. That only works for small
steps, which is exactly why a too-large learning rate fails.

**In the code.** `functions.tangent_plane()` returns f(a,b), fx, fy.
`plots.tangent_plane_figure()` draws the plane patch on the surface (pink) and the arrows ∇f
(orange, uphill) and −∇f (green, downhill) on the contour map. `app.tab_tangent_plane()` shows the equation.

---

## 7. Live math panel

**What it shows** for step k of the gradient descent run: the point (xₖ, yₖ), f, fx, fy, the gradient
vector, its length `|∇f| = √(fx² + fy²)`, and the update with the real numbers substituted.

**Worked example** (the default Himmelblau run, start (0, −4), lr = 0.003, step k = 0):
- fx(0, −4) = 4·0·(…) + 2(0 + 16 − 7) = **18**
- fy(0, −4) = 2(0 − 4 − 11) + 4·(−4)·(0 + 16 − 7) = −30 − 144 = **−174**
- |∇f| = √(18² + 174²) ≈ **174.93**
- x₁ = 0 − 0.003·18 = **−0.054**, y₁ = −4 − 0.003·(−174) = **−3.478**

These are exactly the numbers the app shows. Move the "Inspect step k" slider to see any other step.

**In the code.** `app.tab_descent()`: it reads `run.path[k]`, calls `Landscape.grad()` and
prints the formulas with `st.latex`.

---

## How the code is organised

```
app.py         → the page (sidebar, 6 tabs, CSS). Each tab is one function: tab_landscape(), tab_descent(), ...
functions.py   → the calculus (SymPy): parse, differentiate, critical points, D test, tangent plane
optimizers.py  → GD, Momentum, Adam + divergence labels
plots.py       → every Plotly figure
test_math.py   → maths self-check, run: python test_math.py
```

Safety and speed: formulas are length-limited and checked for unknown variables; steps are capped
at 5000; animations use at most 80 frames and 400 points per path; slow results (critical points,
learning-rate sweep) are cached; each tab runs inside `try/except`, so bad input shows a message
instead of crashing.

---

## 10 likely viva questions

1. **What is a partial derivative?**
   The rate of change of f in one direction (x or y) while the other variable is held constant.

2. **What does the gradient tell you, and why do we move in the negative gradient direction?**
   The gradient points in the direction of steepest increase, and its length is that steepest slope. We want to decrease the loss, so we go the opposite way.

3. **What happens if the learning rate is too big or too small?**
   Too small: very slow progress. Too big: steps overshoot the minimum and grow each time, so the values explode (divergence). For x² + y² the limit is lr < 1; in general lr < 2/λmax of the Hessian.

4. **How do you find and classify critical points?**
   Solve fx = 0 and fy = 0 together, then compute D = fxx·fyy − fxy². D > 0 with fxx > 0 is a minimum, D > 0 with fxx < 0 a maximum, D < 0 a saddle, D = 0 inconclusive.

5. **Why is x² − y² a saddle and not a minimum?**
   fxx = 2 > 0 (curves up along x) but fyy = −2 < 0 (curves down along y). D = (2)(−2) − 0 = −4 < 0.

6. **What is the equation of the tangent plane and how does it relate to gradient descent?**
   z = f(a,b) + fx(a,b)(x − a) + fy(a,b)(y − b). Gradient descent assumes the surface is roughly this plane near the current point and steps downhill on it, which is only accurate for small steps.

7. **What is the difference between GD, Momentum and Adam?**
   GD uses only the current gradient. Momentum adds a velocity that remembers past directions, so it speeds up along consistent directions and rolls through small bumps. Adam also divides by a running average of squared gradients, giving each coordinate its own step size.

8. **Why is the Rosenbrock function hard for gradient descent?**
   Its valley is long, narrow and curved. The walls are very steep (forcing a small learning rate) but the valley floor is almost flat, so with that small learning rate progress along the floor is very slow.

9. **How does your app compute derivatives? Is it numerical?**
   No, symbolic: SymPy differentiates the formula exactly (sympy.diff), then lambdify turns the result into fast NumPy code. The tests confirm it matches finite differences.

10. **Can gradient descent get stuck? What does that mean for AI?**
    Yes, at any point where the gradient is zero: a local minimum or a saddle. On Himmelblau the minimum you reach depends on the start point. In big neural networks, saddles are common; momentum, Adam and random initialisation help escape them.

Bonus: **How do you know your maths is right?** `python test_math.py` checks 30 results against
answers worked out by hand (derivatives, critical points of Bowl / Saddle / Rosenbrock / Himmelblau,
exact optimizer steps, divergence at lr = 1.1 on the bowl). All 30 pass.
