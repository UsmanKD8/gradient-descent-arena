# ⛰️ Gradient Descent Arena

A Multivariable Calculus project: an interactive web app that shows how AI optimizers
(Gradient Descent, Momentum, Adam) use **partial derivatives** to find minima on 3D surfaces.

Built with Python, Streamlit, SymPy (exact derivatives), NumPy and Plotly (3D + animation).

## Features

| Tab | What it shows |
|---|---|
| 🏔️ Landscape | Bowl, Saddle, Rosenbrock, Himmelblau or your own f(x, y). 3D surface + contour map side by side, with fx, fy, fxx, fyy, fxy from SymPy. |
| ⚽ Gradient descent | Pick a start point and learning rate; a ball rolls downhill using `x_new = x - lr*fx`, `y_new = y - lr*fy`. Path drawn on both plots, Play/Pause + step slider. **Live math panel**: fx, fy, gradient, its length and the update formula with real numbers for any step. |
| 🏁 Optimizer race | GD, Momentum and Adam from the same start, animated together in different colours. Loss-vs-iteration chart and a results table. |
| 🎚️ Learning rate | Learning-rate slider. Divergence is detected and shown in red. A sweep chart over 40 learning rates shows where it breaks, plus the theory limit `lr < 2/λmax`. |
| 📍 Critical points | Solves fx = 0, fy = 0 with SymPy, classifies each point with `D = fxx*fyy - fxy^2` as min / max / saddle, marks them on the 3D plot. |
| 📐 Tangent plane | Tangent plane equation at a chosen point, the plane drawn on the surface, and the gradient arrow on the contour map. |

## Install and run (Windows)

You need Python 3.10 or newer. Open **PowerShell** in this folder, then:

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

```powershell
streamlit run app.py
```

The app opens in your browser at http://localhost:8501. Stop it with `Ctrl + C`.

Notes:
- If `python` is not found, try `py` instead (the Windows Python launcher).
- If PowerShell refuses to run `Activate.ps1`, use `.venv\Scripts\python.exe -m streamlit run app.py` directly, without changing execution policy.
- The first time, Streamlit may ask for an email in the terminal. Just press Enter.

## Test the maths

```powershell
python test_math.py
```

It checks derivatives, critical points, optimizer steps and divergence against answers worked
out by hand. Latest result: **41 / 41 checks passed**:

| Area | What is checked | Result |
|---|---|---|
| Derivatives | Bowl fx = 2x, fy = 2y; Saddle fxx = 2, fyy = -2, fxy = 0; Rosenbrock fx, fy; Himmelblau gradient vs finite differences | ✅ |
| Critical points | Bowl: min at (0, 0), D = 4. Saddle: saddle at (0, 0), D = -4. Rosenbrock: min at (1, 1). Himmelblau: 4 minima, 1 max, 4 saddles, incl. min (3, 2) with f = 0. -(x²+y²)+4: max at (0, 0) | ✅ |
| Optimizer steps | One GD step from (2, 1), lr 0.1 → (1.6, 0.8). Two Momentum steps → (0.92, 0.46). First Adam step moves exactly lr → (1.9, 0.9) | ✅ |
| Convergence | GD on Bowl → (0, 0). Momentum and Adam on Rosenbrock → (1, 1). GD on Himmelblau from (1, 1) → (3, 2) | ✅ |
| Divergence | Bowl lr 0.9 converges, lr 1.1 is labelled DIVERGED (theory: needs lr < 1). Rosenbrock lr 0.01 diverges. Saddle is labelled "unbounded below" | ✅ |
| Tangent plane | Bowl at (1, 2): z = 2x + 4y − 5 | ✅ |
| Bad input | Empty, broken syntax, unknown variable z, code injection, too long → friendly errors | ✅ |

## Files

| File | Job |
|---|---|
| `app.py` | The Streamlit page: sidebar, six tabs, inputs, live math panel, custom CSS |
| `functions.py` | Landscapes, parsing user formulas, SymPy derivatives, critical points, second derivative test, tangent plane |
| `optimizers.py` | Gradient Descent, Momentum and Adam, plus divergence detection |
| `plots.py` | All Plotly figures: surface + contour, animation frames, loss chart, sweep chart |
| `test_math.py` | Maths self-check (run it before the viva!) |
| `.streamlit/config.toml` | Dark theme colours |
| `EXPLANATION.md` | Every feature explained simply, with worked examples and viva questions |

## Custom function tips

Type things like `x^2 + 3y^2`, `sin(x)*cos(y)`, `exp(-(x^2+y^2))`, `x^3 - 3xy^2`.
`^` means power and `2x` means `2*x`. Only `x` and `y` are allowed as variables.


## Demo quick start (existing environment)
Run `.venv\Scripts\python.exe -m streamlit run app.py` from this folder. Start with Bowl for a hand-worked step, then Himmelblau for multiple critical points and the optimizer race. Show the Bowl learning-rate boundary at lr = 1, then the tangent plane at (1, 2). The numerical search is heuristic, and fast downward escape is not proof of unboundedness.
