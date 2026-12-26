# Gradient Descent Arena — 5-minute demo
1. Double-click LAUNCH-DEMO.cmd (existing local venv). If browser does not open, visit http://127.0.0.1:8501.
2. Select Bowl. In Gradient descent, enter start (2,1), lr 0.1. Explain gradient (4,2); the first step moves to (1.6,0.8). Play the animation and inspect another step.
3. In Learning rate, compare 0.9, 1.0, 1.2. On Bowl, Hessian eigenvalues are 2, so the quadratic stability range is 0 < lr < 1. Exactly 1 oscillates; 1.2 diverges.
4. Switch to Himmelblau: show four minima, four saddles, one maximum. Use optimizer race from the same start, explain different learning rates, export comparison CSV.
5. Switch to Bowl and Tangent plane at (1,2). Explain z = 2x+4y−5.
6. Try custom sin(x)*cos(y) + 0.1*(x^2+y^2). Explain symbolic derivatives and numerical critical-point search.

**Defend the math:** convergence of an optimizer to a small gradient does not guarantee a global minimum. Hessian classification is local; a degenerate Hessian is inconclusive. Numerical root search can miss isolated critical points. Falling loss does not prove a function is unbounded below. This app implements mathematical optimizers, not a trained ML model.

**Verification:** run `.venv\Scripts\python.exe test_math.py` and `.venv\Scripts\python.exe test_ui.py` from PowerShell in this folder.
