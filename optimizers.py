"""
optimizers.py - the three optimizers that AI training uses, written out by hand.

All three walk "downhill" using the gradient [fx, fy]:
  Gradient Descent : p_new = p - lr * grad
  Momentum         : v = beta*v + grad ;           p_new = p - lr * v
  Adam             : m = b1*m + (1-b1)*grad ;     s = b2*s + (1-b2)*grad^2
                     m_hat = m/(1-b1^t) ;         s_hat = s/(1-b2^t)
                     p_new = p - lr * m_hat / (sqrt(s_hat) + eps)
"""
from dataclasses import dataclass

import numpy as np

METHODS = ["Gradient Descent", "Momentum", "Adam"]
MAX_STEPS = 5000          # hard cap so the app always stays fast
BLOWUP = 1e10             # |f| or |x|,|y| beyond this counts as "blown up"
GRAD_TOL = 1e-5           # gradient this small = we're at a flat point, stop


@dataclass
class RunResult:
    """Everything one optimizer run produced."""
    method: str
    path: np.ndarray      # shape (steps+1, 2): every (x, y) visited, starting point first
    losses: np.ndarray    # f(x, y) at every point of the path
    status: str           # "converged", "diverged", "unbounded below" or "max steps reached"

    @property
    def steps(self) -> int:
        return len(self.path) - 1


def run_optimizer(L, method: str, start, lr: float, max_steps: int,
                  beta: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> RunResult:
    """Run one optimizer on landscape L from `start` and record the whole path."""
    max_steps = int(min(max(max_steps, 1), MAX_STEPS))
    if method not in METHODS:
        raise ValueError(f"Unknown optimizer: {method}")
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if not 0 <= beta < 1 or not 0 <= beta2 < 1 or eps <= 0:
        raise ValueError("Optimizer decay must be in [0, 1), epsilon positive.")
    p = np.array(start, dtype=float)          # current point (x, y)
    v = np.zeros(2)                           # Momentum: velocity
    m = np.zeros(2)                           # Adam: running mean of gradients
    s = np.zeros(2)                           # Adam: running mean of squared gradients
    if p.shape != (2,) or not np.isfinite(p).all() or not np.isfinite(L.f(*p)):
        raise ValueError("Choose a finite starting point inside the function domain.")
    path, status = [p.copy()], "max steps reached"

    with np.errstate(all="ignore"):           # huge numbers become inf/nan instead of warnings
        for t in range(1, max_steps + 1):
            g = L.grad(*p)                    # [fx, fy] at the current point

            # Stop if the gradient is (almost) zero: we're at a critical point.
            if not np.all(np.isfinite(g)):
                status = "diverged"
                break
            if np.linalg.norm(g) < GRAD_TOL:
                status = "converged"
                break

            # The update rule, one per optimizer.
            if method == "Gradient Descent":
                step = lr * g
            elif method == "Momentum":
                v = beta * v + g
                step = lr * v
            elif method == "Adam":
                m = beta * m + (1 - beta) * g
                s = beta2 * s + (1 - beta2) * g ** 2
                m_hat = m / (1 - beta ** t)    # bias correction (m and s start at 0)
                s_hat = s / (1 - beta2 ** t)
                step = lr * m_hat / (np.sqrt(s_hat) + eps)
            else:
                raise ValueError(f"Unknown optimizer: {method}")

            p = p - step
            path.append(p.copy())

            # Blow-up check: numbers became infinite / huge -> stop right away.
            value = L.f(*p)
            if not np.all(np.isfinite(p)) or not np.isfinite(value) or abs(value) > BLOWUP or np.abs(p).max() > BLOWUP:
                status = "diverged"
                break

    path = np.array(path)
    losses = np.asarray(L.f(path[:, 0], path[:, 1]), dtype=float)
    status = _final_status(status, losses)
    return RunResult(method, path, losses, status)


def _final_status(status: str, losses: np.ndarray) -> str:
    """Tell "exploded upwards" (learning rate too big) apart from
    "kept going down forever" (the surface has no minimum, e.g. a saddle)."""
    first, last = losses[0], losses[-1]
    if status == "diverged" and np.isfinite(last) and last < first:
        return "unbounded below"
    if status == "max steps reached" and np.isfinite(last):
        # Not blown up yet, but the loss moved 1000x away from where it started.
        big = 1e3 * max(abs(first), 1.0)
        if last > first + big:
            return "diverged"
        if last < first - big:
            return "unbounded below"
    return status
