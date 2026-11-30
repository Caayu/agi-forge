"""A2B (Anthropometry-to-Body): find body controls whose B2A measurements match a goal.

Bounded, regularized nonlinear least squares over the free controls of an
`AnthropometryGoal`, with the existing B2A operator as the forward model:

    minimize over x in [lo, hi]   sum_i ( w_i (m_i(x) - t_i) / tol_i )^2  +  lambda^2 |x - x_ref|^2

- m_i(x): the requested measurement of the real backend geometry for controls x
  (`backend.generate` + `anthropometry.measure_values`); nothing here knows which
  parametric model the backend wraps;
- residuals are dimensionless: one unit is one tolerance of that measurement;
- the regularization keeps the solution near the reference configuration. When the
  targets do not determine every free control, that term picks the solution; it is
  the one a local solver reached, never claimed to be unique.

The objective is not convex (backend controls are typically piecewise linear, and a
measurement can respond non-monotonically to one of them), so one local solve can
stop in the wrong basin. If the solve from the goal's start misses the tolerances,
the deterministic multi-start `subbox_centres.v1` screens the centres of the 2^n
half-boxes of the bounds and runs local solves from them in order of increasing
cost, stopping at the first that meets every tolerance. All starts share one
evaluation budget.

Solver: scipy.optimize.least_squares, method "trf" (trust-region reflective, the
SciPy least-squares method for bound constraints with a dense Jacobian). The
Jacobian is a one-sided finite difference with a fixed step (see FD_STEP): the
measurement operator is NumPy code on float32 vertices (plane sections, convex
hulls), so there is no analytic or automatic derivative of it to reuse without
re-implementing B2A.

What a result means: see `numeric_status`. A local solver that stops outside the
tolerances has not shown that the targets are unreachable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from agi_forge.character_lab import anthropometry
from agi_forge.character_lab.anthropometry_goal import MULTISTART_SUBBOX, AnthropometryGoal
from agi_forge.character_lab.backends import get_backend
from agi_forge.character_lab.spec import Body

SOLVER_VERSION = "agi-forge.a2b.v1"
# Controls are normalized to [0, 1]. Vertices are float32 (about 1e-7 m): with a step
# of 1e-3 a measurement moves 1e-4..1e-3 m, far above that noise, and stays inside one
# interpolation cell of the backend except right at an anchor. Steps of 1e-4 and 1e-5
# were measurably noisier (tools/probes/a2b_foundation.py, forward_difference_step_check).
FD_STEP = 1e-3
PARAMETER_DECIMALS = 6  # fitted controls are rounded to this before the final evaluation
# Residual (in tolerance units, before the target weight) of a requested measurement the
# operator cannot produce for a body (e.g. a thigh section merged with the other thigh).
UNAVAILABLE_RESIDUAL = 100.0
XTOL, FTOL, GTOL = 1e-6, 1e-10, 1e-10

STATUS_WITHIN = "within_tolerance"
STATUS_OUTSIDE = "converged_outside_tolerance"
STATUS_LIMIT = "evaluation_limit"
STATUS_MEANING = {
    STATUS_WITHIN: "every requested measurement of the final geometry is within its tolerance",
    STATUS_OUTSIDE: "every local solve that was run stopped at a stationary point of the regularized objective with at "
                    "least one measurement outside its tolerance; this does not show that the targets are unreachable",
    STATUS_LIMIT: "the evaluation limit was reached before the solver converged and the best body found is outside "
                  "tolerance; more evaluations or another start may still reach the targets",
}


class _EvaluationLimit(Exception):
    pass


class MeasurementEvaluator:
    """x (free controls, in goal order) -> requested B2A values of the real geometry.

    One backend instance (its model stays loaded) and one cached topology serve every
    evaluation. No export, preview or anatomical QC happens here. Evaluations are
    counted and memoized; asking for more than `limit` new ones raises `_EvaluationLimit`.
    """

    def __init__(self, goal: AnthropometryGoal, limit: int, backend=None):
        self.goal = goal
        self.backend = backend if backend is not None else get_backend(goal.backend.name)
        self.names = [t.name for t in goal.targets]
        self.limit = limit
        self.topology: anthropometry.MeshTopology | None = None
        self.seconds: list[float] = []  # wall time of each real evaluation
        self.backend_seconds: dict[str, float] = {}
        self._memo: dict[bytes, np.ndarray] = {}

    @property
    def count(self) -> int:
        return len(self.seconds)

    def body(self, x: np.ndarray) -> Body:
        return self.goal.body({c: float(v) for c, v in zip(self.goal.free_parameters, x)})

    def __call__(self, x: np.ndarray) -> np.ndarray:
        key = np.asarray(x, dtype=np.float64).tobytes()
        if key in self._memo:
            return self._memo[key]
        if self.count >= self.limit:
            raise _EvaluationLimit
        t0 = time.perf_counter()
        res = self.backend.generate(self.goal.backend, self.body(x), self.goal.pose)
        if self.topology is None or not self.topology.matches(res.mesh):
            self.topology = anthropometry.MeshTopology.of(res.mesh)
        values = anthropometry.measure_values(res.mesh, res.landmarks, self.names, self.topology)
        out = np.array([np.nan if values[n] is None else values[n] for n in self.names])
        self.seconds.append(time.perf_counter() - t0)
        for k, v in res.timings_s.items():
            self.backend_seconds[k] = self.backend_seconds.get(k, 0.0) + v
        self._memo[key] = out
        return out


@dataclass(frozen=True)
class SolveResult:
    parameters: dict  # free control -> fitted value (rounded to PARAMETER_DECIMALS)
    body: Body  # the full body: fitted free controls, locked controls and fixed block untouched
    measured: dict  # target name -> value in SI rounded like the B2A report (None = unavailable)
    termination: str  # "converged" | "evaluation_limit" | "start_only"
    termination_detail: str
    evaluations: int
    jacobian_evaluations: int
    cost_initial: float | None
    cost_final: float
    optimality: float | None  # first-order optimality reported by the solver (None if it did not finish)
    active_bounds: dict  # free control -> "lower" | "upper"
    local_identifiability: dict | None  # from the Jacobian at the solution (None if no local solve finished)
    starts: list  # one entry per local solve attempted: start point, outcome, cost, evaluations
    chosen_start: str | None  # which start produced the returned body (None: lowest-cost evaluated point)
    screening: dict | None  # multi-start screening, when it ran
    timings_s: dict = field(default_factory=dict)


def _residuals(goal: AnthropometryGoal, values: np.ndarray, x: np.ndarray) -> np.ndarray:
    t = np.array([tg.value_si for tg in goal.targets])
    tol = np.array([tg.tolerance_si for tg in goal.targets])
    w = np.array([tg.weight for tg in goal.targets])
    data = np.where(np.isnan(values), UNAVAILABLE_RESIDUAL, (values - t) / tol) * w
    x_ref = np.array([goal.reference[c] for c in goal.free_parameters])
    return np.concatenate([data, goal.regularization_weight * (x - x_ref)])


def numeric_status(goal: AnthropometryGoal, measured: dict, termination: str) -> str:
    """Classify a result from the measurements of its final geometry (SI) and why the solver stopped."""
    within = all(measured[t.name] is not None and abs(measured[t.name] - t.value_si) <= t.tolerance_si for t in goal.targets)
    if within:
        return STATUS_WITHIN
    return STATUS_OUTSIDE if termination == "converged" else STATUS_LIMIT


def _identifiability(goal: AnthropometryGoal, jac: np.ndarray) -> dict:
    """Singular values of the data Jacobian at the solution, in tolerance units per control unit."""
    data = jac[: len(goal.targets)] / np.array([t.weight for t in goal.targets])[:, None]
    s = np.linalg.svd(data, compute_uv=False)
    s = np.concatenate([s, np.zeros(len(goal.free_parameters) - len(s))])
    weak = int((s < 1.0).sum())
    return {
        "singular_values_tolerance_units_per_control_unit": [round(float(v), 3) for v in s],
        "weakly_determined_directions": weak,
        "note": "directions of control space along which a full-range move changes every target by less than one "
                "tolerance. If > 0 the targets do not pin every free control near this solution: other bodies meet "
                "them too, and the regularization (distance to the reference) chose this one. Local statement only."
        if weak else "every direction of the free controls is constrained by the targets near this solution; "
                     "this is a local statement, other solutions may exist elsewhere in the domain",
    }


def subbox_centres(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Centres of the 2^n half-boxes of the bounds box (each control at 1/4 or 3/4 of its range), fixed order.

    Deterministic extra starts for the local solver. Nothing here is specific to a
    backend; it happens to give one start per interpolation cell of a model whose
    controls are piecewise linear around the middle of their range.
    """
    n = len(lo)
    quarter = np.array([[0.25 if (k >> (n - 1 - j)) & 1 == 0 else 0.75 for j in range(n)] for k in range(2 ** n)])
    return lo + quarter * (hi - lo)


def solve(goal: AnthropometryGoal, backend=None) -> SolveResult:
    """Run the fit. Performs at most `goal.max_evaluations` real evaluations in total (all
    starts included), the last one being the final rounded controls, whose measurements
    are what the result reports."""
    from scipy.optimize import least_squares

    t_start = time.perf_counter()
    free = goal.free_parameters
    lo = np.array([goal.bounds[c][0] for c in free])
    hi = np.array([goal.bounds[c][1] for c in free])
    x0 = np.array([goal.initial[c] for c in free])
    ev = MeasurementEvaluator(goal, goal.max_evaluations - 1, backend)  # one evaluation is kept for the final point
    best = {"cost": np.inf, "x": x0}

    def fun(x):
        r = _residuals(goal, ev(x), x)
        cost = 0.5 * float(r @ r)
        if cost < best["cost"]:
            best.update(cost=cost, x=np.array(x))
        return r

    def jac(x):
        r0 = fun(x)
        J = np.empty((len(r0), len(free)))
        for j in range(len(free)):
            h = FD_STEP if x[j] + FD_STEP <= hi[j] else -FD_STEP
            xh = np.array(x)
            xh[j] += h
            J[:, j] = (fun(xh) - r0) / h
        return J

    def within(x) -> bool:
        values = {n: None if np.isnan(v) else float(v) for n, v in zip(ev.names, ev(x))}
        return numeric_status(goal, values, "converged") == STATUS_WITHIN

    starts: list[dict] = []
    runs: list[tuple] = []  # (start index, scipy result) of the local solves that finished

    def local(label: str, x_start: np.ndarray) -> bool:
        entry = {"start": label, "x0": [round(float(v), 6) for v in x_start], "outcome": "evaluation_limit"}
        before = ev.count
        starts.append(entry)
        try:
            sol = least_squares(fun, x_start, jac=jac, bounds=(lo, hi), method="trf", x_scale=1.0,
                                xtol=XTOL, ftol=FTOL, gtol=GTOL, max_nfev=10 * goal.max_evaluations)
            ok = within(sol.x)
        finally:
            entry["evaluations"] = ev.count - before
        entry.update(outcome="converged", x=[round(float(v), 6) for v in sol.x], cost=float(sol.cost),
                     within_tolerance=ok, scipy_status=int(sol.status), scipy_message=sol.message)
        runs.append((len(starts) - 1, sol))
        return ok

    cost_initial = None
    screening = None
    if ev.limit == 0:
        termination, detail = "start_only", "max_evaluations = 1: only the start point was evaluated"
    else:
        try:
            cost_initial = 0.5 * float(np.sum(fun(x0) ** 2))
            found = local("initial", x0)
            if not found and goal.multistart == MULTISTART_SUBBOX:
                centres = subbox_centres(lo, hi)
                before = ev.count
                costs = [0.5 * float(np.sum(fun(c) ** 2)) for c in centres]
                screening = {"method": MULTISTART_SUBBOX, "starts": len(centres), "evaluations": ev.count - before,
                             "order_by_cost": [int(i) for i in np.argsort(costs, kind="stable")]}
                for i in screening["order_by_cost"]:
                    if local(f"subbox_centre_{i}", centres[i]):
                        break
            termination = "converged"
            detail = f"{len(runs)} local solve(s) finished (scipy.optimize.least_squares, method trf)"
        except _EvaluationLimit:
            termination = "evaluation_limit"
            detail = (f"stopped after {ev.count} evaluations (limit {goal.max_evaluations}, one kept for the final "
                      f"point); {len(runs)} local solve(s) had finished")

    chosen = next(((i, sol) for i, sol in runs if starts[i]["within_tolerance"]), None)
    if chosen is None and runs and termination == "converged":
        chosen = min(runs, key=lambda r: r[1].cost)
    if chosen is not None:
        index, sol = chosen
        x, optimality, identifiability = sol.x, float(sol.optimality), _identifiability(goal, sol.jac)
        chosen_start = starts[index]["start"]
    else:  # no finished solve to prefer: the lowest-cost body evaluated so far
        x, optimality, identifiability, chosen_start = best["x"], None, None, None

    x = np.clip(np.round(x, PARAMETER_DECIMALS), lo, hi)
    ev.limit = goal.max_evaluations
    values = ev(x)
    r = _residuals(goal, values, x)
    seconds = ev.seconds
    rest = seconds[1:] or seconds
    return SolveResult(
        parameters={c: float(v) for c, v in zip(free, x)},
        body=ev.body(x),
        measured={n: None if np.isnan(v) else round(float(v), 6) for n, v in zip(ev.names, values)},
        termination=termination,
        termination_detail=detail,
        evaluations=ev.count,
        jacobian_evaluations=int(sum(sol.njev for _, sol in runs)),
        cost_initial=cost_initial,
        cost_final=0.5 * float(r @ r),
        optimality=optimality,
        active_bounds={c: "lower" if v <= l else "upper" for c, v, l, h in zip(free, x, lo, hi) if v <= l or v >= h},
        local_identifiability=identifiability,
        starts=starts,
        chosen_start=chosen_start,
        screening=screening,
        timings_s={
            "solve_total": time.perf_counter() - t_start,
            "evaluations_total": float(sum(seconds)),
            "first_evaluation": seconds[0],  # includes library import and model load when the process is cold
            "evaluation_mean_after_first": float(np.mean(rest)),
            "backend_forward_total": ev.backend_seconds.get("forward", 0.0),
            "backend_model_load_total": ev.backend_seconds.get("model_load", 0.0),
        },
    )
