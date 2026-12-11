# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""The constraints and bounds of vmecpp.joint against constrained optimality
conditions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vmecpp
from vmecpp.joint import (
    _STIFFNESS,
    CONSTRAINT_TOLERANCE,
    STAGE_DROP,
    JointProblem,
    QuasisymmetryProblem,
    Stage,
    _bounded_step,
    _Iterate,
    _mean_iota,
    _moved_shifts,
    _on_shifts,
    _penalized,
    _Point,
    _ridge,
    _step_scale,
    _triangle,
    boundary_modes,
    converged_input,
    optimize,
)

jax.config.update("jax_enable_x64", True)

WIDE = {"lower": [-9.0, -9.0, -9.0], "upper": 9.0}
STEP_CASES = {
    "within every bound": (WIDE, [0.3, -0.2, 0.1]),
    "outside an upper bound": ({"upper": [0.1, 9.0, 9.0]}, [0.4, 0.0, 0.2]),
    "outside a lower bound": ({"lower": [-9.0, 0.5, -9.0]}, [0.0, 0.1, 0.0]),
    "an equality": (
        {"lower": [-9.0, -9.0, 0.3], "upper": [9.0, 9.0, 0.3]},
        [0.0, 0.0, 0.9],
    ),
    "a bound the step reaches": (
        {"lower": [-0.02, -0.02, -0.02], "upper": 0.02},
        [0.0, 0.01, -0.01],
    ),
}
BOUNDS = {
    "at 0.45": {"lower": 0.45, "upper": 0.45},
    "above 0.45": {"lower": 0.45},
    "below 0.4": {"upper": 0.4},
    "above 0.3": {"lower": 0.3},
}
ACTIVE = ["at 0.45", "above 0.45", "below 0.4"]


class Three(JointProblem):
    """Three constraints for the least-squares problem of a step."""

    def residuals(self, solved, boundary):  # noqa: ARG002
        return jnp.zeros(1)

    def constraints(self, solved, boundary):  # noqa: ARG002
        return jnp.zeros(3)


class Forty(JointProblem):
    """Forty constraints for the least-squares problem of a step."""

    def residuals(self, solved, boundary):  # noqa: ARG002
        return jnp.zeros(1)

    def constraints(self, solved, boundary):  # noqa: ARG002
        return jnp.zeros(40)


class WithIota(QuasisymmetryProblem):
    """Quasisymmetry with unit-weight targets and an explicit mean-iota constraint."""

    def constraints(self, solved, boundary):  # noqa: ARG002
        return jnp.atleast_1d(_mean_iota(solved))


def _three(rotating_ellipse, **bounds) -> Three:
    return Three(rotating_ellipse(4, 4, 17), max_mode=1, **bounds)


def _step_problem(problem, constraints, seed=0):
    rng = np.random.default_rng(seed)
    keys = boundary_modes(1, problem.ntor)
    jacobian = rng.normal(size=(12 + problem.lower.size, len(keys)))
    raw = np.concatenate([rng.normal(size=12), constraints])
    return (
        keys,
        jacobian,
        _Point(problem.boundary0, np.zeros(1), **_penalized(problem, raw, raw)),
    )


def _model(problem, point, jacobian, ridge, delta) -> float:
    penalized = problem._penalized(point.raw + jacobian @ delta)
    return float(penalized @ penalized + ridge @ delta**2)


def _model_slope(problem, point, jacobian, ridge, delta) -> np.ndarray:
    unit = 1.0e-6 * np.eye(delta.size)
    return np.asarray(
        [
            (
                _model(problem, point, jacobian, ridge, delta + s)
                - _model(problem, point, jacobian, ridge, delta - s)
            )
            / 2.0e-6
            for s in unit
        ]
    )


@pytest.mark.parametrize("name", STEP_CASES)
@pytest.mark.parametrize("damping", [1.0e-3, 1.0])
def test_a_step_minimizes_the_linearized_merit(
    rotating_ellipse, name: str, damping: float
) -> None:
    bounds, constraints = STEP_CASES[name]
    prob = _three(rotating_ellipse, weights=[1.0, 3.0, 0.5], **bounds)
    prob.shifts.values[:] = [0.05, -0.02, 0.0]
    keys, jac, pt = _step_problem(prob, np.asarray(constraints))
    delta, pred = _bounded_step(prob, pt, keys, jac, damping)
    ridge = _ridge(prob, pt, jac, damping)
    np.testing.assert_allclose(
        _model_slope(prob, pt, jac, ridge, delta), 0.0, atol=1.0e-6 * np.abs(jac).max()
    )
    np.testing.assert_allclose(
        pred,
        pt.merit - _model(prob, pt, jac, ridge, delta) + ridge @ delta**2,
        rtol=1.0e-9,
    )
    assert pred > 0.0


@pytest.mark.parametrize("damping", [1.0e-3, 1.0])
def test_a_step_holds_each_constraint_that_it_moves_outside_its_bounds(
    rotating_ellipse, damping: float
) -> None:
    """With three of forty constraints outside their bounds at the start and more that
    the step moves outside, no coefficient has a slope of the merit of the linearized
    problem left."""
    rng = np.random.default_rng(1)
    prob = Forty(
        rotating_ellipse(4, 4, 17),
        max_mode=1,
        lower=np.full(40, -0.03),
        upper=0.03,
        weights=rng.uniform(0.5, 3.0, 40),
    )
    constraints = rng.uniform(-0.028, 0.028, 40)
    constraints[:3] = [0.05, -0.04, 0.031]
    keys, jac, pt = _step_problem(prob, constraints)
    delta, pred = _bounded_step(prob, pt, keys, jac, damping)
    assert (np.abs(constraints[3:] + jac[15:] @ delta) > 0.03).sum() >= 3
    ridge = _ridge(prob, pt, jac, damping)
    np.testing.assert_allclose(
        _model_slope(prob, pt, jac, ridge, delta), 0.0, atol=1.0e-6 * np.abs(jac).max()
    )
    np.testing.assert_allclose(
        pred,
        pt.merit - _model(prob, pt, jac, ridge, delta) + ridge @ delta**2,
        rtol=1.0e-9,
    )


def test_a_step_without_active_constraints_is_the_damped_normal_step(
    rotating_ellipse,
) -> None:
    prob = _three(rotating_ellipse, **WIDE)
    keys, jac, pt = _step_problem(prob, np.asarray([0.3, -0.2, 0.1]))
    delta, _ = _bounded_step(prob, pt, keys, jac, 1.0e-2)
    rows, ridge = jac[:12], _ridge(prob, pt, jac, 1.0e-2)
    expected = -np.linalg.solve(
        rows.T @ rows + np.diag(ridge), rows.T @ pt.balanced[:12]
    )
    np.testing.assert_allclose(delta, expected, rtol=1.0e-9)


def test_residuals_factored_in_blocks_give_the_step_of_one_factorization(
    rotating_ellipse, monkeypatch
) -> None:
    """The triangle of twelve residuals in blocks of five has their normal matrix."""
    prob = _three(rotating_ellipse, **WIDE)
    keys, jac, pt = _step_problem(prob, np.asarray([0.3, -0.2, 0.1]))
    delta, pred = _bounded_step(prob, pt, keys, jac, 1.0e-2)
    monkeypatch.setattr("vmecpp.joint._TRIANGLE_ROWS", 5)
    triangle = _triangle(prob, pt, jac)
    stacked = np.column_stack([jac[:12], pt.balanced[:12]])
    normal = stacked.T @ stacked
    np.testing.assert_allclose(
        triangle.T @ triangle, normal, rtol=0.0, atol=1.0e-13 * np.abs(normal).max()
    )
    in_blocks = _bounded_step(prob, pt, keys, jac, 1.0e-2)
    np.testing.assert_allclose(in_blocks[0], delta, rtol=1.0e-10)
    np.testing.assert_allclose(in_blocks[1], pred, rtol=1.0e-10)


def test_a_step_stays_within_the_bounds_of_the_coefficients(rotating_ellipse) -> None:
    free = _three(rotating_ellipse, **WIDE)
    keys, jac, pt = _step_problem(free, np.zeros(3))
    step, free_pred = _bounded_step(free, pt, keys, jac, 1.0e-3)
    held = int(np.argmax(np.abs(step)))
    low, high = (
        np.full(free.boundary0.shape, -np.inf),
        np.full(free.boundary0.shape, np.inf),
    )
    (high if step[held] > 0.0 else low)[keys[held]] = (
        free.boundary0[keys[held]] + 0.25 * step[held]
    )
    bounded = _three(rotating_ellipse, **WIDE, boundary_lower=low, boundary_upper=high)
    delta, pred = _bounded_step(bounded, pt, keys, jac, 1.0e-3)
    np.testing.assert_allclose(delta[held], 0.25 * step[held], rtol=1.0e-12)
    slope = _model_slope(bounded, pt, jac, _ridge(bounded, pt, jac, 1.0e-3), delta)
    np.testing.assert_allclose(
        slope[np.arange(len(keys)) != held], 0.0, atol=1.0e-6 * np.abs(jac).max()
    )
    assert slope[held] * step[held] < 0.0
    assert 0.0 < pred < free_pred


def test_a_constraint_is_the_weighted_distance_of_its_shifted_value(
    rotating_ellipse,
) -> None:
    prob = _three(
        rotating_ellipse,
        lower=[-1.0, 0.0, 2.0],
        upper=[1.0, np.inf, 2.0],
        weights=[1, 2, 3],
    )
    prob.shifts.values[:] = [0.5, -0.25, 0.1]
    np.testing.assert_allclose(
        prob._penalized(np.asarray([7.0, 0.75, 0.125, 2.5])), [7.0, 0.25, -0.25, 1.8]
    )
    np.testing.assert_allclose(
        prob.violations(np.asarray([1.5, -0.5, 2.5])), [0.5, 0.5, 0.25]
    )
    np.testing.assert_allclose(prob.multipliers(), [1.0, -2.0, 1.8])


def test_the_scale_of_a_drop_leaves_out_the_shifts(rotating_ellipse) -> None:
    prob = _three(rotating_ellipse, upper=[1.0, 1.0, 1.0], weights=[1, 2, 3])
    prob.shifts.values[:] = [0.5, 0.0, 0.0]
    raw = np.asarray([7.0, 1.0, 1.25, 0.5])
    pt = _Point(prob.boundary0, np.zeros(1), **_penalized(prob, raw, raw))
    np.testing.assert_allclose(pt.size, 49.0 + (2.0 * 0.25) ** 2)
    np.testing.assert_allclose(pt.merit, pt.size + 0.5**2)
    prob.shifts.values[:] = 0.0
    moved = _on_shifts(prob, pt)
    np.testing.assert_allclose([moved.merit, moved.size], [pt.size, pt.size])


def test_a_shift_moves_to_the_distance_of_its_shifted_constraint(
    rotating_ellipse,
) -> None:
    prob = _three(rotating_ellipse, lower=[-1.0, 0.0, 2.0], upper=[1.0, np.inf, 2.0])
    vals = np.asarray([1.25, 0.5, 1.75])
    assert prob.shift(vals, 0.3) is None
    np.testing.assert_array_equal(prob.shifts.values, 0.0)
    slow = prob.shift(vals, 1.0e-4)
    np.testing.assert_allclose(prob.shifts.values, [0.25, 0.0, -0.25])
    np.testing.assert_array_equal(slow, [False, False, False])
    slow = prob.shift(np.asarray([1.05, 0.5, 1.875]), 1.0e-4)
    assert slow is not None
    np.testing.assert_allclose(prob.shifts.values, [0.3, 0.0, -0.375])
    np.testing.assert_array_equal(slow, [False, False, True])
    before = prob.multipliers()
    prob.stiffen(slow)
    np.testing.assert_allclose(prob.shifts.weights, [1.0, 1.0, 10.0])
    np.testing.assert_allclose(prob.multipliers(), before)


def test_a_stalled_stage_stiffens_a_constraint_that_its_steps_do_not_resolve(
    rotating_ellipse,
) -> None:
    prob = _three(rotating_ellipse, upper=[1.0, 1.0, 1.0], weights=[1.0, 100.0, 1.0])
    raw = np.asarray([7.0, 1.5, 1.5, 0.5])
    iterate = _Iterate(
        _Point(prob.boundary0, np.zeros(1), **_penalized(prob, raw, raw)), 1.0e-12
    )
    end = Stage(1)
    assert _moved_shifts(prob, iterate, end, 1.0e-4)
    assert end.shift_updates == 1
    np.testing.assert_allclose(prob.shifts.weights, [10.0, 100.0, 1.0])
    np.testing.assert_allclose(prob.multipliers(), [1.0, 1.0e4, 0.0])
    np.testing.assert_allclose(iterate.point.balanced, [7.0, 5.05, 100.0, 0.0])
    assert not _moved_shifts(prob, iterate, end, 0.6)
    assert end.shift_updates == 1


def test_a_balanced_weight_gives_a_constraint_the_stiffness_of_the_residuals(
    rotating_ellipse,
) -> None:
    prob = _three(rotating_ellipse, **WIDE)
    prob.shifts.values[:] = [0.5, 0.0, -0.25]
    before = prob.multipliers()
    _, jac, _ = _step_problem(prob, np.zeros(3))
    jac[13] *= 100.0
    jac[14] = 0.0
    assert prob.balance(jac)
    rows, grads = jac[:12], jac[12:]
    normal = rows.T @ rows
    damped = normal + 1.0e-3 * np.diag(_step_scale(normal))
    soft = np.einsum("ij,ji->i", grads, np.linalg.solve(damped, grads.T))
    weights = prob.shifts.weights
    np.testing.assert_allclose(weights[:2] ** 2 * soft[:2], _STIFFNESS)
    np.testing.assert_allclose(prob.multipliers(), before)
    assert weights[2] == 1.0
    scaled = _three(rotating_ellipse, **WIDE)
    jac[13] /= 100.0
    scaled.balance(jac)
    np.testing.assert_allclose(scaled.shifts.weights[1], 100.0 * weights[1])
    given = _three(rotating_ellipse, **WIDE, weights=[1.0, 2.0, 3.0])
    assert not given.balance(jac)
    np.testing.assert_array_equal(given.shifts.weights, [1.0, 2.0, 3.0])


def test_invalid_constraint_and_boundary_bounds_are_refused(rotating_ellipse) -> None:
    with pytest.raises(ValueError, match="at or below"):
        _three(rotating_ellipse, lower=[0.0, 1.0, 0.0], upper=[1.0, 0.5, 1.0])
    with pytest.raises(ValueError, match="as many"):
        _three(rotating_ellipse, lower=[0.0, 0.0], upper=[1.0, 1.0, 1.0])
    prob = _three(rotating_ellipse, lower=[0.0, 0.0])
    with pytest.raises(ValueError, match="3 constraints have 2 bounds"):
        prob.evaluate(prob.create_model(prob.boundary0), prob.boundary0)
    vi = rotating_ellipse(4, 4, 17)
    upper = np.full((2, 4, 9), np.inf)
    upper[0, 1, 4] = 0.1
    with pytest.raises(ValueError, match="within their bounds"):
        _three(rotating_ellipse, boundary_upper=upper)
    upper[0, 1, 4], upper[0, 3, 4] = np.inf, -1.0
    Three(vi, max_mode=1, boundary_upper=upper)


def _qs_targets(rotating_ellipse, kind=QuasisymmetryProblem, **options):
    return kind(
        rotating_ellipse(4, 4, 17),
        ntheta=24,
        nphi=24,
        max_mode=2,
        targets=True,
        **options,
    )


@pytest.fixture(scope="module")
def runs(rotating_ellipse):
    results = {}
    for name, bounds in ({"free": None} | BOUNDS).items():
        prob = (
            _qs_targets(rotating_ellipse)
            if bounds is None
            else _qs_targets(rotating_ellipse, WithIota, **bounds)
        )
        results[name] = (prob, optimize(prob, (1, 2)))
    prob = _qs_targets(rotating_ellipse, WithIota, **BOUNDS["above 0.45"])
    results["nested"] = (prob, optimize(prob, (1, 2), nested=True))
    return results


def _linearization(problem, result):
    keys = boundary_modes(2, problem.ntor)
    model = problem.create_model(result.boundary)
    tangents = problem.state_tangents(model, result.state, keys)
    ev, jac = problem.residual_jacobian(
        model, result.state, result.boundary, keys, tangents
    )
    first = jac.shape[0] - problem.lower.size
    rows, res = jac[:first], ev.residuals[:first]
    normal = rows.T @ rows
    damped = normal + 1.0e-3 * np.diag(_step_scale(normal))

    def drop(slope, among=slice(None)):
        sub = slope[among]
        return 0.25 * sub @ np.linalg.solve(damped[among][:, among], sub) / (res @ res)

    return keys, 2.0 * rows.T @ res, jac[first:], damped, drop


@pytest.mark.parametrize("name", [*ACTIVE, "nested"])
def test_a_constraint_ends_on_its_bound(runs, name) -> None:
    prob, res = runs[name]
    bound = prob.lower[0] if np.isfinite(prob.lower[0]) else prob.upper[0]
    np.testing.assert_allclose(
        res.evaluation.constraints, bound, rtol=CONSTRAINT_TOLERANCE
    )
    assert res.evaluation.parts["violation"] <= CONSTRAINT_TOLERANCE
    indata = converged_input(prob, res.boundary, pin_gauge=True, ns=prob.ns)
    wout = vmecpp.run(indata, verbose=False, max_threads=1).wout
    np.testing.assert_allclose(np.mean(np.asarray(wout.iotas)[1:]), bound, rtol=1.0e-4)
    assert res.stages[0].shift_updates == 0
    assert res.stages[1].shift_updates >= 1


@pytest.mark.parametrize("name", [*ACTIVE, "nested"])
def test_the_multiplier_of_a_constraint_balances_the_residuals(runs, name) -> None:
    prob, res = runs[name]
    _, grad, grads, damped, drop = _linearization(prob, res)
    assert res.multipliers[0] * (0.42 - res.evaluation.constraints[0]) > 0.0
    solved = np.linalg.solve(damped, grads.T)
    fitted = -np.linalg.solve(grads @ solved, solved.T @ grad)
    np.testing.assert_allclose(res.multipliers, fitted, rtol=0.15)
    assert drop(grad) > 0.1
    assert drop(grad + grads.T @ res.multipliers) < STAGE_DROP


def test_a_constraint_that_a_run_leaves_behind_does_not_move_its_result(runs) -> None:
    _, free = runs["free"]
    _, res = runs["above 0.3"]
    np.testing.assert_allclose(res.boundary, free.boundary, rtol=0.0, atol=1.0e-3)
    np.testing.assert_allclose(res.evaluation.merit, free.evaluation.merit, rtol=2.0e-3)
    np.testing.assert_array_equal(res.multipliers, 0.0)
    assert [s.shift_updates for s in res.stages] == [0, 0]
    assert res.evaluation.parts["violation"] == 0.0


def test_a_bound_holds_a_coefficient(rotating_ellipse, runs) -> None:
    _, free = runs["free"]
    prob = _qs_targets(rotating_ellipse)
    held = (1, 1, prob.ntor + 1)
    assert free.boundary[held] < -0.07
    lower = np.full(prob.boundary0.shape, -np.inf)
    lower[held] = -0.06
    prob = _qs_targets(rotating_ellipse, boundary_lower=lower)
    res = optimize(prob, (1, 2))
    assert res.boundary[held] == -0.06
    keys, grad, _, _, drop = _linearization(prob, res)
    idx = keys.index(held)
    mask = np.arange(len(keys)) != idx
    assert grad[idx] > 0.0
    assert drop(grad, mask) < 2.0e-3
    assert drop(grad) > 2.0 * drop(grad, mask)
