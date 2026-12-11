# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""vmecpp.joint against differences of the force and of the residuals, re-solved
equilibria, the C++ output stage and SIMSOPT."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from simsopt.mhd import Vmec
from simsopt.mhd.vmec_diagnostics import QuasisymmetryRatioResidual

import vmecpp
from vmecpp import autodiff_wout, geometry
from vmecpp.cpp import _vmecpp  # type: ignore
from vmecpp.joint import (
    _NORMAL_ERROR,
    _NORMAL_ITERATIONS,
    _VMEC_STATUS_BAD_JACOBIAN,
    CONSTRAINT_TOLERANCE,
    NESTED_TOLERANCE,
    JointProblem,
    QuasisymmetryProblem,
    Stage,
    _gmres,
    _joint_point,
    _mean_iota,
    _relaxed_further,
    _tightened,
    boundary_modes,
    converged_input,
    optimize,
)

jax.config.update("jax_enable_x64", True)

TEST_DATA_DIR = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "vmecpp"
    / "cpp"
    / "vmecpp"
    / "test_data"
)

needs_exact_products = pytest.mark.skipif(
    not _vmecpp.VMECPP_ENABLE_ENZYME,
    reason="the exact force Jacobian needs an Enzyme-enabled build",
)

PRESSURE = 6000.0
TIGHT = 1.0e-6


class MeanIota(JointProblem):
    """Mean iota against 0.3 as the only residual."""

    def residuals(self, solved, boundary):  # noqa: ARG002
        return jnp.atleast_1d(_mean_iota(solved) - 0.3)


class Constant(JointProblem):
    """Constant residual with zero derivative."""

    value = 1.0

    def residuals(self, solved, boundary):  # noqa: ARG002
        return jnp.full(1, self.value)


def _central_difference(fn, step: float) -> np.ndarray:
    return (np.asarray(fn(step)) - np.asarray(fn(-step))) / (2.0 * step)


def _perturbed_boundary(boundary: np.ndarray, keys, delta) -> np.ndarray:
    out = boundary.copy()
    for key, value in zip(keys, delta, strict=True):
        out[key] += value
    return out


def _tangent_move(
    problem: JointProblem, keys, state: np.ndarray, tangents: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    delta = 1.0e-3 * np.random.default_rng(seed).standard_normal(len(keys))
    return _perturbed_boundary(problem.boundary0, keys, delta), state + tangents @ delta


def _model_at(
    problem: JointProblem,
    boundary: np.ndarray,
    state: np.ndarray,
    *,
    precondition=False,
):
    model = problem.create_model(boundary)
    model.set_state(np.ascontiguousarray(state))
    model.evaluate(2, 2, precondition)
    return model


def _wout_constraints(wout) -> list[float]:
    return [float(wout.aspect), float(np.mean(np.asarray(wout.iotas)[1:]))]


@pytest.fixture
def mean_iota_problem(rotating_ellipse) -> MeanIota:
    return MeanIota(rotating_ellipse(4, 4, 17), max_mode=1)


@pytest.fixture(scope="module", params=[0.0, PRESSURE], ids=["vacuum", "pressure"])
def problem(request, rotating_ellipse) -> JointProblem:
    vmec_input = rotating_ellipse(4, 4, 17)
    vmec_input.pres_scale = request.param
    vmec_input.am = np.asarray([1.0, -1.0, 0.0])
    return QuasisymmetryProblem(vmec_input, ntheta=24, nphi=24, max_mode=1)


@pytest.fixture(scope="module")
def keys(problem) -> list[tuple[int, int, int]]:
    return boundary_modes(1, problem.ntor)


@pytest.fixture(scope="module")
def solved(problem):
    return problem.relax(problem.boundary0, ftol=1.0e-14)


@pytest.fixture(scope="module")
def linearization(problem, keys, solved):
    state = np.array(solved.get_state())
    model = problem.create_model(problem.boundary0)
    tangents = problem.state_tangents(model, state, keys)
    evaluation, jacobian = problem.residual_jacobian(
        model, state, problem.boundary0, keys, tangents
    )
    return state, tangents, evaluation, jacobian


@pytest.fixture(scope="module")
def loose(problem, keys):
    state = np.array(problem.relax(problem.boundary0, ftol=1.0e-5).get_state())
    return state, problem.state_tangents(
        problem.create_model(problem.boundary0), state, keys
    )


@pytest.fixture(scope="module")
def moved(problem, keys, loose):
    return _tangent_move(problem, keys, loose[0], loose[1], seed=5)


@pytest.fixture(scope="module")
def template(problem):
    return vmecpp.run(problem.vmec_input, verbose=False, max_threads=1).wout


def _input_at(problem, boundary):
    return problem.vmec_input.model_copy(
        update={"rbc": boundary[0], "zbs": boundary[1]}
    )


def _output_at(problem, boundary, state, template):
    model = _model_at(problem, boundary, state)
    vmec_input = _input_at(problem, boundary)
    quantities = autodiff_wout.wout_quantities(
        geometry.from_cpp(model.get_geometry()), vmec_input
    )
    restart = template.model_copy(
        update={
            k: np.asarray(quantities[k]) for k in ("rmnc", "zmns", "lmns", "lmns_full")
        }
    )
    single = vmec_input.model_copy(
        update={
            "ftol_array": np.asarray([1.0e-30]),
            "niter_array": np.asarray([1]),
            "delt": 1.0e-20,
            "return_outputs_even_if_not_converged": True,
        }
    )
    return vmecpp.run(single, restart_from=restart, verbose=False, max_threads=1).wout


def _simsopt_objective(problem, wout, tmp_path, **grid) -> QuasisymmetryRatioResidual:
    path = tmp_path / "wout_joint.nc"
    wout.save(path)
    return QuasisymmetryRatioResidual(
        Vmec(str(path)),
        np.asarray(problem.surfaces),
        helicity_m=problem.helicity_m,
        helicity_n=problem.helicity_n,
        **grid,
    )


def test_constraints_and_quasisymmetry_match_the_wout_and_simsopt(
    problem, linearization, tmp_path
) -> None:
    evaluation = linearization[2]
    pinned = problem.vmec_input.model_copy(update={"ftol_array": np.asarray([1.0e-14])})
    wout = vmecpp.run(pinned, verbose=False, max_threads=1).wout
    np.testing.assert_allclose(
        evaluation.constraints, _wout_constraints(wout), rtol=1.0e-8
    )
    np.testing.assert_allclose(
        evaluation.parts["quasisymmetry"],
        _simsopt_objective(problem, wout, tmp_path).total(),
        rtol=1.0e-2,
    )


def test_targets_take_the_aspect_ratio_and_the_mean_iota_as_residuals(
    problem, solved
) -> None:
    targets = QuasisymmetryProblem(
        problem.vmec_input, ntheta=24, nphi=24, max_mode=1, targets=True
    )
    held = problem.evaluate(solved, problem.boundary0)
    free = targets.evaluate(solved, targets.boundary0)
    assert free.constraints.size == 0
    np.testing.assert_allclose(
        free.residuals[:2],
        held.constraints - [problem.aspect, problem.mean_iota],
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(free.residuals[2:], held.residuals[:-2], rtol=1.0e-12)
    assert free.parts["mean_iota"] == pytest.approx(held.constraints[1], rel=1.0e-12)


def test_a_state_away_from_force_balance_reaches_the_output_stage_unchanged(
    problem, moved, template
) -> None:
    boundary, state = moved
    wout = _output_at(problem, boundary, state, template)
    indata = _input_at(problem, boundary)._to_cpp_vmecindata()
    reloaded = _vmecpp.VmecModel.create(
        indata,
        problem.ns,
        _vmecpp.HotRestartState(wout=wout._to_cpp_wout(), indata=indata),
    )
    np.testing.assert_allclose(
        reloaded.get_state(), state, rtol=0.0, atol=1.0e-15 * np.abs(state).max()
    )
    model = _model_at(problem, boundary, state, precondition=True)
    reloaded.evaluate(2, 2, True)
    first = [model.fsqr, model.fsqz, model.fsql]
    np.testing.assert_allclose(
        [reloaded.fsqr, reloaded.fsqz, reloaded.fsql], first, rtol=1.0e-10
    )
    assert min(first) > 1.0e3 * NESTED_TOLERANCE


@pytest.mark.parametrize("where", ["loose", "moved"])
def test_constraints_away_from_force_balance_match_the_output_stage(
    problem, loose, moved, template, where
) -> None:
    boundary, state = (problem.boundary0, loose[0]) if where == "loose" else moved
    ev = problem.evaluate(_model_at(problem, boundary, state), boundary)
    wout = _output_at(problem, boundary, state, template)
    np.testing.assert_allclose(ev.constraints, _wout_constraints(wout), rtol=1.0e-12)


@pytest.mark.parametrize("index", [0, 5])
def test_constraint_derivatives_away_from_force_balance_match_the_output_stage(
    problem, keys, loose, template, index
) -> None:
    state, tangents = loose
    _, jacobian = problem.residual_jacobian(
        problem.create_model(problem.boundary0),
        state,
        problem.boundary0,
        keys,
        tangents,
    )
    step = 1.0e-6 / np.abs(tangents[:, index]).max()

    def at(shift: float) -> list[float]:
        bdy = _perturbed_boundary(problem.boundary0, [keys[index]], [shift])
        return _wout_constraints(
            _output_at(problem, bdy, state + shift * tangents[:, index], template)
        )

    diff = _central_difference(at, step)
    scales = np.abs(jacobian[-2:]).max(axis=1)
    np.testing.assert_allclose(
        jacobian[-2:, index] / scales, diff / scales, rtol=0.0, atol=1.0e-6
    )


def test_quasisymmetry_away_from_force_balance_approaches_simsopt_with_ns(
    rotating_ellipse, tmp_path
) -> None:
    differences = []
    for ns in (33, 65):
        prob = QuasisymmetryProblem(
            rotating_ellipse(4, 4, ns), ntheta=24, nphi=24, max_mode=1
        )
        model = prob.relax(prob.boundary0, ftol=1.0e-5)
        ref_wout = vmecpp.run(prob.vmec_input, verbose=False, max_threads=1).wout
        wout = _output_at(prob, prob.boundary0, np.array(model.get_state()), ref_wout)
        ours = prob.evaluate(model, prob.boundary0).residuals[:-2]
        theirs = np.asarray(
            _simsopt_objective(
                prob, wout, tmp_path, ntheta=prob.ntheta, nphi=prob.nphi
            ).residuals()
        )
        differences.append(np.abs(theirs - ours).max() / np.abs(ours).max())
    assert differences[0] < 5.0e-3
    assert differences[1] < 0.7 * differences[0]


@pytest.mark.parametrize("balance", ["converged", "loose"])
def test_state_tangents_keep_the_force_balance(
    problem, keys, linearization, loose, balance
) -> None:
    state, tangents = linearization[:2] if balance == "converged" else loose
    model = problem.create_model(problem.boundary0)

    def apply(product, vector: np.ndarray) -> np.ndarray:
        model.set_state(np.ascontiguousarray(state))
        model.evaluate(2, 2, True)
        return np.asarray(product(np.ascontiguousarray(vector)))[problem.interior]

    checks = [(model.hessian_vector_product, 1.0e-5)]
    if problem.exact_products:
        checks.append((model.exact_hessian_vector_product, 1.0e-10))
    for i, key in enumerate(keys):
        for product, tol in checks:
            scale = np.linalg.norm(apply(product, problem.boundary_map[key]))
            np.testing.assert_allclose(
                apply(product, tangents[:, i]), 0.0, atol=tol * scale, equal_nan=False
            )


@pytest.mark.parametrize("index", [0, 2, 5, 7])
def test_residual_jacobian_matches_converged_solves(
    problem, keys, linearization, index
) -> None:
    state, tangents, _, jacobian = linearization

    def at(shift: float) -> np.ndarray:
        bdy = _perturbed_boundary(problem.boundary0, [keys[index]], [shift])
        return problem.evaluate(
            problem.relax(bdy, state + shift * tangents[:, index], ftol=1.0e-15), bdy
        ).residuals

    diff = _central_difference(at, 1.0e-5)
    np.testing.assert_allclose(
        jacobian[:, index],
        diff,
        rtol=0.0,
        atol=1.0e-4 * np.linalg.norm(diff),
        equal_nan=False,
    )


@pytest.mark.parametrize("index", [0, 2, 5, 7])
def test_residual_jacobian_holds_at_an_unconverged_state(
    problem, keys, loose, index
) -> None:
    state, tangents = loose
    _, jacobian = problem.residual_jacobian(
        problem.create_model(problem.boundary0),
        state,
        problem.boundary0,
        keys,
        tangents,
    )
    step = 1.0e-6 / np.abs(tangents[:, index]).max()

    def at(shift: float) -> np.ndarray:
        bdy = _perturbed_boundary(problem.boundary0, [keys[index]], [shift])
        return problem.evaluate(
            _model_at(problem, bdy, state + shift * tangents[:, index]), bdy
        ).residuals

    diff = _central_difference(at, step)
    np.testing.assert_allclose(
        jacobian[:, index],
        diff,
        rtol=0.0,
        atol=1.0e-6 * np.linalg.norm(diff),
        equal_nan=False,
    )


def test_geometry_directions_match_a_difference_through_the_model(
    problem, loose
) -> None:
    state, tangents = loose
    model = problem.create_model(problem.boundary0)
    directions = problem._geometry_directions(model, state, tangents[:, :3])
    for i in range(3):
        step = 1.0e-7 / max(np.abs(tangents[:, i]).max(), 1.0e-3)

        def geom_at(shift: float, col: int = i) -> np.ndarray:
            model.set_state(np.ascontiguousarray(state + shift * tangents[:, col]))
            model.evaluate(2, 2, False)
            return problem._flat_geometry(model)

        diff = _central_difference(geom_at, step)
        np.testing.assert_allclose(
            directions[i],
            diff,
            rtol=0.0,
            atol=1.0e-8 * np.abs(diff).max(),
            equal_nan=False,
        )


def test_balanced_residuals_match_the_converged_state(problem, solved) -> None:
    boundary = problem.boundary0
    state = np.array(problem.relax(boundary, ftol=1.0e-10).get_state())
    matrix = problem.force_jacobian(problem.create_model(boundary), state)
    values, balanced, _ = problem.balanced_residuals(boundary, state, matrix)
    ref = problem.evaluate(solved, boundary).residuals
    assert np.linalg.norm(problem._penalized(balanced) - ref) < 0.1 * np.linalg.norm(
        problem._penalized(values) - ref
    )


def test_the_residuals_of_a_state_are_evaluated_once(
    problem, solved, linearization, monkeypatch
) -> None:
    state, boundary = linearization[0], problem.boundary0
    matrix = problem.force_jacobian(problem.create_model(boundary), state)
    calls = []
    compiled = problem._residuals
    monkeypatch.setattr(
        problem,
        "_residuals",
        lambda flat, wide: calls.append(1) or compiled(flat, wide),
    )
    monkeypatch.setattr(problem, "_last", None)
    first = problem.evaluate(solved, boundary)
    values, _, _ = problem.balanced_residuals(boundary, state, matrix)
    again = problem.evaluate(solved, boundary)
    assert len(calls) == 1
    np.testing.assert_array_equal(problem._penalized(values), first.residuals)
    np.testing.assert_array_equal(again.residuals, first.residuals)
    moved = state.copy()
    moved[problem.interior[0]] += 1.0e-6
    problem.balanced_residuals(boundary, moved, matrix)
    assert len(calls) == 2


def test_a_step_satisfies_the_linearized_force_balance(problem, keys, loose) -> None:
    state, tangents = loose
    boundary = problem.boundary0
    matrix = problem.force_jacobian(problem.create_model(boundary), state)
    _, _, normal = problem.balanced_residuals(boundary, state, matrix)
    delta = 1.0e-3 * np.random.default_rng(2).standard_normal(len(keys))
    force = np.array(_model_at(problem, boundary, state).get_forces())[problem.interior]
    step_vec = np.ascontiguousarray(normal + tangents @ delta)
    product = np.asarray(
        _model_at(problem, boundary, state).hessian_vector_product(step_vec)
    )[problem.interior]
    np.testing.assert_allclose(
        force + product, 0.0, atol=1.0e-2 * np.linalg.norm(force), equal_nan=False
    )


def test_normal_steps_restore_force_balance(problem, keys, linearization) -> None:
    boundary, moved = _tangent_move(
        problem, keys, linearization[0], linearization[1], 3
    )
    norms = []
    for _ in range(3):
        forces = np.array(_model_at(problem, boundary, moved).get_forces())[
            problem.interior
        ]
        norms.append(np.linalg.norm(forces))
        matrix = problem.force_jacobian(problem.create_model(boundary), moved)
        moved = moved + problem.balanced_residuals(boundary, moved, matrix)[2]
    assert norms[1] < 1.0e-2 * norms[0]
    assert norms[2] < 1.0e-2 * norms[1]


def test_a_normal_step_on_the_factors_of_another_state_matches_its_own(
    problem, keys, linearization
) -> None:
    state, tangents = linearization[:2]
    boundary, moved = _tangent_move(problem, keys, state, tangents, 4)
    last = problem.force_jacobian(problem.create_model(problem.boundary0), state)
    own = problem.force_jacobian(problem.create_model(boundary), moved)
    values, on_last, _ = problem.balanced_residuals(boundary, moved, last)
    _, on_own, _ = problem.balanced_residuals(boundary, moved, own)
    np.testing.assert_allclose(
        on_last,
        on_own,
        rtol=0.0,
        atol=5.0e-2 * np.linalg.norm(on_own - values),
        equal_nan=False,
    )


def _spd_system(rng, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rot, _ = np.linalg.qr(rng.standard_normal((size, size)))
    spec = np.logspace(-4.0, 2.0, size)
    return rot, rot @ np.diag(spec) @ rot.T, rng.standard_normal(size)


def test_gmres_stops_on_the_estimated_error_or_at_its_limit() -> None:
    rng = np.random.default_rng(0)
    rot, matrix, rhs = _spd_system(rng, 40)
    guess = np.logspace(-4.0, 2.0, 40) * np.exp(rng.uniform(-0.2, 0.2, 40))
    guess[0] *= 0.1
    nearby = rot @ np.diag(1.0 / guess) @ rot.T
    products = []

    def apply(v: np.ndarray) -> np.ndarray:
        products.append(1)
        return matrix @ v

    sol = _gmres(apply, lambda v: nearby @ v, rhs)
    exact = np.linalg.solve(matrix, rhs)
    assert len(products) < _NORMAL_ITERATIONS
    assert np.linalg.norm(
        nearby @ (rhs - matrix @ sol)
    ) <= _NORMAL_ERROR * np.linalg.norm(sol)
    assert np.linalg.norm(sol - exact) <= _NORMAL_ERROR * np.linalg.norm(exact)

    _, matrix, rhs = _spd_system(rng, 100)
    products.clear()
    sol = _gmres(apply, lambda v: v, rhs)
    assert len(products) == _NORMAL_ITERATIONS
    assert np.linalg.norm(matrix @ sol - rhs) < np.linalg.norm(rhs)

    called = []
    zero = _gmres(lambda v: called.append(1) or v, lambda v: v, np.zeros(8))
    assert not called
    np.testing.assert_array_equal(zero, 0.0)
    with pytest.raises(ValueError, match="not finite"):
        _gmres(lambda v: v, lambda v: v, np.full(4, np.nan))


def test_a_normal_step_with_a_product_that_is_not_finite_has_no_merit(
    problem, monkeypatch
) -> None:
    state = np.array(problem.relax(problem.boundary0, ftol=1.0e-8).get_state())
    matrix = problem.force_jacobian(problem.create_model(problem.boundary0), state)
    monkeypatch.setattr(
        "vmecpp.joint.autodiff._force_product",
        lambda _m, v, **_kw: np.full(v.size, np.nan),
    )
    _, balanced, normal = problem.balanced_residuals(problem.boundary0, state, matrix)
    assert np.all(np.isnan(balanced))
    assert np.all(np.isnan(normal))


@needs_exact_products
def test_differenced_products_match_the_exact_ones(
    problem, keys, linearization
) -> None:
    state, _, _, jacobian = linearization
    diff_prob = QuasisymmetryProblem(
        problem.vmec_input, ntheta=24, nphi=24, max_mode=1, exact_products=False
    )
    np.testing.assert_array_equal(diff_prob.interior, problem.interior)
    model = diff_prob.create_model(diff_prob.boundary0)
    tangents = diff_prob.state_tangents(model, state, keys)
    _, approx = diff_prob.residual_jacobian(
        model, state, diff_prob.boundary0, keys, tangents
    )
    np.testing.assert_allclose(
        approx,
        jacobian,
        rtol=0.0,
        atol=1.0e-4 * np.abs(jacobian).max(),
        equal_nan=False,
    )


@needs_exact_products
def test_exact_derivatives_hold_at_an_unconverged_state(problem) -> None:
    state = np.array(problem.relax(problem.boundary0, ftol=1.0e-5).get_state())
    d = np.random.default_rng(0).standard_normal(state.size)
    d[problem.prescribed] = 0.0
    d = np.ascontiguousarray(d / np.linalg.norm(d))
    exact = np.asarray(
        _model_at(
            problem, problem.boundary0, state, precondition=True
        ).exact_hessian_vector_product(d)
    )
    diff = np.asarray(
        _model_at(
            problem, problem.boundary0, state, precondition=True
        ).hessian_vector_product(d)
    )
    np.testing.assert_allclose(
        exact, diff, rtol=0.0, atol=1.0e-7 * np.linalg.norm(diff), equal_nan=False
    )


@pytest.mark.parametrize("pressure", [0.0, PRESSURE], ids=["vacuum", "pressure"])
def test_force_is_the_energy_gradient_at_an_unconverged_state(
    rotating_ellipse, pressure: float
) -> None:
    ns = 17
    vi = rotating_ellipse(4, 4, ns)
    vi.tcon0, vi.ncurr, vi.pres_scale = 0.0, 0, pressure
    vi.ai, vi.am = np.asarray([0.2, 0.0, 0.0]), np.asarray([1.0, -1.0, 0.0])
    model = _vmecpp.VmecModel.create(vi._to_cpp_vmecindata(), ns)
    model.evaluate(2, 2, False)
    state = np.array(model.get_state())
    d = np.random.default_rng(1).standard_normal((state.size // (ns * 20), ns, 4, 5))
    d[4:], d[:, [0, 1, ns - 1]], d[:, :, 1] = 0.0, 0.0, 0.0
    direction = d.ravel() / np.linalg.norm(d)
    force = np.asarray(model.get_forces()).copy()

    def energy_at(shift: float) -> float:
        model.set_state(np.ascontiguousarray(state + shift * direction))
        model.evaluate(2, 2, False)
        return float(model.mhd_energy)

    np.testing.assert_allclose(
        force @ direction,
        float(_central_difference(energy_at, 1.0e-5)) * (ns - 1),
        rtol=1.0e-4,
    )


def test_gradient_at_a_loose_state_points_along_the_converged_one(
    problem, keys, linearization
) -> None:
    _, _, evaluation, jacobian = linearization
    ref = jacobian.T @ evaluation.residuals
    state = np.array(problem.relax(problem.boundary0, ftol=1.0e-6).get_state())
    fresh = problem.create_model(problem.boundary0)
    tangents = problem.state_tangents(fresh, state, keys)
    loose_ev, loose_jac = problem.residual_jacobian(
        fresh, state, problem.boundary0, keys, tangents
    )
    grad = loose_jac.T @ loose_ev.residuals
    assert grad @ ref / (np.linalg.norm(grad) * np.linalg.norm(ref)) > 0.99


def test_a_relaxation_rolls_back_to_its_starting_state(problem, linearization) -> None:
    state = linearization[0]
    model = problem.relax(problem.boundary0, state, ftol=1.0e-5)
    model.restore_backup()
    np.testing.assert_array_equal(model.get_state(), state)


def test_threads_reproduce_one_thread(rotating_ellipse) -> None:
    results = []
    for workers in (1, 3):
        prob = QuasisymmetryProblem(
            rotating_ellipse(4, 4, 17), ntheta=24, nphi=24, max_mode=1, workers=workers
        )
        m_keys = boundary_modes(1, prob.ntor)
        bdy = _perturbed_boundary(prob.boundary0, [m_keys[2]], [1.0e-2])
        state = np.array(prob.relax(bdy, ftol=1.0e-8).get_state())
        model = prob.create_model(bdy)
        tangents = prob.state_tangents(model, state, m_keys)
        jac = prob.residual_jacobian(model, state, bdy, m_keys, tangents)[1]
        results.append((state, tangents, jac))
    for single, threaded in zip(*results, strict=True):
        np.testing.assert_array_equal(single, threaded)


def test_inputs_and_stages_outside_the_method_are_refused(rotating_ellipse) -> None:
    for update, max_mode in [
        ({"lasym": True}, 1),
        ({"lfreeb": True}, 1),
        ({}, 4),
        ({"ntor": 2}, 3),
    ]:
        with pytest.raises(ValueError, match="needs"):
            JointProblem(
                rotating_ellipse(4, 4, 17).model_copy(update=update), max_mode=max_mode
            )
    with pytest.raises(ValueError, match="above max_mode"):
        optimize(Constant(rotating_ellipse(4, 4, 17), max_mode=1), (1, 2))
    prob = Constant(rotating_ellipse(4, 4, 17), max_mode=1)
    prob.value = np.nan
    with pytest.raises(ValueError, match="not finite"):
        optimize(prob, (1,))
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(ValueError, match="jax_enable_x64"):
            JointProblem(rotating_ellipse(4, 4, 17))
    finally:
        jax.config.update("jax_enable_x64", True)


def test_an_axis_guess_outside_the_boundary_finds_the_same_interior(
    rotating_ellipse,
) -> None:
    inside = JointProblem(rotating_ellipse(4, 4, 17), max_mode=1)
    vi = rotating_ellipse(4, 4, 17)
    vi.raxis_c = 1.3 * np.eye(1, 5)[0]
    np.testing.assert_array_equal(
        JointProblem(vi, max_mode=1).interior, inside.interior
    )


def test_a_multigrid_input_runs_on_its_last_resolution(rotating_ellipse) -> None:
    single = rotating_ellipse(4, 4, 17)
    multi = single.model_copy(
        update={
            "ns_array": np.asarray([9, 17]),
            "ftol_array": np.asarray([1.0e-6, 1.0e-11]),
            "niter_array": np.asarray([1000, 30000]),
        }
    )
    states = []
    for vi in (single, multi):
        prob = JointProblem(vi, max_mode=1)
        model = prob.relax(prob.boundary0, ftol=1.0e-7)
        assert max(model.fsqr, model.fsqz, model.fsql) <= 1.0e-7
        states.append(np.array(model.get_state()))
    np.testing.assert_array_equal(states[0], states[1])


def test_another_objective_runs_on_the_same_driver(mean_iota_problem) -> None:
    res = optimize(mean_iota_problem, (1,))
    indata = converged_input(
        mean_iota_problem, res.boundary, pin_gauge=True, ns=mean_iota_problem.ns
    )
    wout = vmecpp.run(indata, verbose=False, max_threads=1).wout
    np.testing.assert_allclose(np.mean(np.asarray(wout.iotas)[1:]), 0.3, atol=1.0e-2)


@pytest.fixture
def crossing() -> vmecpp.VmecInput:
    """ConStellaration boundary DCWhGgAc7UMiZ8VC3Lx34BQ, as in tests/test_init.py.

    The surfaces of VMEC's initial guess inside it cross on 25 surfaces and not on
    three.
    """
    return vmecpp.VmecInput.from_file(
        TEST_DATA_DIR / "constellaration_bad_initial_jacobian.json"
    )


def test_a_cold_start_whose_surfaces_cross_starts_from_three_surfaces(crossing) -> None:
    """The relaxation ends in the state of ``Vmec::run`` on one thread and counts the
    force evaluations of both descents."""
    problem = JointProblem(crossing, max_mode=1)
    direct = problem.create_model(problem.boundary0)
    direct.solve()
    assert direct.status == _VMEC_STATUS_BAD_JACOBIAN
    model = problem.relax(problem.boundary0)
    assert model.ns == problem.ns
    assert max(model.fsqr, model.fsqz, model.fsql) <= crossing.ftol_array[-1]
    assert problem.costs.force_evaluations == (
        direct.force_eval_count + model.force_eval_count
    )
    output = _vmecpp.run(
        problem.template, max_threads=1, verbose=_vmecpp.OutputMode.SILENT
    )
    found = model.get_geometry().coefficients
    expected = _vmecpp.make_geometry(output).coefficients
    for name in ("r_cc", "r_ss", "z_sc", "z_cs"):
        np.testing.assert_allclose(
            getattr(found, name),
            getattr(expected, name),
            rtol=1.0e-12,
            atol=1.0e-13,
            err_msg=name,
        )


SHAPED = {
    (0, 0): (0.9995, 0.0),
    (0, 1): (0.05173, -0.139),
    (0, 2): (-0.01226, 0.003922),
    (0, 3): (-0.003544, 0.002354),
    (1, -4): (0.0003604, -0.002199),
    (1, -3): (0.00712, -0.0008866),
    (1, -2): (-0.005009, -0.007858),
    (1, -1): (-0.07218, -0.1057),
    (1, 0): (0.1356, -0.1829),
    (1, 1): (-0.006982, 0.01574),
    (1, 2): (-0.009276, 0.00839),
    (1, 3): (-0.004411, 0.006308),
    (2, -3): (0.002079, 1.903e-05),
    (2, -2): (0.01698, 0.02251),
    (2, -1): (0.0279, 0.01552),
    (2, 0): (-0.009969, -0.02028),
    (2, 1): (-0.0006931, -0.01003),
    (3, -3): (-0.005849, -0.001193),
    (3, -1): (0.001067, 0.02435),
    (3, 0): (-0.005933, -0.001116),
    (3, 1): (0.005489, -0.002624),
    (4, -3): (0.003944, 0.0009145),
    (4, -2): (-0.003378, -0.003212),
    (4, -1): (-0.002986, -0.002517),
    (4, 0): (-0.0005264, -0.001949),
    (4, 1): (0.002853, -0.002171),
}
"""A strongly shaped boundary of three field periods at aspect ratio 8, as rbc and zbs
by (m, n).

The surfaces of VMEC's initial guess inside it cross on 13 surfaces, with the axis moved
as well, and not on three.
"""


@pytest.fixture
def shaped(rotating_ellipse) -> vmecpp.VmecInput:
    vmec_input = rotating_ellipse(5, 5, 13, nfp=3)
    rbc, zbs = np.zeros((5, 11)), np.zeros((5, 11))
    for (m, n), (r, z) in SHAPED.items():
        rbc[m, 5 + n], zbs[m, 5 + n] = r, z
    vmec_input.rbc, vmec_input.zbs = rbc, zbs
    return vmec_input


def test_a_run_starts_inside_surfaces_that_cross_with_the_axis_moved(
    rotating_ellipse, shaped
) -> None:
    """The force of the problem is probed at the first state of a run, which finds the
    interior of a rotating ellipse."""
    problem = MeanIota(shaped, max_mode=1)
    smooth = JointProblem(rotating_ellipse(5, 5, 13, nfp=3), max_mode=1)
    np.testing.assert_array_equal(problem.interior, smooth.interior)
    first = problem.evaluate(problem.relax(problem.boundary0), problem.boundary0)
    result = optimize(problem, (1,), max_steps=1)
    assert result.evaluation.merit < first.merit


@pytest.mark.parametrize("scale", [1.05, 2.0], ids=["after refinement", "on three"])
def test_a_boundary_with_no_start_from_three_surfaces_raises(crossing, scale) -> None:
    """With its m = 2 modes raised by 5% the surfaces cross after the refinement from
    three surfaces, and with them doubled on the three.

    ``vmecpp.run`` raises for both.
    """
    rbc, zbs = np.array(crossing.rbc), np.array(crossing.zbs)
    rbc[2] *= scale
    zbs[2] *= scale
    raised = crossing.model_copy(update={"rbc": rbc, "zbs": zbs})
    with pytest.raises(RuntimeError, match="first iterations"):
        vmecpp.run(raised, verbose=False, max_threads=1)
    with pytest.raises(RuntimeError, match="also from three surfaces"):
        JointProblem(raised, max_mode=1)
    with pytest.raises(RuntimeError, match="also from three surfaces"):
        JointProblem(crossing, max_mode=1).relax(np.stack([rbc, zbs]))


def test_a_stage_reports_how_it_ended(rotating_ellipse) -> None:
    limited = optimize(
        QuasisymmetryProblem(rotating_ellipse(4, 4, 17), max_mode=1), (1,), max_steps=1
    )
    assert [s.stopped for s in limited.stages] == ["max_steps"]
    stuck = optimize(Constant(rotating_ellipse(4, 4, 17), max_mode=1), (1,))
    assert [s.stopped for s in stuck.stages] == ["no_step"]
    assert stuck.steps == []


def test_a_solve_that_raises_counts_its_force_evaluations(
    rotating_ellipse, monkeypatch
) -> None:
    class Raises:
        force_eval_count = 7

        def solve(self) -> None:
            raise RuntimeError

    prob = Constant(rotating_ellipse(4, 4, 17), max_mode=1)
    monkeypatch.setattr(prob, "create_model", lambda *_a: Raises())
    with pytest.raises(RuntimeError):
        prob.relax(prob.boundary0, ftol=1.0e-6)
    assert prob.costs.force_evaluations == 7


def test_steps_on_which_vmec_raises_end_the_stage(
    mean_iota_problem, monkeypatch
) -> None:
    base_relax = mean_iota_problem.relax

    def relax(bdy, *args, **kwargs):
        if not np.array_equal(bdy, mean_iota_problem.boundary0):
            raise RuntimeError
        return base_relax(bdy, *args, **kwargs)

    monkeypatch.setattr(mean_iota_problem, "relax", relax)
    res = optimize(mean_iota_problem, (1,), error_fraction=0.3)
    stage = res.stages[0]
    assert res.steps == []
    assert (
        stage.stopped,
        stage.failed_solves,
        stage.tightened,
        stage.rejected_steps,
    ) == ("no_step", 24, 2, 0)


def test_a_run_keeps_its_result_when_the_last_normal_step_fails(
    mean_iota_problem, monkeypatch
) -> None:
    base_relax = mean_iota_problem.relax
    raised = []

    def relax(bdy, state=None, ftol=None, niter=None):
        if state is not None and niter is None and not raised:
            raised.append(1)
            raise RuntimeError
        return base_relax(bdy, state, ftol, niter)

    monkeypatch.setattr(mean_iota_problem, "relax", relax)
    res = optimize(mean_iota_problem, (1,), max_steps=1)
    assert raised
    assert res.force_residual <= 3.0 * NESTED_TOLERANCE


@pytest.mark.parametrize("gate", ["plain", "merit"])
def test_step_refusal_skips_force_jacobian_assembly(
    mean_iota_problem, monkeypatch, gate: str
) -> None:
    base_eval = mean_iota_problem.evaluate
    base_bal = mean_iota_problem.balanced_residuals
    first: list[np.ndarray] = []

    def evaluate(model, bdy):
        ev = base_eval(model, bdy)
        if not np.array_equal(bdy, mean_iota_problem.boundary0):
            ev.residuals = ev.residuals + 1.0 if gate == "plain" else first[0].copy()
        return ev

    def balanced(bdy, state, matrix):
        vals, bal, normal = base_bal(bdy, state, matrix)
        if np.array_equal(bdy, mean_iota_problem.boundary0):
            first[:] = [vals]
        else:
            bal = bal + 1.0
        return vals, bal, normal

    monkeypatch.setattr(mean_iota_problem, "evaluate", evaluate)
    if gate == "merit":
        monkeypatch.setattr(mean_iota_problem, "balanced_residuals", balanced)
    res = optimize(mean_iota_problem, (1,))
    assert res.steps == []
    assert (
        res.stages[0].stopped,
        res.stages[0].rejected_steps,
        mean_iota_problem.costs.assemblies,
    ) == ("no_step", 24, 3)


def test_the_merit_on_its_own_factors_decides_a_step(
    mean_iota_problem, monkeypatch
) -> None:
    base_fj = mean_iota_problem.force_jacobian
    base_bal = mean_iota_problem.balanced_residuals
    tags: dict[int, bytes] = {}

    def fj(model, state):
        mat = base_fj(model, state)
        tags[id(mat)] = np.ascontiguousarray(state).tobytes()
        return mat

    def balanced(bdy, state, matrix):
        vals, bal, normal = base_bal(bdy, state, matrix)
        if not np.array_equal(bdy, mean_iota_problem.boundary0):
            own = tags.get(id(matrix)) == np.ascontiguousarray(state).tobytes()
            bal = bal + 1.0 if own else 0.5 * bal
        return vals, bal, normal

    monkeypatch.setattr(mean_iota_problem, "force_jacobian", fj)
    monkeypatch.setattr(mean_iota_problem, "balanced_residuals", balanced)
    res = optimize(mean_iota_problem, (1,))
    assert res.steps == []
    assert res.stages[0].rejected_steps > 0
    assert mean_iota_problem.costs.assemblies > 2


def test_a_state_that_cannot_be_relaxed_further_stays(
    mean_iota_problem, monkeypatch
) -> None:
    state = mean_iota_problem.relax(
        mean_iota_problem.boundary0, ftol=1.0e-5
    ).get_state()
    point = _joint_point(mean_iota_problem, mean_iota_problem.boundary0, state)
    assert _relaxed_further(mean_iota_problem, point, 1.0e-6) is not None
    relaxations = []

    def raises(*_a, **_kw):
        relaxations.append(1)
        raise RuntimeError

    monkeypatch.setattr(mean_iota_problem, "relax", raises)
    assert _relaxed_further(mean_iota_problem, point, 1.0e-6) is None
    relaxations.clear()
    end = Stage(1)
    for _ in range(2):
        point, tol = _tightened(mean_iota_problem, point, 1.0e-5, 0.0, end)
        assert tol == 1.0e-5
    assert (len(relaxations), end.tightened) == (1, 0)


def test_a_start_with_a_nearly_singular_force_jacobian_meets_the_constraints(
    rotating_ellipse,
) -> None:
    vi = rotating_ellipse(5, 5, 25)
    vi.rbc[1, 5] = vi.zbs[1, 5] = 0.12
    vi.rbc[1, 6], vi.zbs[1, 6] = 0.02, -0.02
    vi.pres_scale, vi.am = 10000.0, np.asarray([1.0, -1.0, 0.0])
    prob = QuasisymmetryProblem(vi, max_mode=1)
    res = optimize(prob, (1,))
    np.testing.assert_allclose(
        res.evaluation.constraints,
        [prob.aspect, prob.mean_iota],
        rtol=10.0 * CONSTRAINT_TOLERANCE,
    )


def test_the_merit_takes_the_normal_step_within_its_radius(
    problem, loose, monkeypatch
) -> None:
    boundary = problem.boundary0
    size = _joint_point(problem, boundary, loose[0]).normal_size
    changes, steps, errors = [], [], []
    for fraction in (0.2, 0.1):
        monkeypatch.setattr(
            "vmecpp.joint._NORMAL_RADIUS", fraction * size / np.abs(boundary[0]).max()
        )
        point = _joint_point(problem, boundary, loose[0])
        changes.append(point.balanced - point.residuals)
        steps.append(np.abs(point.normal_step()).max())
        errors.append(point.merit_error / np.linalg.norm(point.balanced))
    np.testing.assert_allclose(changes[1], 0.5 * changes[0], rtol=1.0e-9, atol=1.0e-14)
    np.testing.assert_allclose(steps, [0.2 * size, 0.1 * size])
    np.testing.assert_allclose(errors[1], errors[0])


@pytest.fixture(scope="module")
def nested_and_joint(rotating_ellipse):
    results = {}
    for name in ("nested", "joint"):
        prob = QuasisymmetryProblem(
            rotating_ellipse(4, 4, 17), ntheta=24, nphi=24, max_mode=2
        )
        results[name] = (
            prob,
            optimize(prob, (1, 2), nested=name == "nested", constraint_tolerance=TIGHT),
        )
    return results


@pytest.mark.parametrize("name", ["nested", "joint"])
def test_both_methods_meet_the_constraints_from_the_ellipse(
    nested_and_joint, name, tmp_path
) -> None:
    prob, res = nested_and_joint[name]
    np.testing.assert_allclose(
        res.evaluation.constraints, [prob.aspect, prob.mean_iota], rtol=10.0 * TIGHT
    )
    indata = converged_input(prob, res.boundary, pin_gauge=True, ns=prob.ns)
    wout = vmecpp.run(indata, verbose=False, max_threads=1).wout
    assert max(wout.fsqr, wout.fsqz, wout.fsql) <= wout.ftolv
    np.testing.assert_allclose(wout.aspect, prob.aspect, rtol=10.0 * TIGHT)
    np.testing.assert_allclose(
        np.mean(np.asarray(wout.iotas)[1:]), prob.mean_iota, rtol=1.0e-4
    )
    assert _simsopt_objective(prob, wout, tmp_path).total() < 5.0e-3
    assert res.force_residual <= 3.0 * NESTED_TOLERANCE
    np.testing.assert_allclose(
        res.evaluation.merit, res.steps[-1].evaluation.merit, rtol=5.0e-2
    )


def test_joint_uses_fewer_force_evaluations_for_the_same_error(
    nested_and_joint,
) -> None:
    nested_prob, nested = nested_and_joint["nested"]
    joint_prob, joint = nested_and_joint["joint"]
    assert (
        joint_prob.costs.force_evaluations < 0.85 * nested_prob.costs.force_evaluations
    )
    assert (
        joint.steps[-1].evaluation.parts["quasisymmetry"]
        < 2.0 * nested.steps[-1].evaluation.parts["quasisymmetry"]
    )


def test_simsopt_baseline_reduces_quasisymmetry_from_the_ellipse(
    joint_example, rotating_ellipse
) -> None:
    prob = QuasisymmetryProblem(
        rotating_ellipse(3, 3, 13), ntheta=16, nphi=16, max_mode=1
    )
    start_qs = prob.evaluate(
        prob.relax(prob.boundary0, ftol=NESTED_TOLERANCE), prob.boundary0
    ).parts["quasisymmetry"]
    boundary, lines = joint_example.run_simsopt(prob, (1,), workers=1, max_nfev=4)
    assert boundary is not None
    end_qs = prob.evaluate(prob.relax(boundary, ftol=NESTED_TOLERANCE), boundary).parts[
        "quasisymmetry"
    ]
    assert end_qs < start_qs
    assert any(line.startswith("simsopt:") for line in lines)
