# SPDX-FileCopyrightText: 2026-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""examples/joint_free_boundary.py against VMEC++'s discrete free-boundary equations,
finite differences of converged free boundaries and VMEC++'s own free-boundary runs."""

import sys
from pathlib import Path

import numpy as np
import pytest

import vmecpp
from vmecpp.cpp import _vmecpp  # type: ignore[import]

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import joint_free_boundary  # type: ignore

needs_exact_products = pytest.mark.skipif(
    not _vmecpp.VMECPP_ENABLE_ENZYME,
    reason="the exact force Jacobian needs an Enzyme-enabled build",
)


@pytest.fixture(scope="module")
def case():
    """The CTH-like free-boundary input, its coil response table and initial
    currents."""
    vmec_input, response = joint_free_boundary.cth_like(15)
    return vmec_input, response, np.asarray(vmec_input.extcur, dtype=float)


@pytest.fixture(scope="module")
def problem(case):
    vmec_input, response, currents = case
    return joint_free_boundary.FreeBoundaryProblem(
        vmec_input=vmec_input,
        field=joint_free_boundary.CoilCurrents(response),
        scales=np.abs(currents),
        controls0=currents,
        aspect=5.5,
        mean_iota=1.15,
    )


@pytest.fixture(scope="module")
def free_boundary(problem, case):
    """The converged discrete free boundary at the input currents."""
    return joint_free_boundary.converge(problem, None, case[2])


@pytest.fixture(scope="module")
def nested_and_joint(problem, free_boundary):
    """Linearization counts and converged equilibria of the nested and joint runs."""
    results = {}
    for name in ("nested", "joint"):
        problem.linearizations = 0
        result = joint_free_boundary.optimize(
            problem, free_boundary, nested=name == "nested"
        )
        results[name] = (
            problem.linearizations,
            joint_free_boundary.converge(problem, result["state"], result["controls"]),
        )
    return results


def _vmecpp_own(vmec_input, response, currents, *, ftol=1.0e-12):
    """The wout of VMEC++'s own free-boundary run at ``currents``."""
    return vmecpp.run(
        vmec_input.model_copy(
            update={
                "extcur": np.asarray(currents, dtype=float),
                "always_fix_m1_gauge": True,
                "ftol_array": np.array([ftol]),
            }
        ),
        response,
        verbose=False,
        max_threads=1,
    ).wout


def _wout_boundary(wout, mpol: int, ntor: int) -> tuple[np.ndarray, np.ndarray]:
    rbc = np.zeros((mpol, 2 * ntor + 1), dtype=float)
    zbs = np.zeros((mpol, 2 * ntor + 1), dtype=float)
    xm = np.asarray(wout.xm, dtype=int)
    xn = np.asarray(wout.xn, dtype=int) // int(wout.nfp)
    rmnc = np.asarray(wout.rmnc)[:, -1]
    zmns = np.asarray(wout.zmns)[:, -1]
    for m, n, r_val, z_val in zip(xm, xn, rmnc, zmns, strict=True):
        if m < mpol and abs(n) <= ntor:
            rbc[m, n + ntor] = r_val
            zbs[m, n + ntor] = z_val
    return rbc, zbs


def test_free_boundary_model_force_vanishes_at_vmecpp_equilibrium(case) -> None:
    """VMEC++'s discrete free-boundary force vanishes at a converged free-boundary run
    and the vacuum contribution acts on the boundary alone."""
    vmec_input, response, currents = case
    wout = _vmecpp_own(vmec_input, response, currents)
    cpp_indata = vmec_input._to_cpp_vmecindata()
    ns = int(vmec_input.ns_array[-1])
    hot = _vmecpp.HotRestartState(wout._to_cpp_wout(), cpp_indata)
    model = _vmecpp.VmecModel.create(
        cpp_indata, ns, response._to_cpp_magnetic_field_response_table(), hot
    )
    model.activate_free_boundary()
    model.evaluate(2, 2, False, True)
    total_force = np.asarray(model.get_forces(), dtype=float)
    vac_force = np.asarray(model.evaluate_vacuum_force(True), dtype=float)
    interior, boundary = joint_free_boundary._active_interior_and_boundary(
        model, exact=bool(_vmecpp.VMECPP_ENABLE_ENZYME)
    )
    np.testing.assert_allclose(total_force[interior], 0.0, atol=1.0e-6)
    np.testing.assert_allclose(total_force[boundary], 0.0, atol=1.0e-6)
    np.testing.assert_array_equal(vac_force[interior], 0.0)
    assert float(np.abs(vac_force[boundary]).max()) > 1.0e-2


@needs_exact_products
def test_exact_plasma_jacobian_matches_finite_difference(case) -> None:
    """Enzyme force-Jacobian products on an active free-boundary model match central
    differences of the plasma force on both interior and boundary rows."""
    vmec_input, response, currents = case
    wout = _vmecpp_own(vmec_input, response, currents)
    cpp_indata = vmec_input._to_cpp_vmecindata()
    ns = int(vmec_input.ns_array[-1])
    hot = _vmecpp.HotRestartState(wout._to_cpp_wout(), cpp_indata)
    model = _vmecpp.VmecModel.create(
        cpp_indata, ns, response._to_cpp_magnetic_field_response_table(), hot
    )
    model.activate_free_boundary()
    model.evaluate(2, 2, False, True)
    x0 = np.asarray(model.get_state(), dtype=float)
    interior, boundary = joint_free_boundary._active_interior_and_boundary(
        model, exact=True
    )
    rng = np.random.default_rng(7)
    direction = np.zeros_like(x0)
    active = np.concatenate([interior, boundary])
    direction[active] = rng.standard_normal(active.size)
    direction /= np.linalg.norm(direction)
    model.set_state(x0)
    hv_exact = np.asarray(model.exact_hessian_vector_product(direction, True))
    eps = 1.0e-7
    sides = []
    for sign in (1.0, -1.0):
        model.set_state(x0 + sign * eps * direction)
        model.evaluate(2, 2, False, True)
        f_total = np.asarray(model.get_forces(), dtype=float)
        f_vac = np.asarray(model.evaluate_vacuum_force(True), dtype=float)
        sides.append(f_total - f_vac)
    hv_fd = (sides[0] - sides[1]) / (2.0 * eps)
    np.testing.assert_allclose(
        hv_exact[interior], hv_fd[interior], rtol=1.0e-6, atol=1.0e-7
    )
    np.testing.assert_allclose(
        hv_exact[boundary], hv_fd[boundary], rtol=1.0e-6, atol=1.0e-7
    )


@needs_exact_products
def test_geometry_state_jvp_vjp_adjoint_on_free_boundary(case) -> None:
    """GeometryStateJvp and GeometryStateVjp are transposes on a free-boundary model."""
    vmec_input, response, currents = case
    wout = _vmecpp_own(vmec_input, response, currents)
    cpp_indata = vmec_input._to_cpp_vmecindata()
    ns = int(vmec_input.ns_array[-1])
    hot = _vmecpp.HotRestartState(wout._to_cpp_wout(), cpp_indata)
    model = _vmecpp.VmecModel.create(
        cpp_indata, ns, response._to_cpp_magnetic_field_response_table(), hot
    )
    model.activate_free_boundary()
    model.evaluate(2, 2, False, True)
    rng = np.random.default_rng(3)
    state_dot = rng.standard_normal(model.get_state().size)
    coeff_dot, flux_dot = model.geometry_state_jvp(state_dot)
    coeff_bar = rng.standard_normal(coeff_dot.size)
    flux_bar = rng.standard_normal(flux_dot.size)
    state_bar = np.asarray(model.geometry_state_vjp(coeff_bar, flux_bar), dtype=float)
    lhs = float(np.dot(coeff_bar, coeff_dot) + np.dot(flux_bar, flux_dot))
    rhs = float(np.dot(state_bar, state_dot))
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-12, atol=1.0e-12)


@needs_exact_products
def test_the_free_boundary_matches_vmecpps_own_run(
    problem, case, free_boundary
) -> None:
    """Coupled Newton on the discrete boundary force converges to the same equilibrium
    as VMEC++'s own free-boundary run."""
    assert free_boundary["force_norm"] < 1.0e-10
    parts = problem.parts(free_boundary["residuals"])
    wout = _vmecpp_own(case[0], case[1], case[2])
    np.testing.assert_allclose(parts["aspect"], wout.aspect, rtol=1.0e-6)
    np.testing.assert_allclose(
        parts["mean_iota"], np.mean(np.asarray(wout.iotas)[1:]), rtol=1.0e-6
    )
    rbc, zbs = problem.boundary_coefficients(free_boundary["state"], case[2])
    expected_rbc, expected_zbs = _wout_boundary(wout, problem.mpol, problem.ntor)
    np.testing.assert_allclose(rbc, expected_rbc, rtol=0.0, atol=1.0e-5)
    np.testing.assert_allclose(zbs, expected_zbs, rtol=0.0, atol=1.0e-5)


def test_solovev_free_boundary_matches_vmecpps_own_run() -> None:
    """Axisymmetric ncurr=0 discrete free-boundary Newton matches VMEC++'s own run."""
    vmec_input, response = joint_free_boundary.solovev_free_boundary(32)
    currents = np.asarray(vmec_input.extcur, dtype=float)
    problem = joint_free_boundary.FreeBoundaryProblem(
        vmec_input=vmec_input,
        field=joint_free_boundary.CoilCurrents(response),
        scales=np.maximum(np.abs(currents), 1.0),
        controls0=currents,
        aspect=3.2,
        mean_iota=0.34,
    )
    point = joint_free_boundary.converge(problem, None, currents, tolerance=1.0e-9)
    assert point["force_norm"] < 1.0e-9
    parts = problem.parts(point["residuals"])
    wout = _vmecpp_own(vmec_input, response, currents, ftol=1.0e-14)
    np.testing.assert_allclose(parts["aspect"], wout.aspect, rtol=1.0e-5)
    np.testing.assert_allclose(
        parts["mean_iota"], np.mean(np.asarray(wout.iotas)[1:]), rtol=1.0e-12
    )
    rbc, zbs = problem.boundary_coefficients(point["state"], currents)
    expected_rbc, expected_zbs = _wout_boundary(wout, problem.mpol, problem.ntor)
    np.testing.assert_allclose(rbc, expected_rbc, rtol=0.0, atol=1.0e-5)
    np.testing.assert_allclose(zbs, expected_zbs, rtol=0.0, atol=1.0e-5)


@needs_exact_products
def test_every_boundary_mode_of_the_free_boundary_is_stable(free_boundary) -> None:
    """The eigenvalues of the discrete boundary Schur complement have positive real part
    where VMEC++ settles."""
    assert np.all(np.linalg.eigvals(free_boundary["schur"]).real > 0.0)


@needs_exact_products
@pytest.mark.parametrize("index", [0, 1])
def test_current_derivatives_match_converged_free_boundaries(
    problem, free_boundary, index
) -> None:
    """Derivatives of the objective residuals and state with respect to a current match
    central differences of converged discrete free boundaries."""
    relative = 2.0e-3
    sides = []
    for sign in (1.0, -1.0):
        currents = free_boundary["controls"].copy()
        currents[index] += sign * relative * problem.scales[index]
        change = sign * relative * free_boundary["sensitivity"][:, index]
        sides.append(
            joint_free_boundary.converge(
                problem, free_boundary["state"] + change, currents
            )
        )
    for derivative, name in (("reduced", "residuals"), ("sensitivity", "state")):
        difference = (sides[0][name] - sides[1][name]) / (2.0 * relative)
        np.testing.assert_allclose(
            free_boundary[derivative][:, index],
            difference,
            rtol=0.0,
            atol=1.0e-4 * np.linalg.norm(difference),
            err_msg=name,
        )


@needs_exact_products
def test_a_loosely_relaxed_state_is_restored_in_linearize(
    problem, free_boundary
) -> None:
    """Linearizing a loosely relaxed state reduces the residual error and Newton
    converges it to the same equilibrium."""
    loose = problem.initial_state(free_boundary["controls"], ftol=1.0e-8)
    point = problem.linearize(loose, free_boundary["controls"])
    unbalanced_err = np.linalg.norm(point["residuals"] - free_boundary["residuals"])
    balanced_err = np.linalg.norm(point["balanced"] - free_boundary["residuals"])
    assert balanced_err < 0.25 * unbalanced_err
    converged = joint_free_boundary.converge(problem, loose, free_boundary["controls"])
    np.testing.assert_allclose(
        converged["residuals"], free_boundary["residuals"], rtol=0.0, atol=1.0e-9
    )


@needs_exact_products
def test_a_tether_adds_the_distance_from_its_anchor_to_the_residuals(
    problem, free_boundary, monkeypatch
) -> None:
    controls = free_boundary["controls"]
    monkeypatch.setattr(problem, "tether", 1.0e-2)
    monkeypatch.setattr(problem, "anchor", controls - 2.0 * problem.scales)
    point = problem.linearize(free_boundary["state"], controls)
    count = controls.size
    np.testing.assert_allclose(point["balanced"][-count:], 2.0e-2)
    np.testing.assert_allclose(point["reduced"][-count:], 1.0e-2 * np.eye(count))
    np.testing.assert_allclose(
        point["balanced"][:-count], free_boundary["balanced"], atol=1.0e-9
    )
    np.testing.assert_allclose(
        point["merit"], free_boundary["merit"] + count * 4.0e-4, rtol=1.0e-9
    )


@needs_exact_products
def test_both_methods_reach_the_same_currents(nested_and_joint) -> None:
    np.testing.assert_allclose(
        nested_and_joint["joint"][1]["controls"],
        nested_and_joint["nested"][1]["controls"],
        rtol=1.0e-6,
    )


@needs_exact_products
def test_joint_takes_fewer_linearizations(nested_and_joint) -> None:
    assert nested_and_joint["joint"][0] < nested_and_joint["nested"][0]


@needs_exact_products
@pytest.mark.parametrize("name", ["nested", "joint"])
def test_vmecpps_own_run_at_the_currents_found_meets_the_targets(
    problem, case, nested_and_joint, name
) -> None:
    wout = _vmecpp_own(case[0], case[1], nested_and_joint[name][1]["controls"])
    assert max(wout.fsqr, wout.fsqz, wout.fsql) <= wout.ftolv
    np.testing.assert_allclose(wout.aspect, problem.aspect, rtol=1.0e-6)
    np.testing.assert_allclose(
        np.mean(np.asarray(wout.iotas)[1:]), problem.mean_iota, rtol=1.0e-6
    )
