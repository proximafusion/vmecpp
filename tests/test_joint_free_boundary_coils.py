# SPDX-FileCopyrightText: 2026-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""examples/joint_free_boundary_coils.py against the Biot-Savart field of moved coils,
VMEC++'s own free-boundary run and differences of converged free boundaries."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from simsopt import configs
from simsopt.field import BiotSavart, Current, coils_via_symmetries
from simsopt.mhd import Vmec
from simsopt.mhd.vmec_diagnostics import QuasisymmetryRatioResidual

import vmecpp
from vmecpp.cpp import _vmecpp  # type: ignore[import]

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import joint_free_boundary  # type: ignore
import joint_free_boundary_coils  # type: ignore

needs_exact_products = pytest.mark.skipif(
    not _vmecpp.VMECPP_ENABLE_ENZYME,
    reason="the exact force Jacobian needs an Enzyme-enabled build",
)


@pytest.fixture(scope="module")
def case():
    """The free-boundary input for the Giuliani coils, their field with currents and
    base-coil positions as controls, and those controls."""
    vmec_input, field = joint_free_boundary_coils.giuliani(5, 5, 15, 0)
    return vmec_input, field, field.controls()


@pytest.fixture(scope="module")
def problem(case):
    vmec_input, field, design = case
    wout = vmecpp.run(
        vmec_input.model_copy(update={"lfreeb": False}),
        max_threads=1,
        verbose=False,
    ).wout
    return joint_free_boundary.FreeBoundaryProblem(
        vmec_input=vmec_input,
        field=field,
        scales=field.scales(design, 0.05, 5.0e-3),
        controls0=design,
        aspect=float(wout.aspect),
        mean_iota=float(np.mean(np.asarray(wout.iotas)[1:])),
        ntheta=24,
        nphi=24,
        surfaces=(0.5, 1.0),
    )


@pytest.fixture(scope="module")
def free_boundary(problem, case):
    """The converged discrete free boundary of the coils as they are."""
    return joint_free_boundary.converge(problem, None, case[2])


def test_the_field_of_moved_controls_is_that_of_the_moved_coils(case) -> None:
    """The field of controls with a changed current and a changed position matches the
    Biot-Savart field of coils built with them."""
    _, field, design = case
    count = len(field.currents)
    controls = design.copy()
    controls[1] *= 1.02
    controls[count + 2] += 4.0e-3
    r = np.array([1.0, 1.1, 0.9])
    phi = np.array([0.1, 0.7, 1.9])
    z = np.array([0.0, 0.05, -0.04])
    components = field(controls)[0](r, phi, z)
    curves, currents, _, nfp = configs.get_data("giuliani")[:4]
    values = [float(current.get_value()) for current in currents]
    values[1] *= 1.02
    coefficients = curves[0].x.copy()
    coefficients[field.free[0][2]] += 4.0e-3
    curves[0].x = coefficients
    reference = BiotSavart(
        coils_via_symmetries(curves, [Current(value) for value in values], nfp, True)
    )
    reference.set_points(np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1))
    b = reference.B()
    expected = (
        b[:, 0] * np.cos(phi) + b[:, 1] * np.sin(phi),
        -b[:, 0] * np.sin(phi) + b[:, 1] * np.cos(phi),
        b[:, 2],
    )
    for component, value in zip(components, expected, strict=True):
        np.testing.assert_allclose(component, value, rtol=1.0e-12)


@needs_exact_products
def test_giuliani_free_boundary_matches_vmecpps_own_run(
    problem, case, free_boundary
) -> None:
    """Coupled discrete-force Newton on the Giuliani coils matches VMEC++'s own free-
    boundary run in aspect ratio, mean iota and quasisymmetry."""
    assert free_boundary["force_norm"] < 1.0e-10
    parts = problem.parts(free_boundary["residuals"])
    magnetic_field, currents = problem.field.for_run(case[2])
    wout = vmecpp.run(
        problem.vmec_input.model_copy(
            update={
                "lfreeb": True,
                "always_fix_m1_gauge": True,
                "extcur": currents,
                "ftol_array": np.array([1.0e-14]),
            }
        ),
        magnetic_field,
        verbose=False,
        max_threads=1,
    ).wout
    np.testing.assert_allclose(parts["aspect"], wout.aspect, rtol=1.0e-5)
    np.testing.assert_allclose(
        parts["mean_iota"], np.mean(np.asarray(wout.iotas)[1:]), rtol=1.0e-4
    )
    rbc, zbs = problem.boundary_coefficients(free_boundary["state"], case[2])
    xm = np.asarray(wout.xm, dtype=int)
    xn = np.asarray(wout.xn, dtype=int) // int(wout.nfp)
    expected_rbc = np.zeros_like(rbc)
    expected_zbs = np.zeros_like(zbs)
    for m, n, r_val, z_val in zip(
        xm, xn, np.asarray(wout.rmnc)[:, -1], np.asarray(wout.zmns)[:, -1], strict=True
    ):
        if m < problem.mpol and abs(n) <= problem.ntor:
            expected_rbc[m, n + problem.ntor] = r_val
            expected_zbs[m, n + problem.ntor] = z_val
    np.testing.assert_allclose(rbc, expected_rbc, rtol=0.0, atol=1.0e-4)
    np.testing.assert_allclose(zbs, expected_zbs, rtol=0.0, atol=1.0e-4)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "wout_check.nc"
        wout.save(path)
        expected_qs = QuasisymmetryRatioResidual(
            Vmec(str(path)),
            np.asarray(problem.surfaces),
            helicity_m=problem.helicity_m,
            helicity_n=problem.helicity_n,
            ntheta=problem.ntheta,
            nphi=problem.nphi,
        ).total()
    np.testing.assert_allclose(parts["quasisymmetry"], expected_qs, rtol=6.0e-2)


@needs_exact_products
@pytest.mark.parametrize("index", [0, 6])
def test_control_derivatives_match_converged_free_boundaries(
    problem, free_boundary, index
) -> None:
    """Derivatives of the objective residuals and state with respect to a coil current
    and coil position match central differences of converged discrete free
    boundaries."""
    relative = 5.0e-2
    sides = []
    for sign in (1.0, -1.0):
        controls = free_boundary["controls"].copy()
        controls[index] += sign * relative * problem.scales[index]
        change = sign * relative * free_boundary["sensitivity"][:, index]
        sides.append(
            joint_free_boundary.converge(
                problem, free_boundary["state"] + change, controls
            )
        )
    for derivative, name in (("reduced", "residuals"), ("sensitivity", "state")):
        difference = (sides[0][name] - sides[1][name]) / (2.0 * relative)
        np.testing.assert_allclose(
            free_boundary[derivative][:, index],
            difference,
            rtol=0.0,
            atol=5.0e-4 * np.linalg.norm(difference),
            err_msg=name,
        )
