# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Tests for an independent lambda Fourier resolution.

``mpol_geometry`` / ``ntor_geometry`` cap the geometry (R, Z) resolution below
the working ``mpol`` / ``ntor`` while lambda keeps the full resolution. The
tests drive cma with the geometry capped below its resolution and check that the
capped modes are frozen at zero, that lambda is still resolved above the cap, and
that a cap equal to the working resolution is a no-op.

The radial current that a truncated lambda leaves is compared with the one of the
solver's own fields on its angle grid, and must fall when only lambda gets more modes.
"""

import logging
from pathlib import Path

import numpy as np
import pytest

import vmecpp
from vmecpp._radial_current import radial_current_drift

REPO_ROOT = Path(__file__).parent.parent
TEST_DATA_DIR = REPO_ROOT / "src" / "vmecpp" / "cpp" / "vmecpp" / "test_data"


def _modes_first(array: np.ndarray, mnmax: int) -> np.ndarray:
    """Return ``array`` with the Fourier-mode axis (length ``mnmax``) first."""
    a = np.asarray(array, dtype=float)
    return a if a.shape[0] == mnmax else a.T


def _cma(mpol_geometry: int = -1, ntor_geometry: int = -1) -> vmecpp.VmecInput:
    """Cma capped at (mpol_geometry, ntor_geometry), run for a few iterations."""
    return vmecpp.VmecInput.from_file(TEST_DATA_DIR / "cma.json").model_copy(
        update={
            "mpol_geometry": mpol_geometry,
            "ntor_geometry": ntor_geometry,
            "ns_array": np.array([25], dtype=np.int64),
            "ftol_array": np.array([1e-12]),
            "niter_array": np.array([80], dtype=np.int64),
            "return_outputs_even_if_not_converged": True,
        }
    )


def test_geometry_cap_at_full_resolution_is_a_noop():
    """A geometry cap equal to the working resolution must not change the run."""
    baseline = vmecpp.run(_cma(), max_threads=1).wout  # mpol_geometry unset (-1)
    full = _cma()
    capped = vmecpp.run(
        _cma(mpol_geometry=full.mpol, ntor_geometry=full.ntor), max_threads=1
    ).wout

    for name in ("rmnc", "zmns", "lmns"):
        np.testing.assert_array_equal(
            np.asarray(getattr(capped, name)), np.asarray(getattr(baseline, name))
        )
    assert capped.niter == baseline.niter


def test_geometry_frozen_while_lambda_is_resolved():
    """Above the geometry cap, R/Z stay at zero while lambda keeps content."""
    mpol_geometry, ntor_geometry = 3, 4
    inp = _cma(mpol_geometry=mpol_geometry, ntor_geometry=ntor_geometry)
    wout = vmecpp.run(inp, max_threads=1).wout

    xm = np.asarray(wout.xm)
    xn = np.asarray(wout.xn)
    mnmax = len(xm)
    # Modes above the geometry cap: poloidal m >= cap or toroidal |n| > cap.
    above_cap = (xm >= mpol_geometry) | (np.abs(xn) // inp.nfp > ntor_geometry)
    assert above_cap.any()

    rmnc = _modes_first(wout.rmnc, mnmax)[above_cap]
    zmns = _modes_first(wout.zmns, mnmax)[above_cap]
    lmns = _modes_first(wout.lmns, mnmax)[above_cap]

    # Geometry above the cap is held at exactly zero.
    assert np.max(np.abs(rmnc)) == 0.0
    assert np.max(np.abs(zmns)) == 0.0
    # Lambda above the cap is resolved and carries non-trivial content.
    assert np.max(np.abs(lmns)) > 1e-10


def _cth_like(name: str, mpol: int = 5, ntor: int = 4) -> vmecpp.VmecInput:
    """The CTH-like boundary with its 5 x 4 modes, lambda with (mpol, ntor)."""
    base = vmecpp.VmecInput.from_file(TEST_DATA_DIR / f"{name}.json")
    base_mpol, base_ntor = int(base.mpol), int(base.ntor)
    update = {
        "mpol": mpol,
        "ntor": ntor,
        "mpol_geometry": base_mpol,
        "ntor_geometry": base_ntor,
        # Enough points to resolve the products of the metric and the field
        "ntheta": 40,
        "nzeta": 40,
        "ns_array": np.array([15], dtype=np.int64),
        "ftol_array": np.array([1e-12]),
        "niter_array": np.array([5000], dtype=np.int64),
    }
    for field in ("rbc", "zbs", "rbs", "zbc"):
        values = getattr(base, field)
        if values is not None:
            padding = ((0, mpol - base_mpol), (ntor - base_ntor, ntor - base_ntor))
            update[field] = np.pad(np.asarray(values), padding)
    for field in ("raxis_c", "zaxis_s", "raxis_s", "zaxis_c"):
        values = getattr(base, field)
        if values is not None:
            update[field] = np.pad(np.asarray(values), (0, ntor - base_ntor))
    return base.model_copy(update=update)


def _drift_of_solver_fields(fields: vmecpp.HalfGridFields, lasym: bool) -> float:
    """The same ratio from B_theta, B_zeta and sqrt(g) of the last force evaluation."""

    def surface(values):
        f = values.reshape(-1, fields.nzeta, fields.ntheta_eff)
        if lasym:
            return f
        # f(theta, zeta) = f(-theta, -zeta)
        mirror = np.roll(f[:, ::-1, ::-1], 1, axis=1)[:, :, 1:-1]
        return np.concatenate([f, mirror], axis=2)

    def derivative(f, axis, period):
        k = period * np.fft.fftfreq(f.shape[axis], 1.0 / f.shape[axis])
        shape = [1, 1, 1]
        shape[axis] = -1
        return np.fft.ifft(
            1j * k.reshape(shape) * np.fft.fft(f, axis=axis), axis=axis
        ).real

    # The measure starts at the third half-grid surface.
    g, b_t, b_z, bsup_t, bsup_z = (
        surface(getattr(fields, name))[2:]
        for name in ("gsqrt", "bsubu", "bsubv", "bsupu", "bsupv")
    )
    b = np.sqrt(b_t * bsup_t + b_z * bsup_z)
    current = derivative(b_z, 2, 1) - derivative(b_t, 1, fields.nfp)
    grad_b = (b_t * derivative(b, 1, fields.nfp) - b_z * derivative(b, 2, 1)) / b
    weight = 1.0 / (b**2 * np.abs(g))
    return float(np.sqrt(np.sum(weight * current**2) / np.sum(weight * grad_b**2)))


@pytest.mark.parametrize("name", ["cth_like_fixed_bdy", "cth_like_fixed_bdy_asym"])
def test_radial_current_matches_the_fields_of_the_solver(name):
    vmec_input = _cth_like(name)
    states = []
    wout = vmecpp.run(vmec_input, max_threads=1, iteration_callback=states.append).wout
    expected = _drift_of_solver_fields(states[-1].half_grid, vmec_input.lasym)
    np.testing.assert_allclose(radial_current_drift(wout), expected, rtol=1e-3)


def test_warning_of_a_radial_current_ends_with_more_lambda_modes(caplog):
    with caplog.at_level(logging.WARNING, logger="vmecpp"):
        coarse = vmecpp.run(_cth_like("cth_like_fixed_bdy"), max_threads=1).wout
    assert "radial current" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="vmecpp"):
        fine = vmecpp.run(_cth_like("cth_like_fixed_bdy", 8, 7), max_threads=1).wout
    assert "radial current" not in caplog.text
    assert radial_current_drift(fine) < 0.2 * radial_current_drift(coarse)


def test_axisymmetric_equilibrium_has_no_radial_current():
    vmec_input = vmecpp.VmecInput.from_file(TEST_DATA_DIR / "circular_tokamak.json")
    wout = vmecpp.run(vmec_input, max_threads=1).wout
    assert radial_current_drift(wout) < 1e-3
