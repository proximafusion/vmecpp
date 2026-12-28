# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
# <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Gradients with respect to the power-series profile parameters and phiedge, against
central differences of re-solved equilibria."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vmecpp
from vmecpp import autodiff, autodiff_wout
from vmecpp.cpp import _vmecpp  # type: ignore

jax.config.update("jax_enable_x64", True)

requires_enzyme = pytest.mark.skipif(
    not _vmecpp.VMECPP_ENABLE_ENZYME, reason="needs the exact residual transpose"
)


def _cth_like(ncurr: int) -> vmecpp.VmecInput:
    source = vmecpp.VmecInput.from_file(
        Path(__file__).parents[1] / "examples" / "data" / "cth_like_fixed_bdy.json"
    )
    profile = {"ac": np.asarray([1.0, -1.0]), "pcurr_type": "power_series"}
    if ncurr == 0:
        profile = {"ai": np.asarray([0.35, 0.15]), "piota_type": "power_series"}
    return source.model_copy(
        update={
            "ncurr": ncurr,
            "pmass_type": "power_series",
            "am": np.asarray([1.0, -2.0, 1.0]),
            **profile,
            "ns_array": np.asarray([15]),
            "ftol_array": np.asarray([1.0e-16]),
            "niter_array": np.asarray([6000]),
        }
    )


@pytest.mark.parametrize("ncurr", [0, 1])
def test_half_grid_profiles_match_the_solver(ncurr: int) -> None:
    indata = _cth_like(ncurr)
    wout = vmecpp.run(indata, max_threads=1, verbose=False).wout
    mass, iota, current = autodiff_wout.half_grid_profiles(indata, wout.ns, {})
    # Device FMAs round the vanishing edge entry differently from the host.
    expected_mass = wout.mass[1:] * autodiff_wout.MU_0
    np.testing.assert_allclose(
        mass, expected_mass, rtol=1e-14, atol=1e-15 * np.abs(expected_mass).max()
    )
    if ncurr == 0:
        np.testing.assert_allclose(iota, wout.iotas[1:], rtol=1e-14)
    else:  # <B_u> meets the prescribed current through the chi' solve
        np.testing.assert_allclose(current, wout.buco[1:], rtol=1e-10)


def test_mass_profile_reads_missing_two_power_coefficients_as_zero() -> None:
    """AM = 1, 2, 0 arrives as [1, 2] through indata2json; the solver and mass_profile
    read the missing exponent as zero, a flat profile."""
    indata = _cth_like(1).model_copy(
        update={"pmass_type": "two_power", "am": np.asarray([1.0, 2.0])}
    )
    wout = vmecpp.run(indata, max_threads=1, verbose=False).wout
    s_half = (np.arange(wout.ns - 1) + 0.5) / (wout.ns - 1.0)
    mass = autodiff_wout.mass_profile(indata, s_half)
    np.testing.assert_allclose(mass, wout.mass[1:] * autodiff_wout.MU_0, rtol=1e-14)
    np.testing.assert_allclose(wout.mass[1:], wout.mass[1], rtol=1e-14)


def test_half_grid_profiles_keep_zero_current() -> None:
    indata = _cth_like(1).model_copy(update={"ac": np.zeros(1)})
    current = autodiff_wout.half_grid_profiles(indata, 15, {})[2]
    np.testing.assert_array_equal(current, np.zeros(14))


def _check_gradient(objective, parameters: dict) -> None:
    direction = {
        name: 1e-4 * (jnp.abs(value) + 1e-2 * jnp.max(jnp.abs(value)))
        for name, value in parameters.items()
    }
    gradient = jax.grad(objective)(parameters)
    directional = sum(float(jnp.sum(gradient[k] * direction[k])) for k in direction)
    plus, minus = (
        objective({k: v + sign * direction[k] for k, v in parameters.items()})
        for sign in (1.0, -1.0)
    )
    np.testing.assert_allclose(directional, 0.5 * float(plus - minus), rtol=1e-3)


@requires_enzyme
@pytest.mark.parametrize(
    ("ncurr", "name"),
    [
        (0, "am"),
        (0, "pres_scale"),
        (0, "ai"),
        (0, "phiedge"),
        (1, "am"),
        (1, "ac"),
        (1, "curtor"),
        (1, "phiedge"),
    ],
)
def test_solver_gradient(ncurr: int, name: str) -> None:
    indata = _cth_like(ncurr)
    solver = autodiff.make_solver(indata)
    boundary = jnp.stack([jnp.asarray(indata.rbc), jnp.asarray(indata.zbs)])

    def objective(parameters):
        geometry = solver(boundary, parameters)
        return jnp.sum(geometry.r_cc[7] ** 2) + 1e2 * geometry.poloidal_flux[-1]

    _check_gradient(objective, {name: jnp.asarray(getattr(indata, name), float)})


@requires_enzyme
@pytest.mark.parametrize("ncurr", [0, 1])
def test_run_gradient(ncurr: int) -> None:
    """Through vmecpp.run and the output stage, including the echoed coefficients."""
    indata = _cth_like(ncurr)
    names = ("am", "pres_scale", "ai") if ncurr == 0 else ("am", "ac", "curtor")
    names = (*names, "phiedge")

    def objective(parameters):
        wout = vmecpp.run(indata.model_copy(update=parameters), verbose=False).wout
        return wout.betatotal + wout.iotaf[-1] + 1e-3 * wout.am[0]

    parameters = {name: jnp.asarray(getattr(indata, name), float) for name in names}
    _check_gradient(objective, parameters)


@requires_enzyme
@pytest.mark.parametrize("ncurr", [0, 1])
def test_run_jvp_is_the_transpose_of_its_vjp(ncurr: int) -> None:
    """<J t, w> = <t, J^T w> through vmecpp.run along the profiles and phiedge."""
    indata = _cth_like(ncurr)
    names = ("am", "pres_scale", "ai") if ncurr == 0 else ("am", "ac", "curtor")
    names = (*names, "phiedge")

    def outputs(parameters):
        wout = vmecpp.run(indata.model_copy(update=parameters), verbose=False).wout
        return jnp.concatenate([wout.rmnc[:, -1], wout.iotaf, wout.bmnc[:, 3]])

    parameters = {name: jnp.asarray(getattr(indata, name), float) for name in names}
    rng = np.random.default_rng(6)
    direction = {
        name: jnp.asarray(
            rng.standard_normal(np.shape(value)) * 1e-2 * (1.0 + jnp.abs(value))
        )
        for name, value in parameters.items()
    }
    values, tangent = jax.jvp(outputs, (parameters,), (direction,))
    weights = rng.standard_normal(values.shape)
    gradient = jax.grad(lambda p: jnp.dot(outputs(p), weights))(parameters)
    reverse = sum(float(jnp.sum(gradient[k] * direction[k])) for k in names)

    assert abs(reverse) > 0.0
    np.testing.assert_allclose(float(jnp.dot(tangent, weights)), reverse, rtol=1e-9)


@requires_enzyme
@pytest.mark.parametrize("ncurr", [0, 1])
def test_profile_vjp_is_linear_and_independent_of_earlier_calls(ncurr: int) -> None:
    indata = _cth_like(ncurr)
    ns = int(np.asarray(indata.ns_array)[-1])
    boundary = np.stack([np.asarray(indata.rbc), np.asarray(indata.zbs)])
    model = autodiff._solve_model(indata._to_cpp_vmecindata(), boundary)
    model.evaluate(2, 2, True)
    rng = np.random.default_rng(1)
    force_bar = rng.standard_normal(np.asarray(model.get_state()).size)
    poloidal_flux_bar = rng.standard_normal(ns)
    zero_force, zero_flux = np.zeros_like(force_bar), np.zeros(ns)
    flux_only = np.stack(model.profile_vjp(zero_force, poloidal_flux_bar))
    force_only = np.stack(model.profile_vjp(force_bar, zero_flux))
    flux_again = np.stack(model.profile_vjp(zero_force, poloidal_flux_bar))
    both = np.stack(model.profile_vjp(force_bar, poloidal_flux_bar))

    scale = np.abs(force_only).max()
    np.testing.assert_allclose(flux_again, flux_only, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(both, flux_only + force_only, rtol=0, atol=1e-13 * scale)


@requires_enzyme
@pytest.mark.parametrize("ncurr", [0, 1])
def test_profile_jvp_is_the_transpose_of_profile_vjp(ncurr: int) -> None:
    indata = _cth_like(ncurr)
    ns = int(np.asarray(indata.ns_array)[-1])
    boundary = np.stack([np.asarray(indata.rbc), np.asarray(indata.zbs)])
    model = autodiff._solve_model(indata._to_cpp_vmecindata(), boundary)
    model.evaluate(2, 2, True)
    rng = np.random.default_rng(7)
    half_dot = rng.standard_normal((3, ns - 1))
    force_bar = rng.standard_normal(np.asarray(model.get_state()).size)
    poloidal_flux_bar = rng.standard_normal(ns)
    force_dot, poloidal_flux_dot = model.profile_jvp(*half_dot)
    half_bar = np.stack(model.profile_vjp(force_bar, poloidal_flux_bar))

    np.testing.assert_allclose(
        np.asarray(force_dot) @ force_bar
        + np.asarray(poloidal_flux_dot) @ poloidal_flux_bar,
        np.sum(half_dot * half_bar),
        rtol=1e-11,
    )
