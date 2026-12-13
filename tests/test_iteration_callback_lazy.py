# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Lazy materialization of the C++ ``SolverState`` handed to iteration callbacks.

The scalar fields and ``curr_h`` are always available, but ``geometry`` and
``half_grid`` are computed on first access. A state that the callback stores
for later must be frozen before the solver moves on; the hook detects that by
checking whether Python still owns the state object.
"""

import copy
import dataclasses
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import jax
import jax.core
import numpy as np
import pytest

import vmecpp
from vmecpp import _free_boundary, geometry
from vmecpp.cpp import _vmecpp  # type: ignore

REPO_ROOT = Path(__file__).parent.parent
TEST_DATA_DIR = REPO_ROOT / "src" / "vmecpp" / "cpp" / "vmecpp" / "test_data"
SOLOVEV = REPO_ROOT / "examples" / "data" / "solovev.json"
CTH_LIKE_FREE_BOUNDARY = TEST_DATA_DIR / "cth_like_free_bdy.json"

GEOMETRY_COEFFICIENT_NAMES = (
    "r_cc",
    "r_ss",
    "r_sc",
    "r_cs",
    "z_sc",
    "z_cs",
    "z_cc",
    "z_ss",
    "lambda_sc",
    "lambda_cs",
    "lambda_cc",
    "lambda_ss",
)
GEOMETRY_PROFILE_NAMES = ("toroidal_flux", "poloidal_flux")
HALF_GRID_MATRIX_NAMES = ("gsqrt", "bsupu", "bsupv", "bsubu", "bsubv")
HALF_GRID_VECTOR_NAMES = ("weight", "buco", "bvco", "iota", "phip", "vp")

SCALAR_FIELD_NAMES = (
    "iteration",
    "multigrid_step",
    "ns",
    "fsqr",
    "fsqz",
    "fsql",
    "ftol",
    "delt",
    "restart_reason",
    "jacobian_resets",
    "vacuum_pressure_active",
    "mhd_energy",
)


def _run(vmec_input, callback):
    return _vmecpp.run(
        vmec_input._to_cpp_vmecindata(),
        max_threads=1,
        verbose=_vmecpp.OutputMode.SILENT,
        iteration_callback=callback,
    )


def _eager_states(vmec_input, stop_after):
    """Independent eager reference solve: copy both payloads inside the callback."""
    states = []

    def callback(cpp_state):
        states.append(vmecpp.SolverState._from_cpp(cpp_state))
        return cpp_state.iteration < stop_after

    _run(vmec_input, callback)
    return states


def _stash_states(vmec_input, stop_after):
    """Run through the Python wrapper and stash the lazy states untouched."""
    states = []

    def callback(state):
        states.append(state)
        return state.iteration < stop_after

    vmecpp.run(vmec_input, max_threads=1, verbose=False, iteration_callback=callback)
    return states


def _geometry_arrays(geometry):
    coefficients = getattr(geometry, "coefficients", geometry)
    arrays = {
        name: np.array(getattr(coefficients, name), copy=True)
        for name in GEOMETRY_COEFFICIENT_NAMES
    }
    for name in GEOMETRY_PROFILE_NAMES:
        arrays[name] = np.array(getattr(geometry, name), copy=True)
    if hasattr(geometry, "nfp"):
        arrays["nfp"] = geometry.nfp
    return arrays


def _half_grid_arrays(fields):
    arrays = {
        name: np.array(getattr(fields, name), copy=True)
        for name in HALF_GRID_MATRIX_NAMES + HALF_GRID_VECTOR_NAMES
    }
    arrays["ntheta_even"] = fields.ntheta_even
    arrays["ntheta_eff"] = fields.ntheta_eff
    arrays["nzeta"] = fields.nzeta
    arrays["nfp"] = fields.nfp
    arrays["signgs"] = fields.signgs
    return arrays


def _assert_states_equal(actual, expected):
    for name in SCALAR_FIELD_NAMES:
        assert getattr(actual, name) == getattr(expected, name), name

    actual_geometry = _geometry_arrays(actual.geometry)
    expected_geometry = _geometry_arrays(expected.geometry)
    for name, value in actual_geometry.items():
        expected_value = expected_geometry[name]
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, expected_value, err_msg=name)
            assert value.dtype == expected_value.dtype, name
        else:
            assert value == expected_value, name

    actual_half_grid = _half_grid_arrays(actual.half_grid)
    expected_half_grid = _half_grid_arrays(expected.half_grid)
    for name, value in actual_half_grid.items():
        expected_value = expected_half_grid[name]
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, expected_value, err_msg=name)
            assert value.dtype == expected_value.dtype, name
        else:
            assert value == expected_value, name

    np.testing.assert_array_equal(actual.curr_h, expected.curr_h)


def test_scalar_only_callback_never_materializes_geometry_or_half_grid():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)
    seen = []

    def callback(state):
        seen.append((state.iteration, state.has_geometry, state.has_half_grid))
        return state.iteration < 4

    _run(vmec_input, callback)

    assert seen == [(iteration, False, False) for iteration in range(1, 5)]


def test_first_access_materializes_and_caches_the_payload():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)

    def callback(state):
        assert not state.has_geometry
        assert not state.has_half_grid

        geometry = state.geometry
        assert state.has_geometry
        assert not state.has_half_grid
        assert np.array_equal(
            np.asarray(geometry.coefficients.r_cc),
            np.asarray(state.geometry.coefficients.r_cc),
        )

        fields = state.half_grid
        assert state.has_half_grid
        assert np.array_equal(
            np.asarray(fields.gsqrt), np.asarray(state.half_grid.gsqrt)
        )
        return state.iteration < 3

    _run(vmec_input, callback)


def test_geometry_and_half_grid_are_frozen_when_the_callback_stashes_the_state():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)
    eager_states = _eager_states(vmec_input, stop_after=6)
    stashed = _stash_states(vmec_input, stop_after=6)

    assert len(stashed) == len(eager_states) == 6
    assert stashed[0] is not stashed[-1]
    # The callback did not touch the payload, so these flags can only be true
    # if the hook froze the state after the callback returned.
    assert all(state._cpp_state.has_geometry for state in stashed)
    assert all(state._cpp_state.has_half_grid for state in stashed)

    for state, eager in zip(stashed, eager_states, strict=True):
        _assert_states_equal(state, eager)

    # Each saved state is the snapshot of its own iteration, not a live view of
    # the final solver buffers.
    first = np.asarray(stashed[0].geometry.r_cc)
    last = np.asarray(stashed[-1].geometry.r_cc)
    assert not np.array_equal(first, last)


def test_a_stashed_state_survives_the_run_and_keeps_its_own_values():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)
    stashed = _stash_states(vmec_input, stop_after=2)

    assert len(stashed) == 2
    # The run has returned and the live Vmec buffers are gone; the frozen
    # payload must still be readable.
    assert stashed[0]._cpp_state.has_geometry
    assert stashed[0]._cpp_state.has_half_grid
    assert stashed[0].geometry.r_cc.size > 0
    assert stashed[0].half_grid.gsqrt.size > 0
    assert not np.array_equal(
        np.asarray(stashed[0].geometry.r_cc),
        np.asarray(stashed[1].geometry.r_cc),
    )


@pytest.mark.parametrize(
    ("field", "other", "owner", "method"),
    [
        ("geometry", "half_grid", geometry, "from_cpp"),
        ("half_grid", "geometry", vmecpp.HalfGridFields, "_from_cpp"),
    ],
)
def test_concurrent_first_access_shares_cached_payload(
    monkeypatch, field, other, owner, method
):
    state = _stash_states(vmecpp.VmecInput.from_file(SOLOVEV), stop_after=1)[0]
    getattr(state, other)
    convert = getattr(owner, method)
    barrier = Barrier(2)

    def overlapping_conversion(payload):
        barrier.wait(timeout=10)
        return convert(payload)

    monkeypatch.setattr(owner, method, overlapping_conversion)
    with ThreadPoolExecutor(max_workers=2) as readers:
        first = readers.submit(getattr, state, field)
        second = readers.submit(getattr, state, field)
        assert first.result() is second.result() is getattr(state, field)
    assert state._cpp_state is None


def test_materializing_both_payloads_releases_the_cpp_state():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)
    stashed = _stash_states(vmec_input, stop_after=1)
    state = stashed[0]

    assert state._cpp_state is not None
    assert state._cpp_state.has_geometry
    assert state._cpp_state.has_half_grid

    geometry = state.geometry
    assert state._cpp_state is not None
    assert state._cpp_state.has_geometry

    half_grid = state.half_grid
    assert state._cpp_state is None
    assert state.geometry is geometry
    assert state.half_grid is half_grid


def test_exception_after_stashing_states_preserves_them_and_propagates():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)
    stashed = []

    def callback(state):
        if state.iteration == 3:
            msg = "stop here"
            raise RuntimeError(msg)
        stashed.append(state)

    with pytest.raises(RuntimeError, match="stop here"):
        vmecpp.run(
            vmec_input, max_threads=1, verbose=False, iteration_callback=callback
        )

    assert [state.iteration for state in stashed] == [1, 2]
    for state in stashed:
        assert state._cpp_state.has_geometry
        assert state._cpp_state.has_half_grid
        assert state.geometry.r_cc.size > 0
        assert state.half_grid.gsqrt.size > 0
    assert not np.array_equal(
        np.asarray(stashed[0].geometry.r_cc),
        np.asarray(stashed[1].geometry.r_cc),
    )


def test_python_run_lazy_and_stashed_snapshots():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)
    scalar_seen = []

    def scalar_only(state):
        assert isinstance(state, vmecpp.SolverState)
        cpp_state = vars(state)["_cpp_state"]
        scalar_seen.append(
            (state.iteration, cpp_state.has_geometry, cpp_state.has_half_grid)
        )
        return state.iteration < 4

    vmecpp.run(vmec_input, max_threads=1, verbose=False, iteration_callback=scalar_only)
    assert scalar_seen == [(iteration, False, False) for iteration in range(1, 5)]

    stashed = _stash_states(vmec_input, stop_after=4)
    assert len(stashed) == 4
    assert all(state._cpp_state.has_geometry for state in stashed)
    assert all(state._cpp_state.has_half_grid for state in stashed)
    assert not np.array_equal(
        np.asarray(stashed[0].geometry.r_cc),
        np.asarray(stashed[-1].geometry.r_cc),
    )


@pytest.mark.parametrize("x64_enabled", [True, False])
def test_stashed_geometry_keeps_the_precision_of_the_callback(x64_enabled):
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)
    expected_dtype = np.float64 if x64_enabled else np.float32

    with vmecpp.enable_x64(x64_enabled):
        eager_states = _eager_states(vmec_input, stop_after=2)
        stashed = _stash_states(vmec_input, stop_after=2)

    with vmecpp.enable_x64(not x64_enabled):
        assert jax.config.jax_enable_x64 != x64_enabled
        assert len(stashed) == len(eager_states) == 2
        for state, eager in zip(stashed, eager_states, strict=True):
            assert eager.geometry.r_cc.dtype == expected_dtype
            assert state.geometry.r_cc.dtype == expected_dtype
            _assert_states_equal(state, eager)


def test_first_geometry_access_inside_jit_caches_concrete_arrays():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)

    with vmecpp.enable_x64(True):
        eager_states = _eager_states(vmec_input, stop_after=1)
        stashed = _stash_states(vmec_input, stop_after=1)

    state = stashed[0]
    assert "_geometry_cache" not in vars(state)
    assert state._cpp_state.has_geometry
    expected_sum = float(np.asarray(eager_states[0].geometry.r_cc).sum())

    with vmecpp.enable_x64(False):
        assert not jax.config.jax_enable_x64

        @jax.jit
        def r_cc_sum():
            return state.geometry.r_cc.sum()

        jitted_sum = r_cc_sum()
        np.testing.assert_allclose(float(jitted_sum), expected_sum, rtol=1e-5)

        # The first access happened inside the trace; the cached payload must
        # hold concrete arrays, not tracers that escape the jit call.
        assert not isinstance(state.geometry.r_cc, jax.core.Tracer)
        assert state.geometry.r_cc.dtype == np.float64
        concrete_sum = float(np.asarray(state.geometry.r_cc).sum())
        np.testing.assert_allclose(concrete_sum, expected_sum)

        second_sum = r_cc_sum()
        np.testing.assert_allclose(float(second_sum), concrete_sum, rtol=1e-5)


def test_stashed_state_supports_replace_copy_deepcopy_and_pickle():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)

    with vmecpp.enable_x64(True):
        eager_states = _eager_states(vmec_input, stop_after=2)
        stashed = _stash_states(vmec_input, stop_after=2)

    assert len(stashed) == len(eager_states) == 2
    for state, eager in zip(stashed, eager_states, strict=True):
        with vmecpp.enable_x64(False):
            replaced = dataclasses.replace(state, iteration=99)
            assert isinstance(replaced, vmecpp.SolverState)
            assert replaced.iteration == 99
            _assert_states_equal(replaced, dataclasses.replace(eager, iteration=99))

            copied = copy.copy(state)
            assert isinstance(copied, vmecpp.SolverState)
            assert copied.geometry.r_cc.dtype == np.float64
            _assert_states_equal(copied, eager)

            # Under x64=False, older JAX releases (< 0.7) downcast float64 arrays
            # to float32 inside copy.deepcopy and pickle.loads identically for both
            # lazy and eager states.
            deep_copied_f32 = copy.deepcopy(state)
            assert isinstance(deep_copied_f32, vmecpp.SolverState)
            _assert_states_equal(deep_copied_f32, copy.deepcopy(eager))

            unpickled_f32 = pickle.loads(pickle.dumps(state))
            assert isinstance(unpickled_f32, vmecpp.SolverState)
            _assert_states_equal(unpickled_f32, pickle.loads(pickle.dumps(eager)))

        with vmecpp.enable_x64(True):
            deep_copied_f64 = copy.deepcopy(state)
            assert isinstance(deep_copied_f64, vmecpp.SolverState)
            assert deep_copied_f64.geometry.r_cc.dtype == np.float64
            _assert_states_equal(deep_copied_f64, eager)

            unpickled_f64 = pickle.loads(pickle.dumps(state))
            assert isinstance(unpickled_f64, vmecpp.SolverState)
            assert unpickled_f64.geometry.r_cc.dtype == np.float64
            _assert_states_equal(unpickled_f64, eager)


def test_stashed_state_equality_matches_eager_for_copy_and_replace():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)

    with vmecpp.enable_x64(True):
        eager_states = _eager_states(vmec_input, stop_after=2)
        stashed = _stash_states(vmec_input, stop_after=2)

    with vmecpp.enable_x64(False):
        assert not jax.config.jax_enable_x64
        assert len(stashed) == len(eager_states) == 2

        for state, eager in zip(stashed, eager_states, strict=True):
            _assert_states_equal(state, eager)
            copied = copy.copy(state)
            replaced_same = dataclasses.replace(state)
            replaced_diff = dataclasses.replace(state, iteration=99)

            same_ref = state
            assert state == same_ref
            assert state == copied
            assert copied == state
            assert state == replaced_same
            assert replaced_same == state
            assert copied in [state, replaced_diff]
            assert state in [copied, replaced_diff]
            assert state != replaced_diff
            assert replaced_diff != state
            assert state != object()
            assert object() != state
            assert state.geometry.r_cc.dtype == np.float64
            assert copied.geometry.r_cc.dtype == np.float64


def test_lazy_free_boundary_scalar_only_and_payload_access_agree(tmp_path: Path):
    makegrid_params = vmecpp.MakegridParameters.from_file(
        TEST_DATA_DIR / "makegrid_parameters_cth_like.json"
    )
    makegrid_params.number_of_r_grid_points = 31
    makegrid_params.number_of_phi_grid_points = 36
    makegrid_params.number_of_z_grid_points = 20
    mgrid_path = tmp_path / "mgrid_cth_like.nc"
    _free_boundary.write_mgrid_file(
        TEST_DATA_DIR / "coils.cth_like", makegrid_params, mgrid_path
    )

    vmec_input = vmecpp.VmecInput.from_file(CTH_LIKE_FREE_BOUNDARY)
    vmec_input.mgrid_file = str(mgrid_path)
    scalar_seen = []

    def scalar_only(state):
        scalar_seen.append(state.iteration)
        return state.iteration < 3

    scalar_output = vmecpp.run(
        vmec_input, max_threads=1, verbose=False, iteration_callback=scalar_only
    )

    payload_seen = []

    def with_payload(state):
        payload_seen.append(
            (
                state.iteration,
                float(np.sum(state.geometry.r_cc)),
                float(np.sum(state.half_grid.gsqrt)),
            )
        )
        return state.iteration < 3

    payload_output = vmecpp.run(
        vmec_input, max_threads=1, verbose=False, iteration_callback=with_payload
    )

    assert [iteration for iteration, *_ in payload_seen] == scalar_seen
    for name in ("rmnc", "zmns", "lmns"):
        np.testing.assert_array_equal(
            np.asarray(getattr(scalar_output.wout, name)),
            np.asarray(getattr(payload_output.wout, name)),
            err_msg=name,
        )
    np.testing.assert_array_equal(scalar_output.wout.fsqr, payload_output.wout.fsqr)
