# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Regression tests for the CUDA execution path.

These require a CUDA-enabled build (-DVMECPP_USE_CUDA=ON) and an NVIDIA GPU and are
skipped in other builds. The W7-X case carries the slow marker (pytest -m slow).

The references are the converged values of the CPU build (VMECPP_USE_CUDA off) of the
same commit, which the CUDA path reproduces iteration for iteration; the two agree on
them to 5e-10 relative or better. examples/cuda_cross_validation.py compares every
output field of the two builds.
"""

import ctypes
import ctypes.util
import inspect
import itertools
import threading
from pathlib import Path

import netCDF4
import numpy as np
import pytest

import vmecpp
from vmecpp.cpp import _vmecpp

REPO_ROOT = Path(__file__).parent.parent
TEST_DATA_DIR = REPO_ROOT / "src" / "vmecpp" / "cpp" / "vmecpp" / "test_data"
W7X_JSON = REPO_ROOT / "examples" / "data" / "w7x.json"

pytestmark = pytest.mark.skipif(
    not vmecpp.has_cuda(), reason="needs a build with VMECPP_USE_CUDA"
)

_REL = 1e-9

CMA = {
    "wb": 0.0011391226791305227,
    "raxis_cc0": 0.9994198576413145,
    "iota_axis": 0.570264288752222,
    "iota_edge": 0.6218448872334087,
    "rbtor": 0.47722561589354373,
}
CMA_SCALED = {
    "wb": 0.001116786940324043,
    "raxis_cc0": 1.0194082547955607,
    "iota_axis": 0.5702642887440372,
    "iota_edge": 0.6218448872372695,
    "rbtor": 0.46786825087607187,
}
CTH_LIKE = {
    "wb": 0.0012834668943108437,
    "raxis_cc0": 0.7841884662485746,
    "iota_axis": 1.2427503576420111,
    "iota_edge": 0.8342641484308997,
    "rbtor": -0.4514075779540231,
    "rbtor0": -0.4613299766938168,
    "ctor": 43229.12865555726,
}
CTH_LIKE_ITERATIONS = 119
CTH_LIKE_FSQT = (0.06042998432095694, 0.038753752806344216, 0.06251715684555496)
# cth_like_fixed_bdy with the enclosed current set to zero from the first iteration
CTH_LIKE_ZERO_CURRENT = {
    "wb": 0.0012705664179153695,
    "raxis_cc0": 0.7855978015543246,
    "iota_axis": 0.2964248061428383,
    "iota_edge": 0.3553193105083082,
    "rbtor": -0.45662957807029814,
}
CTH_LIKE_ZERO_CURRENT_ITERATIONS = 150
# Free-boundary references: the boundary moves, so volume and aspect test the solve.
CTH_LIKE_FREE = {
    "wb": 0.0012836097947278118,
    "raxis_cc0": 0.7733435267559574,
    "iota_axis": 1.268875070375017,
    "iota_edge": 0.8647732835171063,
    "rbtor": -0.4512378687939369,
    "volume": 0.30699955901604764,
    "aspect": 5.433235647499388,
}
CTH_LIKE_FREE_MULTIGRID = {
    "wb": 0.0012835926977494533,
    "raxis_cc0": 0.7732644733375889,
    "iota_axis": 1.2633120945724712,
    "iota_edge": 0.8689184909236729,
    "rbtor": -0.45121530315038383,
    "volume": 0.30742366146221045,
    "aspect": 5.433271633356901,
}
# cth_like_free_bdy with a power-series pressure of 0.4 * pres_scale at the boundary
CTH_LIKE_FREE_EDGE_PRESSURE = {
    "wb": 0.00128341489092162,
    "raxis_cc0": 0.7737541809278498,
    "iota_axis": 1.269817104021305,
    "iota_edge": 0.8693948753997387,
    "rbtor": -0.45093384459298125,
    "volume": 0.3078326457605672,
    "aspect": 5.43337194261094,
}
W7X = {
    "wb": 1.858625986732257,
    "raxis_cc0": 5.644890855046078,
    "iota_axis": 0.8763391713648294,
    "iota_edge": 0.9513373357979356,
    "rbtor": -13.684233710613205,
}
W7X_ITERATIONS = 2788

SOLOVEV = {
    "wb": 0.0645507521742048,
    "raxis_cc0": 3.989401072835298,
    "b0": 0.20333105580548258,
    "rbtor": 0.7230383356305398,
}
SOLOVEV_PRESSURE = {
    "raxis_cc0": 3.9894012650815647,
    "b0": 0.2033310263187132,
}
CIRCULAR_TOKAMAK = {
    "wb": 172.39494071067708,
    "raxis_cc0": 6.132188475454839,
    "b0": 5.241673569885228,
    "rbtor": 31.330680063374572,
}

_INTERIOR_FIELDS = (
    "rmnc",
    "zmns",
    "lmns",
    "iotaf",
    "bmnc",
    "gmnc",
    "bsupumnc",
    "bsupvmnc",
    "wb",
    "rbtor",
)


def _load_cudart():
    candidates = [
        "libcudart.so.12",
        "libcudart.so",
        ctypes.util.find_library("cudart"),
        "cudart64_12.dll",
        None,
    ]
    for name in candidates:
        if name is False:
            continue
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        if hasattr(lib, "cudaMemGetInfo") and hasattr(lib, "cudaGetDevice"):
            return lib
    return None


def _cuda_free_bytes(cudart) -> int:
    free_b = ctypes.c_size_t(0)
    total_b = ctypes.c_size_t(0)
    rc = cudart.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
    assert rc == 0, f"cudaMemGetInfo returned {rc}"
    return int(free_b.value)


def _quantities(wout) -> dict[str, float]:
    return {
        "wb": wout.wb,
        "raxis_cc0": wout.raxis_cc[0],
        "iota_axis": wout.iotaf[0],
        "iota_edge": wout.iotaf[-1],
        "rbtor": wout.rbtor,
        "rbtor0": wout.rbtor0,
        "ctor": wout.ctor,
        "b0": wout.b0,
        "volume": wout.volume,
        "aspect": wout.aspect,
    }


def _assert_reference(wout, reference: dict[str, float], rel: float = _REL) -> None:
    actual = _quantities(wout)
    for name, value in reference.items():
        assert actual[name] == pytest.approx(value, rel=rel), name


def _assert_bit_identical(actual, expected) -> None:
    for name in _INTERIOR_FIELDS:
        np.testing.assert_array_equal(
            np.asarray(getattr(actual, name)),
            np.asarray(getattr(expected, name)),
            err_msg=name,
        )


def _free_boundary_input(name: str = "cth_like_free_bdy"):
    vi = vmecpp.VmecInput.from_file(TEST_DATA_DIR / f"{name}.json")
    vi.mgrid_file = str(TEST_DATA_DIR / "mgrid_cth_like.nc")
    return vi


@pytest.fixture
def cma_input():
    return vmecpp.VmecInput.from_file(TEST_DATA_DIR / "cma.json")


@pytest.fixture
def cth_like_input():
    return vmecpp.VmecInput.from_file(TEST_DATA_DIR / "cth_like_fixed_bdy.json")


@pytest.fixture
def free_boundary_input():
    return _free_boundary_input()


@pytest.fixture
def solovev_input():
    return vmecpp.VmecInput.from_file(TEST_DATA_DIR / "solovev.json")


@pytest.fixture
def circular_tokamak_input():
    return vmecpp.VmecInput.from_file(TEST_DATA_DIR / "circular_tokamak.json")


@pytest.fixture
def w7x_input():
    return vmecpp.VmecInput.from_file(W7X_JSON)


@pytest.fixture
def distinct_pair(cma_input):
    scaled = cma_input.model_copy(deep=True)
    scaled.rbc = scaled.rbc * 1.02
    scaled.zbs = scaled.zbs * 1.02
    return [cma_input._to_cpp_vmecindata(), scaled._to_cpp_vmecindata()]


def _assert_same_equilibrium(actual, expected, rel: float) -> None:
    for name in ("rmnc", "zmns"):
        reference = np.asarray(getattr(expected, name))
        np.testing.assert_allclose(
            np.asarray(getattr(actual, name)),
            reference,
            rtol=0.0,
            atol=rel * np.max(np.abs(reference)),
            err_msg=name,
        )


def test_single_cma_canonical(cma_input):
    out = vmecpp.run(cma_input, max_threads=1, verbose=False)
    _assert_reference(out.wout, CMA)


def test_three_dimensional_trajectory_follows_the_cpu(cth_like_input):
    out = vmecpp.run(cth_like_input, max_threads=1, verbose=False)
    assert out.wout.itfsq == CTH_LIKE_ITERATIONS
    np.testing.assert_allclose(
        np.asarray(out.wout.fsqt)[1:4], CTH_LIKE_FSQT, rtol=1e-10
    )
    _assert_reference(out.wout, CTH_LIKE)


def test_toroidal_current_scalars_are_reported(cth_like_input):
    wout = vmecpp.run(cth_like_input, max_threads=1, verbose=False).wout
    for name in ("rbtor", "rbtor0", "ctor"):
        assert getattr(wout, name) == pytest.approx(CTH_LIKE[name], rel=_REL), name


def test_iteration_callback_receives_the_current_state(cth_like_input):
    geometries = []

    def record(state):
        geometries.append(np.asarray(state.geometry.r_cc).copy())

    with_callback = vmecpp.run(
        cth_like_input, max_threads=1, verbose=False, iteration_callback=record
    )
    for earlier, later in itertools.pairwise(geometries[:6]):
        assert np.any(earlier != later)
    without = vmecpp.run(cth_like_input, max_threads=1, verbose=False)
    _assert_bit_identical(with_callback.wout, without.wout)


def test_iteration_callback_current_reaches_the_device(cth_like_input):
    def zero_current(state):
        state.curr_h[:] = 0.0

    wout = vmecpp.run(
        cth_like_input, max_threads=1, verbose=False, iteration_callback=zero_current
    ).wout
    assert wout.itfsq == CTH_LIKE_ZERO_CURRENT_ITERATIONS
    assert abs(wout.ctor) < 1e-6 * abs(CTH_LIKE["ctor"])
    _assert_reference(wout, CTH_LIKE_ZERO_CURRENT)


def test_hot_restart_takes_its_own_state(solovev_input):
    base = vmecpp.run(solovev_input, max_threads=1, verbose=False)
    rescaled = vmecpp.rescale(base, b_scale=1.5, r_scale=2.0, scale_pressure=True)
    np.testing.assert_allclose(
        np.asarray(rescaled.wout.rmnc), 2.0 * np.asarray(base.wout.rmnc), rtol=1e-12
    )


def test_geometry_cap_freezes_the_capped_modes(cma_input):
    vi = cma_input.model_copy(
        update={
            "mpol_geometry": 3,
            "ntor_geometry": 4,
            "ns_array": np.array([25]),
            "ftol_array": np.array([1e-12]),
            "niter_array": np.array([80]),
            "return_outputs_even_if_not_converged": True,
        }
    )
    wout = vmecpp.run(vi, max_threads=1, verbose=False).wout
    xm, xn = np.asarray(wout.xm), np.asarray(wout.xn)
    above = (xm >= 3) | (np.abs(xn) // vi.nfp > 4)
    assert np.max(np.abs(np.asarray(wout.rmnc)[above])) == 0.0
    assert np.max(np.abs(np.asarray(wout.zmns)[above])) == 0.0
    assert np.max(np.abs(np.asarray(wout.lmns)[above])) > 1e-10


def test_repeated_run_bit_identical(cma_input):
    first = vmecpp.run(cma_input, max_threads=1, verbose=False)
    second = vmecpp.run(cma_input, max_threads=1, verbose=False)
    _assert_bit_identical(second.wout, first.wout)


def test_scope_guards_and_memory_preflight(cma_input, solovev_input):
    vi = cma_input

    vi_theta = vi.model_copy(deep=True)
    vi_theta.ntheta = 600  # nThetaReduced = ntheta/2 + 1 = 301 > 256 device cap
    with pytest.raises(Exception, match="nThetaReduced"):
        vmecpp.run(vi_theta, max_threads=1, verbose=False)

    vi_ns = vi.model_copy(deep=True)
    vi_ns.ns_array = np.array([100000])
    vi_ns.ftol_array = np.array([1e-6])
    vi_ns.niter_array = np.array([10])
    with pytest.raises(Exception, match="radial resolution"):
        vmecpp.run(vi_ns, max_threads=1, verbose=False)

    vi_big = vi.model_copy(
        update={
            "ntheta": 200,
            "nzeta": 100,
            "ns_array": np.array([5]),
            "ftol_array": np.array([1e-6]),
            "niter_array": np.array([10]),
        }
    )
    with pytest.raises(RuntimeError, match="free memory"):
        _vmecpp.run_batched_gpu(
            [vi_big._to_cpp_vmecindata()] * 13000,
            verbose=_vmecpp.OutputMode.SILENT,
        )

    vi_wide = solovev_input.model_copy(
        update={
            "ns_array": np.array([1101]),
            "ftol_array": np.array([1e-12]),
            "niter_array": np.array([10]),
        }
    )
    with pytest.raises(RuntimeError, match="holds at most 59 configurations"):
        vmecpp.run_batch([vi_wide] * 60)

    out = vmecpp.run(vi, max_threads=1, verbose=False)
    _assert_reference(out.wout, CMA)


def test_broadcast_returns_single_output(cma_input):
    outs = _vmecpp.run_batched_gpu(
        [cma_input._to_cpp_vmecindata()] * 4,
        verbose=_vmecpp.OutputMode.SILENT,
    )
    assert len(outs) == 1
    _assert_reference(vmecpp.VmecWOut._from_cpp_wout(outs[0].wout), CMA)


def test_two_call_distinct_identical(distinct_pair):
    outs1, sp1 = _vmecpp.run_batched_gpu(
        distinct_pair,
        verbose=_vmecpp.OutputMode.SILENT,
        return_spectra=True,
        distinct=True,
    )
    outs2, sp2 = _vmecpp.run_batched_gpu(
        distinct_pair,
        verbose=_vmecpp.OutputMode.SILENT,
        return_spectra=True,
        distinct=True,
    )
    assert len(outs1) == 2
    first = [vmecpp.VmecWOut._from_cpp_wout(o.wout) for o in outs1]
    second = [vmecpp.VmecWOut._from_cpp_wout(o.wout) for o in outs2]
    _assert_reference(first[0], CMA)
    _assert_reference(first[1], CMA_SCALED)
    assert np.array_equal(sp1, sp2)
    for actual, expected in zip(second, first, strict=True):
        _assert_bit_identical(actual, expected)


def test_run_batch_distinct_api(cma_input):
    assert "max_threads" not in inspect.signature(vmecpp.run_batch).parameters
    vi = cma_input
    vi2 = vi.model_copy(deep=True)
    vi2.rbc = vi2.rbc * 1.02
    vi2.zbs = vi2.zbs * 1.02
    outs = vmecpp.run_batch([vi, vi2])
    assert len(outs) == 2
    _assert_reference(outs[0].wout, CMA)
    _assert_reference(outs[1].wout, CMA_SCALED)

    single = vmecpp.run_batch([vi], distinct=False)
    assert len(single) == 1
    _assert_reference(single[0].wout, CMA)


def test_distinct_batch_raises_for_an_unconverged_configuration(cma_input):
    vi = cma_input
    vi2 = vi.model_copy(deep=True)
    vi2.rbc[1, vi.ntor] *= 1.05
    vi2.zbs[1, vi.ntor] *= 1.05
    singles = [vmecpp.run(v, max_threads=1, verbose=False) for v in (vi, vi2)]
    counts = [single.wout.niter for single in singles]
    fast = min(counts)
    assert fast < max(counts)
    niter_array = np.array(vi.niter_array)
    niter_array[-1] = fast - 1
    short = [v.model_copy(update={"niter_array": niter_array}) for v in (vi, vi2)]
    with pytest.raises(RuntimeError, match="did not converge"):
        vmecpp.run_batch(short)
    best_effort = vmecpp.run_batch(
        [
            v.model_copy(update={"return_outputs_even_if_not_converged": True})
            for v in short
        ],
    )
    assert [out.wout.niter for out in best_effort] == [fast, fast]
    slow = best_effort[counts.index(max(counts))].wout
    assert max(slow.fsqr, slow.fsqz, slow.fsql) > slow.ftolv


def test_distinct_batch_outputs_carry_their_own_traces(cma_input):
    vi = cma_input
    vi2 = vi.model_copy(deep=True)
    vi2.rbc[1, vi.ntor] *= 1.05
    vi2.zbs[1, vi.ntor] *= 1.05
    singles = [vmecpp.run(v, max_threads=1, verbose=False) for v in (vi, vi2)]
    outs = vmecpp.run_batch([vi, vi2])
    for out, single in zip(outs, singles, strict=True):
        assert out.wout.itfsq == len(out.wout.restart_reason_timetrace) > 1
        assert out.wout.fsqt[0] == pytest.approx(single.wout.fsqt[0], rel=1e-10)
    assert outs[0].wout.fsqt[0] != pytest.approx(outs[1].wout.fsqt[0], rel=1e-3)
    assert outs[0].wout.niter != outs[1].wout.niter


def test_distinct_batch_outputs_follow_their_single_runs(cma_input):
    vi = cma_input
    inputs = [vi, vi.model_copy(deep=True)]
    inputs[1].rbc[1, vi.ntor] *= 1.05
    inputs[1].zbs[1, vi.ntor] *= 1.05
    outs = vmecpp.run_batch(inputs)
    restarts = [np.asarray(out.wout.restart_reason_timetrace) for out in outs]
    assert restarts[0][0] != restarts[1][0]
    for inp, out, reasons in zip(inputs, outs, restarts, strict=True):
        single = vmecpp.run(inp, max_threads=1, verbose=False).wout
        assert out.wout.niter == single.niter
        np.testing.assert_array_equal(
            reasons, np.asarray(single.restart_reason_timetrace)
        )
        _assert_same_equilibrium(out.wout, single, rel=1e-10)


def test_distinct_batch_traces_follow_their_single_runs(cth_like_input):
    vi = cth_like_input
    inputs = [
        vi.model_copy(update={"rbc": vi.rbc * f, "zbs": vi.zbs * f})
        for f in (1.0, 1.0 + 0.02 / 6, 1.0 + 0.04 / 6)
    ]
    outs = vmecpp.run_batch(inputs)
    assert len({out.wout.niter for out in outs}) == 3
    for inp, out in zip(inputs, outs, strict=True):
        single = vmecpp.run(inp, max_threads=1, verbose=False)
        assert out.wout.niter == single.wout.niter
        np.testing.assert_allclose(
            np.asarray(out.wout.fsqt), np.asarray(single.wout.fsqt), rtol=1e-9
        )
        _assert_same_equilibrium(out.wout, single.wout, rel=1e-12)


def test_distinct_batch_differing_phiedge_and_profiles_match_singles(cth_like_input):
    a = cth_like_input
    b = a.model_copy(
        update={
            "phiedge": a.phiedge * 1.15,
            "pres_scale": a.pres_scale * 1.25,
            "curtor": a.curtor * 0.85,
        }
    )
    singles = [vmecpp.run(inp, max_threads=1, verbose=False) for inp in (a, b)]
    outs = vmecpp.run_batch([a, b])
    for out, single in zip(outs, singles, strict=True):
        assert out.wout.niter == single.wout.niter
        for scalar in ("wb", "betatotal", "rbtor", "rbtor0", "ctor", "b0"):
            assert getattr(out.wout, scalar) == pytest.approx(
                getattr(single.wout, scalar), rel=1e-10
            ), scalar
        for profile in ("phipf", "presf", "iotaf", "jcurv", "jcuru", "specw"):
            reference = np.asarray(getattr(single.wout, profile))
            np.testing.assert_allclose(
                np.asarray(getattr(out.wout, profile)),
                reference,
                rtol=1e-9,
                atol=1e-9 * max(float(np.max(np.abs(reference))), 1e-12),
                err_msg=profile,
            )
        _assert_same_equilibrium(out.wout, single.wout, rel=1e-11)


def test_mixed_configuration_counts_one_process(cma_input, distinct_pair):
    outs = _vmecpp.run_batched_gpu(
        distinct_pair,
        verbose=_vmecpp.OutputMode.SILENT,
        distinct=True,
    )
    _assert_reference(vmecpp.VmecWOut._from_cpp_wout(outs[1].wout), CMA_SCALED)

    outs = _vmecpp.run_batched_gpu(
        [cma_input._to_cpp_vmecindata()] * 4,
        verbose=_vmecpp.OutputMode.SILENT,
    )
    assert len(outs) == 1
    _assert_reference(vmecpp.VmecWOut._from_cpp_wout(outs[0].wout), CMA)

    outs = _vmecpp.run_batched_gpu(
        distinct_pair,
        verbose=_vmecpp.OutputMode.SILENT,
        distinct=True,
    )
    _assert_reference(vmecpp.VmecWOut._from_cpp_wout(outs[0].wout), CMA)
    _assert_reference(vmecpp.VmecWOut._from_cpp_wout(outs[1].wout), CMA_SCALED)

    out = vmecpp.run(cma_input, max_threads=1, verbose=False)
    _assert_reference(out.wout, CMA)


def test_free_boundary_multigrid_stage_transition():
    out = vmecpp.run(
        _free_boundary_input("cth_like_free_bdy_multigrid"),
        max_threads=1,
        verbose=False,
    )
    _assert_reference(out.wout, CTH_LIKE_FREE_MULTIGRID)
    assert float(np.asarray(out.wout.lcfs_force)[-1]) > 0.0


def test_free_boundary_cth_like(free_boundary_input):
    out = vmecpp.run(free_boundary_input, max_threads=1, verbose=False)
    _assert_reference(out.wout, CTH_LIKE_FREE)
    assert float(np.asarray(out.wout.lcfs_force)[-1]) > 0.0


def test_free_boundary_with_edge_pressure(free_boundary_input):
    vi = free_boundary_input
    vi.pmass_type = "power_series"
    vi.am = np.array([1.0, -0.6])
    out = vmecpp.run(vi, max_threads=1, verbose=False)
    _assert_reference(out.wout, CTH_LIKE_FREE_EDGE_PRESSURE)


def test_free_boundary_wout_fields_match_reference(free_boundary_input):
    vi = free_boundary_input
    vi.backup_evaluated_state = False
    out = vmecpp.run(vi, max_threads=1, verbose=False)
    ref = netCDF4.Dataset(TEST_DATA_DIR / "wout_cth_like_free_bdy.nc")

    fields = [
        ("volume_p", "volume"),
        ("aspect", "aspect"),
        ("wb", "wb"),
        ("b0", "b0"),
        ("betatotal", "betatotal"),
        ("rbtor", "rbtor"),
        ("iotaf", "iotaf"),
        ("presf", "presf"),
        ("phipf", "phipf"),
        ("jcuru", "jcuru"),
        ("jcurv", "jcurv"),
        ("q_factor", "q_factor"),
        ("specw", "specw"),
    ]
    compared = 0
    for nc_name, attr in fields:
        if nc_name not in ref.variables or not hasattr(out.wout, attr):
            continue
        expected = np.asarray(ref[nc_name][...], dtype=float)
        actual = np.asarray(getattr(out.wout, attr), dtype=float)
        assert expected.shape == actual.shape, (nc_name, expected.shape, actual.shape)
        np.testing.assert_allclose(
            actual, expected, rtol=1e-6, atol=1e-7, err_msg=nc_name
        )
        compared += 1
    assert compared >= 8, f"only {compared} fields compared"


def test_fixed_then_free_boundary_one_process(cma_input, free_boundary_input):
    vmecpp.run(cma_input, max_threads=1, verbose=False)
    out = vmecpp.run(free_boundary_input, max_threads=1, verbose=False)
    _assert_reference(out.wout, CTH_LIKE_FREE)


def test_free_boundary_broadcast_matches_single(free_boundary_input):
    vi = free_boundary_input
    single = vmecpp.run(vi, max_threads=1, verbose=False)
    outs = _vmecpp.run_batched_gpu(
        [vi._to_cpp_vmecindata()] * 2,
        verbose=_vmecpp.OutputMode.SILENT,
    )
    assert len(outs) == 1
    assert outs[0].wout.volume == pytest.approx(single.wout.volume, rel=1e-10)
    assert outs[0].wout.wb == pytest.approx(single.wout.wb, rel=1e-10)


def test_free_boundary_distinct_preserves_vacuum_wout_fields(free_boundary_input):
    a = free_boundary_input
    b = a.model_copy(deep=True)
    b.rbc = b.rbc * 1.005
    b.zbs = b.zbs * 1.005
    outs = vmecpp.run_batch([a, b])
    assert len(outs) == 2
    assert outs[0].wout.volume == pytest.approx(CTH_LIKE_FREE["volume"], rel=5e-4)
    assert outs[1].wout.volume > outs[0].wout.volume
    for out in outs:
        assert out.wout.potvac is not None
        assert np.max(np.abs(np.asarray(out.wout.potvac))) > 0.0
        assert out.wout.xmpot is not None
        assert 2 * len(out.wout.xmpot) == len(out.wout.potvac)
        assert abs(out.threed1_betas.rbtor) > 0.0
        assert float(np.asarray(out.wout.lcfs_force)[-1]) > 0.0
    assert not np.allclose(
        np.asarray(outs[0].wout.potvac),
        np.asarray(outs[1].wout.potvac),
        rtol=1e-6,
    )


def test_hot_restart_reproduces_converged_state(cma_input):
    vi = cma_input
    vi.ns_array = vi.ns_array[-1:]
    vi.ftol_array = vi.ftol_array[-1:]
    vi.niter_array = vi.niter_array[-1:]
    cold = vmecpp.run(vi, max_threads=1, verbose=False)
    hot = vmecpp.run(vi, max_threads=1, verbose=False, restart_from=cold)
    assert hot.wout.itfsq == 0
    for name in _INTERIOR_FIELDS:
        expected = np.asarray(getattr(cold.wout, name))
        np.testing.assert_allclose(
            np.asarray(getattr(hot.wout, name)),
            expected,
            rtol=0.0,
            atol=1e-12 * np.max(np.abs(expected)),
            err_msg=name,
        )


@pytest.mark.slow
def test_w7x_distinct_batch_converges(w7x_input):
    vi = w7x_input
    inputs = [
        vi.model_copy(update={"rbc": vi.rbc * f, "zbs": vi.zbs * f})
        for f in (1.0, 1.0 + 0.01 / 3, 1.0 + 0.02 / 3)
    ]
    outs = vmecpp.run_batch(inputs)
    for inp, out in zip(inputs, outs, strict=True):
        assert max(out.wout.fsqr, out.wout.fsqz, out.wout.fsql) <= out.wout.ftolv
        single = vmecpp.run(inp, max_threads=1, verbose=False).wout
        assert out.wout.niter == single.niter
        _assert_same_equilibrium(out.wout, single, rel=1e-8)


@pytest.mark.slow
def test_w7x_bad_jacobian_recovery_converges(w7x_input):
    out = vmecpp.run(w7x_input, max_threads=1, verbose=False)
    assert out.wout.itfsq == W7X_ITERATIONS
    _assert_reference(out.wout, W7X)


def test_ntor0_solovev_canonical(solovev_input):
    out = vmecpp.run(solovev_input, max_threads=1, verbose=False)
    _assert_reference(out.wout, SOLOVEV)


def test_ntor0_circular_tokamak_canonical(circular_tokamak_input):
    out = vmecpp.run(circular_tokamak_input, max_threads=1, verbose=False)
    _assert_reference(out.wout, CIRCULAR_TOKAMAK)


def test_ntor0_repeated_run_bit_identical(solovev_input):
    first = vmecpp.run(solovev_input, max_threads=1, verbose=False)
    second = vmecpp.run(solovev_input, max_threads=1, verbose=False)
    _assert_bit_identical(second.wout, first.wout)


def test_ntor0_distinct_batch(solovev_input):
    vi = solovev_input
    vi2 = vi.model_copy(deep=True)
    vi2.pres_scale = vi2.pres_scale * 1.05
    outs = _vmecpp.run_batched_gpu(
        [vi._to_cpp_vmecindata(), vi2._to_cpp_vmecindata()],
        verbose=_vmecpp.OutputMode.SILENT,
        distinct=True,
    )
    assert len(outs) == 2
    _assert_reference(vmecpp.VmecWOut._from_cpp_wout(outs[0].wout), SOLOVEV)
    _assert_reference(vmecpp.VmecWOut._from_cpp_wout(outs[1].wout), SOLOVEV_PRESSURE)


def test_ntor0_broadcast_returns_single_output(solovev_input):
    outs = _vmecpp.run_batched_gpu(
        [solovev_input._to_cpp_vmecindata()] * 3,
        verbose=_vmecpp.OutputMode.SILENT,
    )
    assert len(outs) == 1
    _assert_reference(vmecpp.VmecWOut._from_cpp_wout(outs[0].wout), SOLOVEV)


def test_run_batch_releases_vram_on_return(cma_input):
    cudart = _load_cudart()
    if cudart is None:
        pytest.skip("libcudart not addressable via ctypes")

    # Warm up CUDA context once and clear single-run workspace to get baseline.
    vmecpp.run(cma_input, max_threads=1, verbose=False)
    _vmecpp._release_cuda_workspace()
    free_baseline = _cuda_free_bytes(cudart)

    wide = cma_input.model_copy(
        update={
            "ntheta": 96,
            "nzeta": 64,
            "ns_array": np.array([151]),
            "ftol_array": np.array([1e-10]),
            "niter_array": np.array([10]),
            "return_outputs_even_if_not_converged": True,
        }
    )
    outs = vmecpp.run_batch([wide] * 8, distinct=False)
    assert len(outs) == 1
    free_after_batch = _cuda_free_bytes(cudart)
    assert free_baseline - free_after_batch < 16 * 1024 * 1024


def test_concurrent_threads_bit_identical_and_reclaim_vram(cma_input, cth_like_input):
    ref_cma = vmecpp.run(cma_input, max_threads=1, verbose=False).wout
    ref_cth = vmecpp.run(cth_like_input, max_threads=1, verbose=False).wout
    _vmecpp._release_cuda_workspace()

    cudart = _load_cudart()
    free_before = _cuda_free_bytes(cudart) if cudart is not None else None

    # Use a wider grid on two of the worker threads so leaked thread_local
    # workspaces would retain tens of megabytes of device memory.
    wide_cth = cth_like_input.model_copy(
        update={
            "ntheta": 128,
            "nzeta": 64,
            "ns_array": np.array([151]),
            "ftol_array": np.array([1e-10]),
            "niter_array": np.array([25]),
            "return_outputs_even_if_not_converged": True,
        }
    )
    ref_wide = vmecpp.run(wide_cth, max_threads=1, verbose=False).wout
    _vmecpp._release_cuda_workspace()
    inputs = [cma_input, cth_like_input, wide_cth, wide_cth]
    refs = [ref_cma, ref_cth, ref_wide, ref_wide]

    def run_wave() -> list:
        results = [None] * len(inputs)
        errors: list[BaseException] = []
        barrier = threading.Barrier(len(inputs))

        def worker(slot: int) -> None:
            try:
                barrier.wait(timeout=30.0)
                results[slot] = vmecpp.run(
                    inputs[slot].model_copy(deep=True), max_threads=1, verbose=False
                ).wout
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(i,)) for i in range(len(inputs))
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        for actual, expected in zip(results, refs, strict=True):
            assert actual is not None
            _assert_bit_identical(actual, expected)
        return results

    run_wave()
    if cudart is not None:
        cudart.cudaDeviceSynchronize()
        free_before = _cuda_free_bytes(cudart)
    run_wave()
    if cudart is not None and free_before is not None:
        cudart.cudaDeviceSynchronize()
        free_after = _cuda_free_bytes(cudart)
        # Exiting worker threads destroy their CudaToroidalState instances; once
        # the driver's multi-stream pool is warmed, a second wave of 4 exiting
        # threads must not grow device memory usage.
        assert free_before - free_after < 16 * 1024 * 1024


def test_active_cuda_device_preserved(cma_input):
    cudart = _load_cudart()
    if cudart is None:
        pytest.skip("libcudart not addressable via ctypes")

    dev_before = ctypes.c_int(-1)
    assert cudart.cudaGetDevice(ctypes.byref(dev_before)) == 0
    out = vmecpp.run(cma_input, max_threads=1, verbose=False)
    _assert_reference(out.wout, CMA)
    dev_after = ctypes.c_int(-1)
    assert cudart.cudaGetDevice(ctypes.byref(dev_after)) == 0
    assert dev_after.value == dev_before.value

    count = ctypes.c_int(0)
    if cudart.cudaGetDeviceCount(ctypes.byref(count)) == 0 and count.value > 1:
        holder: list[int] = []
        errors: list[BaseException] = []

        def on_device_one() -> None:
            try:
                assert cudart.cudaSetDevice(1) == 0
                res = vmecpp.run(cma_input, max_threads=1, verbose=False)
                _assert_reference(res.wout, CMA)
                cur = ctypes.c_int(-1)
                assert cudart.cudaGetDevice(ctypes.byref(cur)) == 0
                holder.append(cur.value)
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=on_device_one)
        t.start()
        t.join()
        assert not errors, errors
        assert holder == [1]
