# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
# <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Regression tests for the opt-in CUDA NESTOR free-boundary vacuum solver."""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import vmecpp
from vmecpp.cpp import _vmecpp

DATA_DIR = (
    Path(__file__).parent.parent / "src" / "vmecpp" / "cpp" / "vmecpp" / "test_data"
)


def _cuda_nestor_available() -> bool:
    return bool(getattr(_vmecpp, "_cuda_nestor_available", lambda: False)())


def _cuda_mem_free_bytes() -> int | None:
    for lib_name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            lib = ctypes.CDLL(lib_name)
        except OSError:
            continue
        free_b = ctypes.c_size_t(0)
        total_b = ctypes.c_size_t(0)
        rc = lib.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
        if rc == 0:
            return int(free_b.value)
    return None


def _load_free_boundary_input(name: str) -> vmecpp.VmecInput:
    vmec_input = vmecpp.VmecInput.from_file(DATA_DIR / f"{name}.json")
    if vmec_input.mgrid_file:
        mgrid_path = DATA_DIR / Path(vmec_input.mgrid_file).name
        if mgrid_path.read_bytes().startswith(
            b"version https://git-lfs.github.com/spec/v1"
        ):
            pytest.skip(f"Git LFS file {mgrid_path.name} is not checked out")
        vmec_input = vmec_input.model_copy(update={"mgrid_file": str(mgrid_path)})
    return vmec_input


def _run_with_nestor_mode(
    vmec_input: vmecpp.VmecInput,
    monkeypatch: pytest.MonkeyPatch,
    *,
    disable_cuda: bool,
    max_threads: int = 1,
    restart_from: vmecpp.VmecOutput | None = None,
) -> vmecpp.VmecOutput:
    if disable_cuda:
        monkeypatch.setenv("VMECPP_DISABLE_CUDA_NESTOR", "1")
    else:
        monkeypatch.delenv("VMECPP_DISABLE_CUDA_NESTOR", raising=False)
    return vmecpp.run(
        vmec_input,
        max_threads=max_threads,
        restart_from=restart_from,
        verbose=False,
    )


def test_cuda_nestor_disable_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting VMECPP_DISABLE_CUDA_NESTOR=1 forces CPU NESTOR cleanly."""
    monkeypatch.setenv("VMECPP_DISABLE_CUDA_NESTOR", "1")
    assert not _cuda_nestor_available()
    makegrid_params = vmecpp.MakegridParameters.from_file(
        DATA_DIR / "makegrid_parameters_cth_like.json"
    )
    makegrid_params.number_of_r_grid_points = 31
    makegrid_params.number_of_phi_grid_points = 36
    makegrid_params.number_of_z_grid_points = 20
    response = vmecpp.MagneticFieldResponseTable.from_coils_file(
        DATA_DIR / "coils.cth_like", makegrid_params
    )
    vmec_input = vmecpp.VmecInput.from_file(DATA_DIR / "cth_like_free_bdy.json")
    out = vmecpp.run(vmec_input, response, max_threads=1, verbose=False)
    assert out.wout.wb > 0.0
    assert out.wout.volume_p > 0.0


@pytest.mark.skipif(
    not _cuda_nestor_available(),
    reason="requires a VMECPP_USE_CUDA=ON build with an available CUDA GPU",
)
@pytest.mark.parametrize(
    "case_name",
    ["cth_like_free_bdy", "cth_like_free_bdy_multigrid"],
)
def test_cuda_nestor_matches_cpu_free_boundary(
    case_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUDA NESTOR reproduces CPU NESTOR free-boundary equilibria."""
    vmec_input = _load_free_boundary_input(case_name)
    out_gpu = _run_with_nestor_mode(
        vmec_input, monkeypatch, disable_cuda=False, max_threads=4
    )
    out_cpu = _run_with_nestor_mode(
        vmec_input, monkeypatch, disable_cuda=True, max_threads=1
    )

    assert out_gpu.wout.itfsq == out_cpu.wout.itfsq
    np.testing.assert_allclose(out_gpu.wout.wb, out_cpu.wout.wb, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(
        out_gpu.wout.volume_p, out_cpu.wout.volume_p, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        out_gpu.wout.rmnc, out_cpu.wout.rmnc, rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(
        out_gpu.wout.zmns, out_cpu.wout.zmns, rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(
        out_gpu.wout.potvac, out_cpu.wout.potvac, rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(
        out_gpu.wout.equif, out_cpu.wout.equif, rtol=1e-6, atol=1e-8
    )


@pytest.mark.skipif(
    not _cuda_nestor_available(),
    reason="requires a VMECPP_USE_CUDA=ON build with an available CUDA GPU",
)
def test_cuda_nestor_elevated_cutoffs_and_hot_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Elevated vacuum_mpol/vacuum_ntor cutoffs and hot restarts match CPU."""
    base = _load_free_boundary_input("cth_like_free_bdy")
    elevated = base.model_copy(
        update={
            "vacuum_mpol": base.mpol + 2,
            "vacuum_ntor": base.ntor + 1,
        }
    )
    out_gpu = _run_with_nestor_mode(
        elevated, monkeypatch, disable_cuda=False, max_threads=2
    )
    out_cpu = _run_with_nestor_mode(
        elevated, monkeypatch, disable_cuda=True, max_threads=1
    )
    assert out_gpu.wout.itfsq == out_cpu.wout.itfsq
    np.testing.assert_allclose(
        out_gpu.wout.potvac, out_cpu.wout.potvac, rtol=1e-9, atol=1e-10
    )

    perturbed = elevated.model_copy(
        update={"extcur": elevated.extcur * 1.005},
    )
    hot_gpu = _run_with_nestor_mode(
        perturbed,
        monkeypatch,
        disable_cuda=False,
        max_threads=2,
        restart_from=out_gpu,
    )
    hot_cpu = _run_with_nestor_mode(
        perturbed,
        monkeypatch,
        disable_cuda=True,
        max_threads=1,
        restart_from=out_cpu,
    )
    assert hot_gpu.wout.itfsq == hot_cpu.wout.itfsq
    np.testing.assert_allclose(hot_gpu.wout.wb, hot_cpu.wout.wb, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        hot_gpu.wout.potvac, hot_cpu.wout.potvac, rtol=1e-9, atol=1e-10
    )


@pytest.mark.skipif(
    not _cuda_nestor_available(),
    reason="requires a VMECPP_USE_CUDA=ON build with an available CUDA GPU",
)
def test_cuda_nestor_concurrent_threads_and_vram_reclaim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Independent per-run GPU workspaces run concurrently and free VRAM."""
    monkeypatch.delenv("VMECPP_DISABLE_CUDA_NESTOR", raising=False)
    vmec_input = _load_free_boundary_input("cth_like_free_bdy")

    # Warm the CUDA runtime context once before measuring reclamation.
    ref = vmecpp.run(vmec_input, max_threads=1, verbose=False)
    free_before = _cuda_mem_free_bytes()

    def run_one(_: int) -> vmecpp.VmecOutput:
        return vmecpp.run(vmec_input, max_threads=1, verbose=False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(run_one, range(2)))

    for out in outputs:
        np.testing.assert_array_equal(out.wout.potvac, ref.wout.potvac)
        np.testing.assert_array_equal(out.wout.rmnc, ref.wout.rmnc)

    free_after = _cuda_mem_free_bytes()
    if free_before is not None and free_after is not None:
        # Per-Vmec RAII frees all NestorCudaState buffers on destruction; allow
        # a small driver-pool margin.
        assert abs(free_before - free_after) < 64 * 1024 * 1024
