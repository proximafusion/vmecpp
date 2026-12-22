# SPDX-FileCopyrightText: 2026 Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Strided mgrid loading and its agreement with an in-memory field table.

``MGridProvider::LoadFile`` streams one toroidal slab at a time and can keep
only every ``kp / nzeta``-th on-disk plane. These tests drive the same mgrid
file through the file reader and through an equivalent in-memory
``MagneticFieldResponseTable`` and require bit-identical free-boundary states.
"""

from pathlib import Path

import netCDF4
import numpy as np
import pytest

import vmecpp
from vmecpp import _free_boundary

TEST_DATA_DIR = Path(__file__).parents[1] / "src/vmecpp/cpp/vmecpp/test_data"


def _read_mgrid_as_response_table(
    path: Path, target_nzeta: int | None = None
) -> vmecpp.MagneticFieldResponseTable:
    """Read an mgrid file, optionally keeping only every strided phi plane."""
    with netCDF4.Dataset(path) as nc:
        mode = nc.variables["mgrid_mode"][:].tobytes().decode().strip(" \x00")
        file_num_phi = int(nc.variables["kp"][...])
        plane_stride = 1 if target_nzeta is None else file_num_phi // target_nzeta

        parameters = vmecpp.MakegridParameters(
            normalize_by_currents=mode == "S",
            assume_stellarator_symmetry=False,
            number_of_field_periods=int(nc.variables["nfp"][...]),
            r_grid_minimum=float(nc.variables["rmin"][...]),
            r_grid_maximum=float(nc.variables["rmax"][...]),
            number_of_r_grid_points=int(nc.variables["ir"][...]),
            z_grid_minimum=float(nc.variables["zmin"][...]),
            z_grid_maximum=float(nc.variables["zmax"][...]),
            number_of_z_grid_points=int(nc.variables["jz"][...]),
            number_of_phi_grid_points=(
                file_num_phi if target_nzeta is None else target_nzeta
            ),
        )

        nextcur = int(nc.variables["nextcur"][...])
        components = []
        for component in ("br", "bp", "bz"):
            rows = [
                np.asarray(nc.variables[f"{component}_{i:03d}"][:])
                .reshape(file_num_phi, -1)[::plane_stride]
                .reshape(-1)
                for i in range(1, nextcur + 1)
            ]
            components.append(np.stack(rows))

    return vmecpp.MagneticFieldResponseTable(
        parameters=parameters,
        b_r=components[0],
        b_p=components[1],
        b_z=components[2],
    )


def _configure(inputs: vmecpp.VmecInput, mgrid_path: Path) -> vmecpp.VmecInput:
    inputs.mgrid_file = str(mgrid_path)
    # Both entry points see the same field, so their iterates must stay
    # identical. A cap of 100 is enough to activate the free-boundary vacuum
    # field while keeping each run well below a second.
    inputs.niter_array[:] = 100
    inputs.return_outputs_even_if_not_converged = True
    return inputs


@pytest.fixture(scope="module")
def cth_like_mgrid_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a cth_like mgrid NetCDF file from tracked coils so the tests do not
    depend on the git-lfs mgrid file."""
    makegrid_params = vmecpp.MakegridParameters.from_file(
        TEST_DATA_DIR / "makegrid_parameters_cth_like.json"
    )
    makegrid_params.number_of_r_grid_points = 31
    makegrid_params.number_of_phi_grid_points = 36
    makegrid_params.number_of_z_grid_points = 20
    mgrid_path = tmp_path_factory.mktemp("mgrid") / "mgrid_cth_like.nc"
    _free_boundary.write_mgrid_file(
        TEST_DATA_DIR / "coils.cth_like", makegrid_params, mgrid_path
    )
    return mgrid_path


@pytest.fixture
def cth_like_case(cth_like_mgrid_path: Path) -> tuple[vmecpp.VmecInput, Path]:
    """Configured cth_like free-boundary inputs and their mgrid file."""
    inputs = vmecpp.VmecInput.from_file(TEST_DATA_DIR / "cth_like_free_bdy.json")
    _configure(inputs, cth_like_mgrid_path)
    return inputs, cth_like_mgrid_path


def _assert_bitwise_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    actual = np.ascontiguousarray(actual)
    expected = np.ascontiguousarray(expected)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def _assert_same_free_boundary_state(
    from_file: vmecpp.VmecOutput, from_table: vmecpp.VmecOutput
) -> None:
    assert np.all(np.isfinite(from_file.wout.potvac))
    assert np.any(np.asarray(from_file.wout.potvac) != 0.0)
    _assert_bitwise_equal(from_file.wout.rmnc, from_table.wout.rmnc)
    _assert_bitwise_equal(from_file.wout.zmns, from_table.wout.zmns)
    _assert_bitwise_equal(from_file.wout.lmns, from_table.wout.lmns)
    _assert_bitwise_equal(from_file.wout.lmns_full, from_table.wout.lmns_full)
    _assert_bitwise_equal(from_file.wout.potvac, from_table.wout.potvac)
    _assert_bitwise_equal(from_file.wout.b0, from_table.wout.b0)
    _assert_bitwise_equal(from_file.wout.betatotal, from_table.wout.betatotal)
    _assert_bitwise_equal(from_file.wout.volume, from_table.wout.volume)


def test_mgrid_file_matches_response_table_bitwise(cth_like_case):
    inputs, mgrid_path = cth_like_case

    from_file = vmecpp.run(inputs, max_threads=1, verbose=False)
    from_table = vmecpp.run(
        inputs,
        _read_mgrid_as_response_table(mgrid_path),
        max_threads=1,
        verbose=False,
    )

    _assert_same_free_boundary_state(from_file, from_table)


@pytest.mark.parametrize("nzeta", [18, 12])
def test_strided_mgrid_file_matches_response_table_bitwise(cth_like_case, nzeta: int):
    inputs, mgrid_path = cth_like_case
    inputs.nzeta = nzeta

    from_file = vmecpp.run(inputs, max_threads=1, verbose=False)
    from_table = vmecpp.run(
        inputs,
        _read_mgrid_as_response_table(mgrid_path, target_nzeta=nzeta),
        max_threads=1,
        verbose=False,
    )

    _assert_same_free_boundary_state(from_file, from_table)


@pytest.mark.parametrize("nzeta", [16, 72])
def test_strided_mgrid_file_rejects_non_divisor_nzeta(cth_like_case, nzeta: int):
    inputs, _ = cth_like_case
    inputs.nzeta = nzeta

    with pytest.raises(ValueError, match=r"MGridProvider has \d+ phi grid points"):
        vmecpp.run(inputs, max_threads=1, verbose=False)


def test_zero_currents_change_the_free_boundary_physics(cth_like_case):
    inputs, _ = cth_like_case
    assert np.any(inputs.extcur != 0.0)

    with_currents = vmecpp.run(inputs, max_threads=1, verbose=False)

    no_currents_inputs = inputs.model_copy(deep=True)
    no_currents_inputs.extcur[:] = 0.0
    without_currents = vmecpp.run(no_currents_inputs, max_threads=1, verbose=False)

    # Without coil currents the vacuum field vanishes, so the free-boundary
    # solution must land on a different geometry.
    assert not np.array_equal(with_currents.wout.rmnc, without_currents.wout.rmnc)
    assert abs(with_currents.wout.volume_p - without_currents.wout.volume_p) > 0.0
    assert not np.array_equal(with_currents.wout.iotaf, without_currents.wout.iotaf)
