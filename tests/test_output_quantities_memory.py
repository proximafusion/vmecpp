# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
# <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Ownership and bit-reproducibility tests for the Python output conversion."""

import gc
import weakref
from pathlib import Path

import jax
import netCDF4
import numpy as np
import pytest

import vmecpp
from vmecpp import _free_boundary
from vmecpp._pydantic_numpy import own_model_fields
from vmecpp.cpp import _vmecpp  # type: ignore

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).parent.parent
TEST_DATA_DIR = REPO_ROOT / "src" / "vmecpp" / "cpp" / "vmecpp" / "test_data"
SOLOVEV = REPO_ROOT / "examples" / "data" / "solovev.json"
CTH_LIKE_ASYMMETRIC = TEST_DATA_DIR / "cth_like_fixed_bdy_asym.json"
CTH_LIKE_FREE_BOUNDARY = TEST_DATA_DIR / "cth_like_free_bdy.json"

OUTPUT_MODELS = (
    "wout",
    "jxbout",
    "mercier",
    "threed1_volumetrics",
    "threed1_first_table",
    "threed1_geometric_magnetic",
    "threed1_axis",
    "threed1_betas",
    "threed1_shafranov_integrals",
)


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


def _solovev_input(_mgrid_path: Path) -> vmecpp.VmecInput:
    return vmecpp.VmecInput.from_file(SOLOVEV)


def _free_boundary_input(mgrid_path: Path) -> vmecpp.VmecInput:
    vmec_input = vmecpp.VmecInput.from_file(CTH_LIKE_FREE_BOUNDARY)
    vmec_input.mgrid_file = str(mgrid_path)
    return vmec_input


def _asymmetric_input(_mgrid_path: Path) -> vmecpp.VmecInput:
    return vmecpp.VmecInput.from_file(CTH_LIKE_ASYMMETRIC)


INPUT_FACTORIES = [
    pytest.param(_solovev_input, id="solovev"),
    pytest.param(_free_boundary_input, id="free-boundary"),
    pytest.param(_asymmetric_input, id="asymmetric"),
]


def _run_cpp(vmec_input: vmecpp.VmecInput):
    return _vmecpp.run(
        vmec_input._to_cpp_vmecindata(),
        max_threads=1,
        verbose=_vmecpp.OutputMode.SILENT,
    )


def _arrays(model):
    for name in own_model_fields(type(model)):
        value = getattr(model, name)
        if isinstance(value, np.ndarray):
            yield name, value


def _assert_arrays_bitwise_equal(actual, expected, label: str) -> None:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape, (
        f"{label}: shape {actual.shape} != {expected.shape}"
    )
    assert actual.dtype == expected.dtype, (
        f"{label}: dtype {actual.dtype} != {expected.dtype}"
    )
    assert actual.tobytes() == expected.tobytes(), label


@pytest.mark.parametrize("make_input", INPUT_FACTORIES)
def test_output_arrays_own_their_storage(make_input, cth_like_mgrid_path: Path):
    output = vmecpp.run(make_input(cth_like_mgrid_path), max_threads=1, verbose=False)

    # Exercise the detach paths that only these configurations reach.
    if output.wout.lfreeb:
        assert output.wout.potvac is not None
    if output.wout.lasym:
        assert output.threed1_axis.raxis_asym is not None
        assert output.threed1_axis.zaxis_asym is not None

    for model_name in OUTPUT_MODELS:
        for field, array in _arrays(getattr(output, model_name)):
            label = f"{model_name}.{field}"
            assert array.flags.owndata, label
            # A pybind11 view into OutputQuantities keeps its C++ owner alive
            # through array.base even after run() returns.
            assert array.base is None, label


@pytest.mark.parametrize("make_input", INPUT_FACTORIES)
def test_conversion_does_not_pin_cpp_output(make_input, cth_like_mgrid_path: Path):
    cpp_output = _run_cpp(make_input(cth_like_mgrid_path))
    cpp_output_ref = weakref.ref(cpp_output)

    wout = vmecpp.VmecWOut._from_cpp_wout(cpp_output.wout)
    tables = vmecpp._output_tables_from_cpp(cpp_output)
    del cpp_output
    gc.collect()

    assert cpp_output_ref() is None

    if wout.lfreeb:
        assert wout.potvac is not None
    if wout.lasym:
        assert tables["threed1_axis"].raxis_asym is not None
        assert tables["threed1_axis"].zaxis_asym is not None

    for model in (wout, *tables.values()):
        for field, array in _arrays(model):
            assert array.base is None, field
            assert array.flags.owndata, field


def test_output_matches_cpp_bit_for_bit():
    vmec_input = vmecpp.VmecInput.from_file(SOLOVEV)
    cpp_output = _run_cpp(vmec_input)
    output = vmecpp.run(vmec_input, max_threads=1, verbose=False)

    for model_name in OUTPUT_MODELS[1:]:
        py_model = getattr(output, model_name)
        cpp_model = getattr(cpp_output, model_name)
        for field in own_model_fields(type(py_model)):
            cpp_name = "lambda" if field == "lambda_" else field
            actual = getattr(py_model, field)
            expected = getattr(cpp_model, cpp_name)
            if isinstance(actual, np.ndarray):
                _assert_arrays_bitwise_equal(actual, expected, field)

    # The wout conversion renames and pads some fields, so compare the large
    # arrays that pass through unchanged.
    for field in (
        "rmnc",
        "zmns",
        "lmns_full",
        "lmns",
        "gmnc",
        "bmnc",
        "bsubumnc",
        "bsubvmnc",
        "bsubsmns",
        "bsupumnc",
        "bsupvmnc",
        "currumnc",
        "currvmnc",
        "iotaf",
        "presf",
        "phi",
        "phipf",
        "chi",
        "chipf",
        "jcuru",
        "jcurv",
        "iotas",
        "mass",
        "pres",
        "beta_vol",
        "buco",
        "bvco",
        "vp",
        "over_r",
        "jdotb",
        "bdotb",
        "bdotgradv",
        "DMerc",
        "DShear",
        "DWell",
        "DCurr",
        "DGeod",
        "equif",
        "lcfs_force",
    ):
        _assert_arrays_bitwise_equal(
            getattr(output.wout, field),
            getattr(cpp_output.wout, field),
            field,
        )


def test_asymmetric_output_arrays_match_cpp():
    vmec_input = vmecpp.VmecInput.from_file(CTH_LIKE_ASYMMETRIC)
    cpp_output = _run_cpp(vmec_input)
    output = vmecpp.run(vmec_input, max_threads=1, verbose=False)
    assert output.wout.lasym

    for field in (
        "raxis_cs",
        "zaxis_cc",
        "rmns",
        "zmnc",
        "lmnc_full",
        "bsubsmnc",
        "lmnc",
        "gmns",
        "bmns",
        "bsubumns",
        "bsubvmns",
        "bsupumns",
        "bsupvmns",
        "currumns",
        "currvmns",
    ):
        actual = getattr(output.wout, field)
        assert actual.flags.owndata, field
        assert actual.base is None, field
        _assert_arrays_bitwise_equal(actual, getattr(cpp_output.wout, field), field)


def test_save_load_after_intermediate_release(tmp_path: Path):
    cpp_output = _run_cpp(vmecpp.VmecInput.from_file(SOLOVEV))
    path = tmp_path / "output_quantities.h5"
    cpp_output.save(path)

    released = (
        "remaining_metric",
        "cylindrical_components_of_b",
        "mercier_intermediate",
        "threed1_first_table_intermediate",
        "threed1_geometric_and_magnetic_quantities_intermediate",
    )
    retained = {
        "bsubs_half": "bsubs_half",
        "bsubs_full": "bsubs_full",
        "covariant_b_derivatives": "bsubsu",
    }
    with netCDF4.Dataset(path, "r") as saved:
        # The buffers are disposable, but their scalar neighbors are still
        # part of the persisted diagnostics. Check against independent outputs.
        first = saved.groups["threed1_first_table_intermediate"].variables
        geometry = saved.groups["threed1_geometric_and_magnetic_quantities"]
        diagnostics = saved.groups[
            "threed1_geometric_and_magnetic_quantities_intermediate"
        ].variables
        assert cpp_output.wout.betaxis > 0.0
        assert first["beta_axis"][()] == cpp_output.wout.betaxis
        assert diagnostics["anorm"][()] == pytest.approx(
            2 * np.pi / (cpp_output.wout.ns - 1)
        )
        assert diagnostics["circumference_sum"][()] > 0.0
        assert 2 * np.pi * diagnostics["circumference_sum"][()] == pytest.approx(
            geometry.variables["circum_p"][()]
        )
        for group_name in released:
            for variable in saved.groups[group_name].variables.values():
                assert variable.shape == () or all(
                    dimension == 0 for dimension in variable.shape
                ), f"{group_name}.{variable.name}"
        for group_name, variable_name in retained.items():
            variable = saved.groups[group_name].variables[variable_name]
            assert variable.shape[0] > 0, f"{group_name}.{variable_name}"

    loaded = _vmecpp.OutputQuantities.load(path)
    for model_name, fields in (
        ("wout", ("rmnc", "zmns", "iotaf", "presf", "phi", "phipf")),
        ("jxbout", ("itheta", "izeta", "bdotk")),
        ("mercier", ("s", "DMerc", "Dshear")),
        ("threed1_first_table", ("s", "iota", "pressure")),
        ("threed1_axis", ("raxis_symm", "zaxis_symm")),
    ):
        actual_model = getattr(cpp_output, model_name)
        loaded_model = getattr(loaded, model_name)
        for field in fields:
            np.testing.assert_array_equal(
                getattr(actual_model, field),
                getattr(loaded_model, field),
                err_msg=field,
            )
