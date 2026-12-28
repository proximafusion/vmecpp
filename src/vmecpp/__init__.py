# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import contextlib
import copy
import dataclasses
import enum
import json
import logging
import os
import sys
import tempfile
import types
import typing
import warnings
from collections.abc import Generator
from pathlib import Path

import jax
import jax.core
import jaxtyping as jt
import netCDF4
import numpy as np
import pydantic

try:
    from jax import enable_x64  # pyright: ignore[reportAttributeAccessIssue]
except ImportError:  # jax < 0.7, the last releases for Python 3.10
    from jax.experimental import (
        enable_x64,  # pyright: ignore[reportAttributeAccessIssue]
    )

from vmecpp import _util, autodiff_wout
from vmecpp import geometry as _geometry
from vmecpp._continuation import _run_fourier_continuation, interpolate_solution
from vmecpp._free_boundary import (
    MagneticFieldFunction,
    MagneticFieldResponseTable,
    MakegridParameters,
)
from vmecpp._iteration import (
    IterationResult,
    IterationState,
    RestartReason,
    iterate,
    solve_equilibrium,
    solve_multigrid,
)
from vmecpp._pydantic_numpy import (
    _DAPPER_TYPE_FIELD,
    BaseModelWithNumpy,
    FloatOrJax,
    NpOrJax,
    own_model_fields,
)
from vmecpp._rescale import rescale
from vmecpp.cpp import _vmecpp  # type: ignore # bindings to the C++ core

HotRestartMismatchError = _vmecpp.HotRestartMismatchError
"""Raised (a ValueError) when the ``restart_from`` state does not match the input."""

logger = logging.getLogger(__name__)


_ArrayType = typing.TypeVar("_ArrayType")


def _wrap_dense_to_sparse(
    value: typing.Any,
    handler: pydantic.SerializerFunctionWrapHandler,
    _: pydantic.FieldSerializationInfo,
) -> list[dict[str, float | int]]:
    # Handle ndarray directly, and also lists (which arise when the base class
    # _serialize_field wrap serializer converts ndarray -> list before this runs).
    if isinstance(value, (np.ndarray, list)):
        return _util.dense_to_sparse_coefficients(np.asarray(value))
    return handler(value)


SerializableSparseCoefficientArray: typing.TypeAlias = typing.Annotated[
    _ArrayType,
    pydantic.WrapSerializer(_wrap_dense_to_sparse, when_used="unless-none"),  # pyright: ignore[reportArgumentType]
    pydantic.BeforeValidator(_util.sparse_to_dense_coefficients_implicit),
]


def _wrap_int_as_float(
    value: typing.Any,
    handler: pydantic.SerializerFunctionWrapHandler,
    _: pydantic.FieldSerializationInfo,
) -> typing.Any:
    if isinstance(value, (np.ndarray, list)):
        return np.array(value).astype(np.float64).tolist()
    return handler(value)


SerializeIntAsFloat: typing.TypeAlias = typing.Annotated[
    _ArrayType,
    pydantic.WrapSerializer(_wrap_int_as_float),  # pyright: ignore[reportArgumentType]
    pydantic.BeforeValidator(lambda x: np.array(x).astype(np.int64)),
]


def _coerce_mpol_ntor(value: typing.Any) -> int | np.ndarray:
    """Normalizes an ``mpol``/``ntor`` field value.

    A length-1 sequence is equivalent to a scalar and is collapsed to one; anything
    longer is kept as an int array representing a per-``ns_array``-step Fourier
    resolution continuation schedule.
    """
    if isinstance(value, (int, np.integer)):
        return int(value)
    array = np.atleast_1d(np.asarray(value, dtype=np.int64))
    return int(array[0]) if array.size == 1 else array


MpolNtorField: typing.TypeAlias = typing.Annotated[
    int | jt.Int[np.ndarray, "num_fourier_steps"],
    pydantic.BeforeValidator(_coerce_mpol_ntor),
]


def _final_resolution(value: int | np.ndarray) -> int:
    """The target Fourier resolution: itself if scalar, else the schedule's last
    (finest) entry."""
    return value if isinstance(value, int) else int(value[-1])


AuxFType = typing.Annotated[
    _ArrayType,
    pydantic.BeforeValidator(lambda x: _util.right_pad(x, ndfmax, 0.0)),
]
AuxSType = typing.Annotated[
    _ArrayType,
    pydantic.BeforeValidator(lambda x: _util.right_pad(x, ndfmax, -1.0)),
]
# `VmecWOut.am`/`ac`/`ai` share one axis ("_preset") and so must all agree on
# length; right-pad to the classic fixed VMEC size (like AuxFType/AuxSType
# already do for the aux profile arrays) instead of leaving them at whatever
# length the user's profile happened to be.
ProfileCoeffType = typing.Annotated[
    _ArrayType,
    pydantic.BeforeValidator(lambda x: _util.right_pad(x, preset, 0.0)),
]

MgridModeType: typing.TypeAlias = typing.Annotated[
    typing.Literal["R", "S", ""],
    pydantic.Field(max_length=1),
    pydantic.BeforeValidator(lambda mode: "" if mode == "N" else mode),
]
"""[Raw, Scaled, Unset]; the mode "N", which LIBSTELL assigns to an mgrid file without a
mode and simsopt writes, reads as unset."""

ProfileType = typing.Annotated[str, pydantic.Field(max_length=20)]


class FreeBoundaryMethod(str, enum.Enum):
    """Method for handling free-boundary conditions."""

    NESTOR = "nestor"
    """NEumann Solver for TORoidal systems."""

    ONLY_COILS = "only_coils"
    """Use just the coils field for the free-boundary force contribution.

    This can be particularly useful for verification calculations.

    Warning: This is only valid for vacuum calculations and will ignore
    the plasma current contribution!
    """

    BIEST = "biest"
    """Boundary Integral Equation Solver for Toroidal systems."""


class IterationStyle(str, enum.Enum):
    """Time-step / restart control scheme for the equilibrium iteration."""

    VMEC_8_52 = "vmec_8_52"
    """The Fortran VMEC 8.52 control (the default)."""

    PARVMEC = "parvmec"
    """The PARVMEC / VMEC2000 9.0 control."""


class OutputMode(enum.Enum):
    """Controls the output format of iteration logging.."""

    SILENT = _vmecpp.OutputMode.SILENT  # 0
    """No output."""

    LEGACY = _vmecpp.OutputMode.LEGACY  # 1
    """Traditional table output (original VMEC++ format)"""

    PROGRESS = _vmecpp.OutputMode.PROGRESS  # 2
    """Multi-line progress bars with ANSI cursor movement (TTY)"""

    PROGRESS_NON_TTY = _vmecpp.OutputMode.PROGRESS_NON_TTY  # 3
    """Single-line progress with carriage return (Jupyter, etc.)"""


def _validate_free_boundary_method(
    value: _vmecpp.FreeBoundaryMethod | str | FreeBoundaryMethod,
) -> FreeBoundaryMethod:
    """Convert various representations to FreeBoundaryMethod."""
    if isinstance(value, _vmecpp.FreeBoundaryMethod):
        return FreeBoundaryMethod(value.name.lower())  # pyright: ignore[reportAttributeAccessIssue]
    return FreeBoundaryMethod(str(value))


def _validate_iteration_style(
    value: _vmecpp.IterationStyle | str | IterationStyle,
) -> IterationStyle:
    """Convert various representations to IterationStyle."""
    if isinstance(value, _vmecpp.IterationStyle):
        return IterationStyle(value.name.lower())  # pyright: ignore[reportAttributeAccessIssue]
    return IterationStyle(str(value))


# SIMSOPT (wout-style) names for the magnetic axis coefficients.
AXIS_ALIASES = {
    "raxis_cc": "raxis_c",
    "raxis_cs": "raxis_s",
    "zaxis_cc": "zaxis_c",
    "zaxis_cs": "zaxis_s",
}


def _alias_property(target: str) -> property:
    return property(
        lambda self: getattr(self, target),
        lambda self, value: setattr(self, target, value),
    )


# This is a pure Python equivalent of VmecINDATAPyWrapper.
# In the future VmecINDATAPyWrapper and the C++ VmecINDATA will merge into one type,
# and this will become a Python wrapper around the one C++ VmecINDATA type.
# This pure Python type could _also_ disappear if we can get proper autocompletion,
# docstring peeking etc. for the one C++ VmecINDATA type bound via pybind11.
class VmecInput(BaseModelWithNumpy):
    """The input to a VMEC++ run. Contains settings as well as the definition of the
    plasma boundary.

    Python equivalent of a VMEC++ JSON input file or a classic INDATA file (e.g.
    "input.best").

    Deserialize from JSON and serialize to JSON using the usual pydantic methods:
    ``model_validate_json`` and ``model_dump_json``.
    """

    model_config = pydantic.ConfigDict(
        # serialize NaN and infinite floats as strings in JSON output.
        ser_json_inf_nan="strings",
    )

    lasym: bool = False
    """Flag to indicate non-stellarator-symmetry.

    - False, assumes stellarator symmetry (only cosine/sine coefficients used).
    - True, (currently unsupported) allows for non-stellarator-symmetric terms.
    """

    nfp: int = 1
    """Number of toroidal field periods (=1 for Tokamak)"""

    mpol: MpolNtorField = 6
    """Number of poloidal Fourier harmonics; m = 0, 1, ..., (mpol-1).

    May also be a sequence of ints, with one entry per ``ns_array`` step (a scalar
    broadcasts to every step), to request continuation in Fourier resolution:
    ``vmecpp.run()`` then solves each step in turn, hot-restarting from the
    previous step's solution interpolated to the new resolution (see
    :func:`interpolate_solution`). The boundary coefficients (``rbc``, ``zbs``, ...)
    are always defined at the final (largest-index) entry's resolution.
    """

    ntor: MpolNtorField = 0
    """Number of toroidal Fourier harmonics; n = -ntor, -ntor+1, ..., -1, 0, 1, ...,
    ntor-1, ntor.

    May be a sequence of ints, analogous to :attr:`mpol`; see its docstring.
    """

    def keys(self) -> list[str]:
        """The input field names, as for the dict-like INDATA objects of SIMSOPT."""
        return list(type(self).model_fields)

    @property
    def mpol_max(self) -> int:
        """The final mpol resolution, if a multigrid sequence is used."""
        return _final_resolution(self.mpol)

    @property
    def ntor_max(self) -> int:
        """The final ntor resolution, if a multigrid sequence is used."""
        return _final_resolution(self.ntor)

    mpol_geometry: int = -1
    """Optional reduced poloidal resolution for the geometry (R, Z).

    If in [1, mpol), R/Z modes with m >= mpol_geometry are held fixed while lambda keeps
    the full mpol. < 0 (default) means geometry uses mpol.
    """

    ntor_geometry: int = -1
    """Optional reduced toroidal resolution for the geometry (R, Z).

    If in [0, ntor), R/Z modes with n > ntor_geometry are held fixed while lambda keeps
    the full ntor. < 0 (default) means geometry uses ntor.
    """

    vacuum_mpol: int = 0
    """Poloidal Fourier cutoff of the vacuum potential in a free-boundary run.

    NESTOR expands the vacuum potential to mpol like the plasma; a value above mpol
    raises the potential's cutoff alone. 0 (default) means the potential uses mpol.
    """

    vacuum_ntor: int = 0
    """Toroidal Fourier cutoff of the vacuum potential in a free-boundary run.

    A value above ntor raises the potential's cutoff alone; nzeta must then be at least
    2 * vacuum_ntor + 4. 0 (default) means the potential uses ntor.
    """

    ntheta: int = 0
    """Number of poloidal grid points (ntheta >= 0).

    Controls the poloidal resolution in real space. If 0, chosen automatically as
    minimally allowed. Must be at least 2*mpol + 6.
    """

    nzeta: int = 0
    """Number of toroidal grid points (nzeta >= 0).

    Controls the toroidal resolution in real space. If 0, chosen automatically as
    minimally allowed. Must be at least 2*ntor + 4. We typically use use phi as the
    convention for the toroidal angle, the name nzeta is due to beckwards compatibility.
    """

    ns_array: jt.Int[np.ndarray, "num_grids"] = pydantic.Field(
        default_factory=lambda: np.array([31], dtype=np.int64)
    )
    """Number of flux surfaces per multigrid step.

    Each entry >= 3 and >= previous entry.
    """

    ftol_array: jt.Float[np.ndarray, "num_grids"] = pydantic.Field(
        default_factory=lambda: np.array([1.0e-10])
    )
    """Requested force tolerance for convergence per multigrid step."""

    niter_array: jt.Int[np.ndarray, "num_grids"] = pydantic.Field(
        default_factory=lambda: np.array([100], dtype=np.int64)
    )
    """Maximum number of iterations per multigrid step."""

    phiedge: float = 1.0
    """Total enclosed toroidal magnetic flux in Vs == Wb.

    - In fixed-boundary, this determines the magnetic field strength.
    - In free-boundary, the magnetic field strength is given externally,
      so this determines cross-section area and volume of the plasma.
    """

    ncurr: typing.Literal[0, 1] = typing.cast(typing.Literal[0, 1], 0)
    """Select constraint on iota or enclosed toroidal current profiles.

    - 0: constrained-iota (rotational transform profile specified)
    - 1: constrained-current (toroidal current profile specified)
    """

    pmass_type: ProfileType = "power_series"
    """Parametrization of mass/pressure profile."""

    am: jt.Float[np.ndarray, "am_len"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Mass/pressure profile coefficients.

    Units: Pascals for pressure.
    """

    am_aux_s: jt.Float[np.ndarray, "am_aux_len"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Spline mass/pressure profile: knot locations in s"""

    am_aux_f: jt.Float[np.ndarray, "am_aux_len"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Spline mass/pressure profile: values at knots"""

    pres_scale: float = 1.0
    """Global scaling factor for mass/pressure profile."""

    gamma: float = 0.0
    r"""Adiabatic index :math:`\gamma` (ratio of specific heats).

    Specifying 0 implies that the pressure profile is specified. For all other values,
    the mass profile is specified.
    """

    spres_ped: float = 1.0
    """Location of pressure pedestal in s.

    Outside this radial location, pressure is constant.
    """

    piota_type: ProfileType = "power_series"
    """Parametrization of iota (rotational transform) profile."""

    ai: jt.Float[np.ndarray, "ai_len"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Iota profile coefficients."""

    ai_aux_s: jt.Float[np.ndarray, "ai_aux_len"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Spline iota profile: knot locations in s"""

    ai_aux_f: jt.Float[np.ndarray, "ai_aux_len"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Spline iota profile: values at knots"""

    pcurr_type: ProfileType = "power_series"
    """Parametrization of toroidal current profile."""

    ac: jt.Float[np.ndarray, "ac_len"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Enclosed toroidal current profile coefficients."""

    ac_aux_s: jt.Float[np.ndarray, "ac_aux_len"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Spline toroidal current profile: knot locations in s"""

    ac_aux_f: jt.Float[np.ndarray, "ac_aux_len"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Spline toroidal current profile: values at knots"""

    curtor: float = 0.0
    """Net toroidal current in A.

    The toroidal current profile is scaled to yield this total.
    """

    bloat: float = 1.0
    """Bloating factor (for constrained toroidal current)"""

    lfreeb: bool = False
    """Flag to indicate free-boundary.

    If True, run in free-boundary mode; if False, fixed-boundary.
    """

    mgrid_file: typing.Annotated[str, pydantic.Field(max_length=200)] = "NONE"
    """Full path for vacuum Green's function data.

    NetCDF MGRID file with magnetic field response factors for external coils.
    """

    extcur: jt.Float[np.ndarray, "ext_current"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Coil currents in A."""

    nvacskip: int = 1
    """Number of iterations between full vacuum calculations."""

    signgs: int = -1
    """Sign of the Jacobian of the (s, theta, zeta) coordinates: -1 for the left-handed
    system of Fortran VMEC, +1 for a right-handed one.

    The input boundary is flipped in theta to match it.
    """

    free_boundary_method: typing.Annotated[
        FreeBoundaryMethod,
        pydantic.BeforeValidator(_validate_free_boundary_method),
        pydantic.Field(),
    ] = FreeBoundaryMethod.NESTOR
    """Method for handling free-boundary conditions."""

    iteration_style: typing.Annotated[
        IterationStyle,
        pydantic.BeforeValidator(_validate_iteration_style),
        pydantic.Field(),
    ] = IterationStyle.VMEC_8_52
    """Time-step / restart control scheme for the equilibrium iteration (``"vmec_8_52"``
    or ``"parvmec"``)."""

    nstep: int = 10
    """Printout interval at which convergence progress is logged."""

    aphi: jt.Float[np.ndarray, "aphi_len"] = pydantic.Field(
        default_factory=lambda: np.array([1.0])
    )
    """Radial flux zoning profile coefficients."""

    delt: float = 1.0
    """Initial value for artificial time step in iterative solver."""

    tcon0: float = 1.0
    """Constraint force scaling factor for ns --> 0."""

    lgiveup: bool = False
    """Abandon the whole multigrid sequence when a step ends with any residual still
    above ``fgiveup`` times its tolerance, rather than carrying a state that far out
    onto a finer grid."""

    fgiveup: float = 30.0
    """Multiple of ``ftol_array`` a step's residuals must be under for the sequence to
    continue when ``lgiveup`` is set."""

    lforbal: bool = False
    """Hack: directly compute innermost flux surface geometry from radial force balance"""

    lambda_preconditioner_scale: float = 0.5
    """Scale of the lambda preconditioner, which multiplies the inverse of the diagonal
    lambda stiffness to turn the lambda force into the lambda step.

    1.0 applies the undamped inverse, values below 1.0 damp the lambda step and values
    above 1.0 accelerate it. The default 0.5 is the damping of VMEC 8.52.
    """

    lambda_precondition_checkerboard_terms: float = 1e-3
    """Stiffness floor with which the lambda preconditioner treats the radial
    checkerboard (odd-even) mode of the m = 0 lambda, as a fraction of the stiffness of
    a smooth mode.

    lambda enters B through its average over neighbouring surfaces, which cancels a
    (-1)^j checkerboard of the full-grid m = 0 lambda, so the energy and the force
    hardly see it; a diagonal lambda preconditioner converges it last, and it shows up
    as a sign-alternating <J.B> and DMerc. Non-negative values precondition the m = 0
    lambda with its tridiagonal radial block plus this fraction of the diagonal, which
    enlarges the checkerboard step at most 1 / value times: 0 inverts the exact block.
    Negative values keep the diagonal preconditioner of VMEC 8.52, which the reference
    tests use. The converged equilibrium does not depend on it.
    """

    lbsubs: bool = False
    """If true, recompute the full-grid covariant B_s by solving radial force balance
    with regularized radial derivatives.

    Helps with getting more physical currents for post-processing involving `B_s`
    like diagnostic reconstruction, DMerc, or toroidal current densities.
    https://proximafusion.github.io/vmecpp/tutorials/fixed_boundary.html
    """

    lrfp: bool = False
    """Normalized poloidal flux as radial coordinate and ai as q = 1/iota, as lRFP in
    Fortran VMEC; phiedge stays the enclosed toroidal flux, and ncurr must be 0."""

    backup_evaluated_state: bool = True
    """If true, restart backups hold the state of the last force evaluation; if false,
    they hold the advanced state, as in educational_VMEC and the reference files."""

    always_fix_m1_gauge: bool = False
    """If true, the m = 1 gauge of R and Z is set from the boundary at the start of
    every multigrid step and held there; if false, it is held only in the first
    iteration of a multigrid step and while fsqz < 1e-6, as in VMEC 8.52."""

    return_outputs_even_if_not_converged: bool = False
    """If true, return a wout even if VMEC++ did not converge, instead of raising a
    RuntimeError.

    This is intended for debugging purposes (e.g. inspecting how far the geometry
    got, or where the force residuals blew up) since the returned quantities are
    computed from whatever internal state the solver was in when it gave up, and
    can be arbitrarily unphysical. Always check `wout.ier_flag` and the residuals
    `wout.fsqr`, `wout.fsqz`, `wout.fsql` against `wout.ftolv` before interpreting
    any physical quantity in the output.
    """

    raxis_c: jt.Float[np.ndarray, "ntor_plus_1"] = pydantic.Field(
        default_factory=lambda: np.array([0.0])
    )
    """Magnetic axis coefficients for R ~ cos(n*v); stellarator-symmetric.

    At least 1 value required, up to n=ntor considered.
    """

    zaxis_s: jt.Float[np.ndarray, "ntor_plus_1"] = pydantic.Field(
        default_factory=lambda: np.array([0.0])
    )
    """Magnetic axis coefficients for Z ~ sin(n*v); stellarator-symmetric.

    Up to n=ntor considered; first entry (n=0) is ignored.
    """

    raxis_s: jt.Float[np.ndarray, "ntor_plus_1"] | None = None
    """Magnetic axis coefficients for R ~ sin(n*v); non-stellarator-symmetric.

    Up to n=ntor considered; first entry (n=0) is ignored. Only used if lasym=True.
    """

    zaxis_c: jt.Float[np.ndarray, "ntor_plus_1"] | None = None
    """Magnetic axis coefficients for Z ~ cos(n*v); non-stellarator-symmetric.

    Only used if lasym=True.
    """

    raxis_cc = _alias_property("raxis_c")
    raxis_cs = _alias_property("raxis_s")
    zaxis_cc = _alias_property("zaxis_c")
    zaxis_cs = _alias_property("zaxis_s")

    @pydantic.field_validator(
        "mgrid_file", "pmass_type", "pcurr_type", "piota_type", mode="before"
    )
    @classmethod
    def _decode_bytes(cls, value: typing.Any) -> typing.Any:
        return value.decode().strip() if isinstance(value, bytes) else value

    rbc: SerializableSparseCoefficientArray[
        jt.Float[NpOrJax, "mpol two_ntor_plus_one"]
    ] = pydantic.Field(default_factory=lambda: np.zeros((6, 1)))
    """Boundary coefficients for R ~ cos(m*u - n*v); stellarator-symmetric"""

    zbs: SerializableSparseCoefficientArray[
        jt.Float[NpOrJax, "mpol two_ntor_plus_one"]
    ] = pydantic.Field(default_factory=lambda: np.zeros((6, 1)))
    """Boundary coefficients for Z ~ sin(m*u - n*v); stellarator-symmetric"""

    rbs: (
        SerializableSparseCoefficientArray[
            jt.Float[np.ndarray, "mpol two_ntor_plus_one"]
        ]
        | None
    ) = None
    """Boundary coefficients for R ~ sin(m*u - n*v); non-stellarator-symmetric.

    Only used if lasym=True.
    """

    zbc: (
        SerializableSparseCoefficientArray[
            jt.Float[np.ndarray, "mpol two_ntor_plus_one"]
        ]
        | None
    ) = None
    """Boundary coefficients for Z ~ cos(m*u - n*v); non-stellarator-symmetric.

    Only used if lasym=True.
    """

    @pydantic.model_validator(mode="after")
    def _validate_fourier_coefficients_shapes(self) -> VmecInput:
        """All geometry coefficients need to have the shape (mpol, 2*ntor+1), wit 'rbs',
        'zbc' only populated for non-stellarator symmetric configurations."""
        mpol_two_ntor_plus_one_fields = ["rbc", "zbs"]
        if self.lasym:
            mpol_two_ntor_plus_one_fields.extend(["rbs", "zbc"])

        mpol_final = self.mpol_max
        ntor_final = self.ntor_max
        expected_shape = (mpol_final, 2 * ntor_final + 1)
        for field in mpol_two_ntor_plus_one_fields:
            current_value = getattr(self, field)

            if current_value is None:
                current_value = np.zeros(expected_shape)
                setattr(self, field, current_value)

            shape = np.shape(current_value)
            if shape != expected_shape:
                setattr(
                    self,
                    field,
                    VmecInput.resize_2d_coeff(
                        current_value,
                        mpol_new=mpol_final,
                        ntor_new=ntor_final,
                    ),
                )

        # The 1D magnetic-axis arrays must have length ntor+1. Shorter arrays
        # simply omit trailing (zero) coefficients and are zero-padded; longer
        # arrays are truncated.
        ntor_plus_one_fields = ["raxis_c", "zaxis_s"]
        if self.lasym:
            ntor_plus_one_fields.extend(["raxis_s", "zaxis_c"])
        expected_axis_len = ntor_final + 1
        for field in ntor_plus_one_fields:
            current_value = getattr(self, field)
            if current_value is None:
                continue
            if np.size(current_value) != expected_axis_len:
                setattr(
                    self,
                    field,
                    VmecInput.resize_1d_axis_coeff(current_value, ntor_new=ntor_final),
                )
        return self

    @pydantic.model_validator(mode="after")
    def _validate_stellarator_asymmetric_fields(self) -> VmecInput:
        """Check if all fields that break stellarator symmetry match the lasym flag."""
        ASYMMETRIC_FIELDS = ["rbs", "zbc", "zaxis_c", "raxis_s"]
        is_stellarator_symmetric = not self.lasym
        if is_stellarator_symmetric:
            for key in ASYMMETRIC_FIELDS:
                value = getattr(self, key)
                # Then all asymmetric fields should be None
                if value is not None:
                    msg = (
                        "The input is for a stellarator symmetric configuration (lasym=False), "
                        f"but the symmetry-breaking field '{key}' is populated with \n{value}"
                    )
                    raise ValueError(msg)
        return self

    @staticmethod
    def resize_1d_axis_coeff(
        coeff: jt.Float[np.ndarray, "ntor_plus_1"],
        ntor_new: int,
    ) -> jt.Float[np.ndarray, "ntor_new_plus_1"]:
        """Resizes a 1D magnetic-axis Fourier coefficient array to length ntor_new+1.

        Arrays shorter than ntor_new+1 are zero-padded (the omitted trailing
        coefficients are implicitly zero). Arrays longer than ntor_new+1 are
        truncated.

        Args:
            coeff: A 1D NumPy array of axis coefficients (length ntor+1).
            ntor_new: The new number of toroidal modes.

        Examples:
            >>> VmecInput.resize_1d_axis_coeff(np.array([1.0, 2.0]), ntor_new=3)
            array([1., 2., 0., 0.])
            >>> VmecInput.resize_1d_axis_coeff(np.array([1.0, 2.0, 3.0]), ntor_new=1)
            array([1., 2.])
        """
        assert ntor_new >= 0
        coeff = np.asarray(coeff, dtype=float).ravel()
        new_len = ntor_new + 1
        resized_coeff = np.zeros(new_len)
        n = min(coeff.size, new_len)
        resized_coeff[:n] = coeff[:n]
        return resized_coeff

    @staticmethod
    def resize_2d_coeff(
        coeff: jt.Float[np.ndarray, "mpol two_ntor_plus_one"],
        mpol_new: int,
        ntor_new: int,
    ) -> jt.Float[np.ndarray, "mpol_new two_ntor_new_plus_one"]:
        """Resizes a 2D NumPy array representing Fourier coefficients, padding with
        zeros or truncating as needed.

        Args:
            coeff: A NumPy array of shape (mpol, 2 * ntor + 1).
            mpol_new: The new number of poloidal modes.
            ntor_new: The new number of toroidal modes.

        Examples:
            >>> coeff = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
            >>> VmecInput.resize_2d_coeff(coeff, 3, 3)
            array([[ 0.,  1.,  2.,  3.,  4.,  5.,  0.],
                   [ 0.,  6.,  7.,  8.,  9., 10.,  0.],
                   [ 0.,  0.,  0.,  0.,  0.,  0.,  0.]])

            >>> VmecInput.resize_2d_coeff(coeff, 1, 1)
            array([[2., 3., 4.]])

            >>> VmecInput.resize_2d_coeff(coeff, 4, 1)
            array([[2., 3., 4.],
                   [7., 8., 9.],
                   [0., 0., 0.],
                   [0., 0., 0.]])
        """

        assert mpol_new >= 0
        assert ntor_new >= 0
        coeff = np.array(coeff)
        mpol, nmax = coeff.shape
        ntor = (nmax - 1) // 2
        assert nmax == 2 * ntor + 1

        new_nmax = 2 * ntor_new + 1
        resized_coeff = np.zeros((mpol_new, new_nmax))

        smaller_ntor = min(ntor, ntor_new)
        smaller_mpol = min(mpol, mpol_new)
        if mpol_new < mpol or ntor_new < ntor:
            logger.warning(
                f"Discarding coefficients because mpol={mpol} or ntor={ntor} "
                f"are smaller than mpol_new={mpol_new} or ntor_new={ntor_new}"
            )

        for m in range(smaller_mpol):
            for n in range(-smaller_ntor, smaller_ntor + 1):
                resized_coeff[m, n + ntor_new] = coeff[m, n + ntor]

        return resized_coeff

    def resize(self, mpol_new: int, ntor_new: int) -> None:
        """Resample this input in place to a new (mpol, ntor) Fourier resolution.

        An ``mpol``/``ntor`` continuation schedule keeps its length: the last entry
        becomes the new size and earlier entries are clamped to it.

        Boundary coefficients are zero-padded or truncated to match, discarding
        higher modes with a warning; see :meth:`resize_2d_coeff`. Axis
        coefficients are zero-padded or, when shrinking ntor, truncated with a
        warning.
        """

        def resize_axis(
            coeff: jt.Float[np.ndarray, "ntor_plus_1"],
        ) -> jt.Float[np.ndarray, "ntor_new_plus_1"]:
            new_len = ntor_new + 1
            if coeff.size > new_len:
                logger.warning(
                    f"Discarding axis coefficients because ntor={coeff.size - 1} "
                    f"is larger than ntor_new={ntor_new}"
                )
                coeff = coeff[:new_len]
            return self.resize_1d_axis_coeff(coeff, ntor_new)

        updated_fields: dict[str, typing.Any] = {}

        def resize_schedule(value: int | np.ndarray, new: int) -> int | np.ndarray:
            if isinstance(value, int):
                return new
            return np.append(np.minimum(value[:-1], new), new).astype(np.int64)

        updated_fields["mpol"] = resize_schedule(self.mpol, mpol_new)
        updated_fields["ntor"] = resize_schedule(self.ntor, ntor_new)
        updated_fields["rbc"] = self.resize_2d_coeff(
            np.asarray(self.rbc), mpol_new, ntor_new
        )
        updated_fields["zbs"] = self.resize_2d_coeff(
            np.asarray(self.zbs), mpol_new, ntor_new
        )
        updated_fields["raxis_c"] = resize_axis(self.raxis_c)
        updated_fields["zaxis_s"] = resize_axis(self.zaxis_s)

        if self.lasym:
            assert self.rbs is not None
            assert self.zbc is not None
            assert self.raxis_s is not None
            assert self.zaxis_c is not None
            updated_fields["rbs"] = self.resize_2d_coeff(
                np.asarray(self.rbs), mpol_new, ntor_new
            )
            updated_fields["zbc"] = self.resize_2d_coeff(
                np.asarray(self.zbc), mpol_new, ntor_new
            )
            updated_fields["raxis_s"] = resize_axis(self.raxis_s)
            updated_fields["zaxis_c"] = resize_axis(self.zaxis_c)

        for name, value in updated_fields.items():
            setattr(self, name, value)

    @staticmethod
    def from_file(input_file: str | Path) -> VmecInput:
        """Build a VmecInput from either a VMEC++ JSON input file or a classic INDATA
        file."""
        absolute_input_path = Path(input_file).resolve()

        # we call this in a temporary directory because it produces the file in the current working directory
        with (  # noqa: SIM117
            tempfile.TemporaryDirectory() as tmpdir,
            _util.change_working_directory_to(Path(tmpdir)),
        ):
            with ensure_vmecpp_input(absolute_input_path) as vmecpp_input_file:
                # `VmecINDATA` populates missing fields with default values, while `VmecInput` doesn't.
                # Therefore we use `VmecINDATA` here to read the user input, before validating the model
                vmecpp_indata = _vmecpp.VmecINDATA.from_file(vmecpp_input_file)
        # At this point all required fields are populated with user defined or default values.
        # Passing missing or extra fields to `VmecInput.model_validate` will otherwise raise an error.
        return VmecInput._from_cpp_vmecindata(vmecpp_indata)

    @staticmethod
    def _from_cpp_vmecindata(
        vmecindata: _vmecpp.VmecINDATA,
    ) -> VmecInput:
        # The VmecInput.model_validate() is strict in its data model, all fields need to be present and valid.
        # VmecInput does _not_ have any default values.
        vmec_input_dict = {
            attr_name: getattr(vmecindata, attr_name)
            for attr_name in own_model_fields(VmecInput)
        }
        vmec_input_dict["ns_array"] = vmec_input_dict["ns_array"].astype(np.int64)
        vmec_input_dict["niter_array"] = vmec_input_dict["niter_array"].astype(np.int64)

        return VmecInput.model_validate(vmec_input_dict)

    def _to_cpp_vmecindata(self) -> _vmecpp.VmecINDATA:
        cpp_indata = _vmecpp.VmecINDATA()

        # these are read-only in VmecINDATA to
        # guarantee consistency with mpol and ntor:
        # we can't set the attributes directly but we
        # can set their elements after calling _set_mpol_ntor.
        readonly_attrs = {
            "mpol",
            "ntor",
            "raxis_c",
            "zaxis_s",
            "raxis_s",
            "zaxis_c",
            "rbc",
            "zbs",
            "rbs",
            "zbc",
        }

        for attr in own_model_fields(VmecInput):
            if attr in readonly_attrs or attr in (
                "free_boundary_method",
                "iteration_style",
            ):
                continue  # these must be set separately
            setattr(cpp_indata, attr, getattr(self, attr))

        # Convert Python enum to C++ enum
        cpp_indata.free_boundary_method = getattr(
            _vmecpp.FreeBoundaryMethod, self.free_boundary_method.upper()
        )
        cpp_indata.iteration_style = getattr(
            _vmecpp.IterationStyle, self.iteration_style.upper()
        )

        # this also resizes the readonly_attrs
        cpp_indata._set_mpol_ntor(
            _final_resolution(self.mpol), _final_resolution(self.ntor)
        )
        for attr in readonly_attrs - {"mpol", "ntor"}:
            # now we can set the elements of the readonly_attrs
            value = getattr(self, attr)

            # Asymmetric fields are only populated when lasym==True
            # so we need to skip them for itemwise assignment
            if value is None:
                assert attr in {"rbs", "zbc", "zaxis_c", "raxis_s"}
                # All asymmetric fields should be initialized when lasym=True
                if cpp_indata.lasym:
                    msg = f"Field {attr} should not be None when lasym=True"
                    raise ValueError(msg)
                # Skip None values (don't try to assign them)
            else:
                # Check if non-None asymmetric fields are being set when lasym=False
                if (
                    attr in {"rbs", "zbc", "zaxis_c", "raxis_s"}
                    and not cpp_indata.lasym
                ):
                    msg = (
                        f"Cannot set asymmetric field '{attr}' when lasym=False. "
                        "Either set lasym=True or remove the asymmetric field."
                    )
                    raise ValueError(msg)
                getattr(cpp_indata, attr)[:] = value

        return cpp_indata

    # By default we want to write everything to JSON, so the the file is a
    # single source of truth without an implicit dependence on defaults.
    def to_json(self, **kwargs) -> str:
        """Serialize the object to JSON.

        Keyword Args:
            **kwargs: Additional keyword arguments to forward to the model_dump_json method.
        """

        return self.model_dump_json(**kwargs)

    def save(self, output_path: str | Path, **kwargs) -> None:
        json_serialized = self.to_json(**kwargs)
        output_path = Path(output_path)
        output_path.write_text(json_serialized)


# Fixed dimension of the profile inputs (i.e. pressure, iota, current)
preset = 21
# Fixed dimension of the auxiliary profile quantities (i.e. am_aux_f)
ndfmax = 101


def _lambda_on_full_grid(
    lambda_half: np.ndarray,
    xm: np.ndarray,
    phipf: np.ndarray,
) -> np.ndarray:
    """Invert the radial interpolation that writes lambda onto the half grid.

    Half-grid point j holds (w_out * lambda[j] + w_in * lambda[j - 1]) / 2, the
    weights being 1 for even m and the sqrt(s) ratios of the odd-m scaling
    otherwise; on the innermost interval the m <= 1 modes take both values from
    surface 1 and the higher modes vanish on the axis.
    """
    ns = lambda_half.shape[1]
    if ns < 2:
        return np.zeros_like(lambda_half)

    sqrt_s_full = np.sqrt(np.arange(ns, dtype=float) / (ns - 1.0))
    sqrt_s_half = np.sqrt((np.arange(ns - 1, dtype=float) + 0.5) / (ns - 1.0))
    sqrt_s_inner = np.concatenate([sqrt_s_full[1:2], sqrt_s_full[1:-1]])
    odd = (xm.astype(int) % 2 == 1)[:, np.newaxis]
    w_out = np.where(odd, sqrt_s_half / sqrt_s_full[1:], 1.0)
    w_in = np.where(odd, sqrt_s_half / sqrt_s_inner, 1.0)

    lambda_full = np.zeros_like(lambda_half)
    w_axis = np.where(xm <= 1, w_in[:, 0], 0.0)
    lambda_full[:, 1] = 2.0 * lambda_half[:, 1] / (w_out[:, 0] + w_axis)
    for j in range(2, ns):
        lambda_full[:, j] = (
            2.0 * lambda_half[:, j] - w_in[:, j - 1] * lambda_full[:, j - 1]
        ) / w_out[:, j - 1]

    # the axis value of the m = 0 modes is not represented on the half grid
    if ns > 2 and phipf[0] != 0.0:
        m_zero = xm == 0
        lambda_full[m_zero, 0] = (
            2.0 * lambda_full[m_zero, 1] * phipf[1] - lambda_full[m_zero, 2] * phipf[2]
        ) / phipf[0]

    return lambda_full


# NOTE: in the future we want to change the C++ WOutFileContents layout so that it
# matches the classic Fortran one, so most of the compatibility layer here could
# disappear.
class VmecWOut(BaseModelWithNumpy):
    """Python equivalent of a VMEC "wout file".

    VmecWOut exposes the layout that SIMSOPT expects.
    The ``save`` method produces a NetCDF file compatible with SIMSOPT/Fortran VMEC ``wout.nc``.
    """

    # We use alias names to map to the wout keys, when they differ from the variable
    # names in Python (e.g. lasym__logical__ instead of lasym). Accept both the
    # Python names and the wout aliases when validating.
    model_config = pydantic.ConfigDict(
        validate_by_alias=True,
        validate_by_name=True,
        serialize_by_alias=False,
        # Allow for variables in the wout file even if VMEC++ doesn't use them.
        extra="allow",
    )

    _CPP_WOUT_SPECIAL_HANDLING: typing.ClassVar[list[str]] = [
        # Free-boundary-only fields (None when lfreeb=False)
        "potvac",
        "xmpot",
        "xnpot",
        # Asymmetric-only fields (None when lasym=False)
        "raxis_cs",
        "zaxis_cc",
        "rmns",
        "zmnc",
        "lmnc_full",
        "bsubsmnc",
        # Asymmetric half-grid 2D arrays (None when lasym=False)
        "lmnc",
        "gmns",
        "bmns",
        "bsubumns",
        "bsubvmns",
        "bsupumns",
        "bsupvmns",
        "currumns",
        "currvmns",
    ]
    """If quantities are not exactly the same in C++ WoutFileContents and this class,
    add them to this list and implement the conversion logic in _to_cpp_wout and
    _from_cpp_wout (e.g. different naming, storage order).

    TODO(jurasic) homogenize the two so this list can disappear.
    """

    input_extension: typing.Annotated[str, pydantic.Field(max_length=100)] = ""
    """File extension of the input file."""

    ier_flag: int
    """Status code indicating success or problems during the VMEC++ run.

    See the ``reason`` property for a human-readable description.
    """

    @property
    def reason(self) -> str:
        return {
            0: "normal termination: converged, or returned without convergence because return_outputs_even_if_not_converged was set",
            1: "initially bad Jacobian",
            2: "stopped by the iteration callback before convergence",
            3: "NCURR_NE_1_BLOAT_NE_1",
            4: "Jacobian reset 75 times, the geometry isn't well defined",
            5: "unrecoverable error: a physical inconsistency in the MHD model, such as a degenerate flux-surface geometry or a free-boundary current mismatch, with no retry strategy",
            8: "NS array must not be all zeroes",
            9: "miscellaneous error, can happen in mgrid_mod",
            10: "vacuum VMEC and ITOR mismatch",
            11: "ftolv termination condition satisfied",
        }.get(self.ier_flag, "unknown error")

    nfp: int
    """Number of toroidal field periods."""

    ns: int
    """Number of radial grid points (=number of flux surfaces)."""

    mpol: int
    """Number of poloidal Fourier modes."""

    ntor: int
    """Number of toroidal Fourier modes."""

    mnmax: int
    """Number of Fourier coefficients for the state vector."""

    mnmax_nyq: int
    """Number of Fourier coefficients for the Nyquist-quantities."""

    # Serialized as int in the wout file under a different name
    lasym: typing.Annotated[
        bool,
        pydantic.PlainSerializer(int),
        pydantic.BeforeValidator(bool),
        pydantic.Field(alias="lasym__logical__"),
    ]
    """Flag indicating non-stellarator-symmetry.

    Non-stellarator symmetric fields are only populated if this is True.
    """

    lfreeb: typing.Annotated[
        bool,
        pydantic.PlainSerializer(int),
        pydantic.BeforeValidator(bool),
        pydantic.Field(alias="lfreeb__logical__"),
    ]
    """Flag indicating free-boundary computation."""

    lrfp: typing.Annotated[
        bool,
        pydantic.PlainSerializer(int),
        pydantic.BeforeValidator(bool),
        pydantic.Field(alias="lrfp__logical__", default=False),
    ]
    """Flag indicating reversed-field pinch configuration."""

    wb: FloatOrJax
    """Magnetic energy: volume integral of `|B|^2/(2 mu0)`."""

    wp: FloatOrJax
    """Kinetic energy: volume integral of `p`."""

    rmax_surf: FloatOrJax
    """Maximum ``R`` on the plasma boundary over all grid points."""

    rmin_surf: FloatOrJax
    """Minimum ``R`` on the plasma boundary over all grid points."""

    zmax_surf: FloatOrJax
    """Maximum ``Z`` on the plasma boundary over all grid points."""

    aspect: FloatOrJax
    """Aspect ratio (major radius over minor radius) of the plasma boundary."""
    betapol: FloatOrJax
    r"""Poloidal plasma beta.

    The ratio of the total thermal energy of the plasma to the total poloidal magnetic
    energy. :math:`\beta = W_{th} / W_{B_\theta} = \int p\, dV / \left( \int B_\theta^2
    / (2 \mu_0)\, dV \right )`
    """

    betator: FloatOrJax
    r"""Toroidal plasma beta.

    The ratio of the total thermal energy of the plasma to the total toroidal magnetic
    energy. :math:`\beta = W_{th} / W_{B_\phi} = \int p\, dV / \left( \int B_\phi^2 / (2
    \mu_0)\, dV \right )`
    """

    betaxis: FloatOrJax
    """Plasma beta on the magnetic axis."""

    b0: FloatOrJax
    """Toroidal magnetic flux density from poloidal current and magnetic axis position
    at ``phi=0``."""

    rbtor0: FloatOrJax
    """Poloidal ribbon current at the axis."""

    rbtor: FloatOrJax
    """Poloidal ribbon current at the plasma boundary."""

    IonLarmor: FloatOrJax
    """Larmor radius of plasma ions."""

    ctor: FloatOrJax
    """Net toroidal plasma current."""

    Aminor_p: FloatOrJax
    """Minor radius of the plasma."""

    Rmajor_p: FloatOrJax
    """Major radius of the plasma."""

    volume: typing.Annotated[FloatOrJax, pydantic.Field(alias="volume_p")]
    """Plasma volume."""

    fsqr: FloatOrJax
    """Invariant force residual of the force on ``R`` at end of the run."""

    fsqz: FloatOrJax
    """Invariant force residual of the force on ``Z`` at end of the run."""

    fsql: FloatOrJax
    """Invariant force residual of the force on ``lambda`` at end of the run."""

    ftolv: FloatOrJax
    """Force tolerance value used to determine convergence."""

    # Default initialized so reading stays backwards compatible pre v0.4.0
    itfsq: int = 0
    """Number of force-balance iterations after which the run terminated."""

    phipf: jt.Float[NpOrJax, "n_surfaces"]
    """Radial derivative of enclosed toroidal magnetic flux ``phi'`` on the full-
    grid."""

    # Defaulted for backwards compatibility with old wout files
    chipf: jt.Float[NpOrJax, "n_surfaces"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Radial derivative of enclosed poloidal magnetic flux ``chi'`` on the full-
    grid."""

    jcuru: jt.Float[NpOrJax, "n_surfaces"]
    """Radial derivative of enclosed poloidal current on full-grid."""

    jcurv: jt.Float[NpOrJax, "n_surfaces"]
    """Radial derivative of enclosed toroidal current on full-grid."""

    # Default initialized so reading stays backwards compatible pre v0.4.0
    fsqt: jt.Float[NpOrJax, "time"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Evolution of the total force residual along the run.

    This is the sum of ``force_residual_r``, ``force_residual_z``, and ``force_residual_lambda``.
    """

    force_residual_r: jt.Float[NpOrJax, "time"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Evolution of the r radial force residual along the run."""

    force_residual_z: jt.Float[NpOrJax, "time"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Evolution of the z vertical force residual along the run."""

    force_residual_lambda: jt.Float[NpOrJax, "time"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Evolution of the lambda force residual along the run."""

    delbsq: jt.Float[NpOrJax, "time"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Evolution of the force residual at the vacuum boundary along the run."""

    lcfs_force: jt.Float[NpOrJax, "time"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Evolution of the normalized squared R and Z force residuals on the LCFS."""

    restart_reason_timetrace: typing.Annotated[
        jt.Int[NpOrJax, "time"],
        pydantic.Field(alias="restart_reasons"),
        pydantic.BeforeValidator(lambda x: np.array(x).astype(np.int64)),
    ] = pydantic.Field(default_factory=lambda: np.array([], dtype=np.int64))
    """Internal restart reasons at each step along the run.  (debugging quantity).

    Use the ``restart_reasons`` field to access a more readable enum version of this
    instead of integer status codes.
    """

    wdot: jt.Float[NpOrJax, "time"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    """Evolution of the MHD energy decay along the run."""

    jdotb: jt.Float[NpOrJax, "n_surfaces"]
    r"""Flux-surface-averaged :math:`\langle j \cdot B \rangle` on full-grid."""

    bdotb: jt.Float[NpOrJax, "n_surfaces"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    r"""Flux-surface-averaged :math:`\langle B \cdot B \rangle` on full-grid."""

    bdotgradv: jt.Float[NpOrJax, "n_surfaces"]
    r"""Flux-surface-averaged toroidal magnetic field component :math:`B \cdot \nabla v`
    on full-grid."""

    DMerc: jt.Float[NpOrJax, "n_surfaces"]
    """Full Mercier stability criterion on the full-grid."""

    equif: jt.Float[NpOrJax, "n_surfaces"]
    """Radial force balance residual on full-grid."""

    potvac: jt.Float[NpOrJax, "mnpd"] | None = None
    """Fourier coefficients of Nestor's scalar magnetic potential, ``sin(mu - nv)``
    followed by ``cos(mu - nv)``. ``None`` for a fixed-boundary run."""

    xmpot: SerializeIntAsFloat[jt.Int[NpOrJax, "mn_mode_pot"]] | None = None
    """Poloidal mode numbers ``m`` for the ``potvac`` coefficients.

    ``None`` for a
    fixed-boundary run.
    """

    xnpot: SerializeIntAsFloat[jt.Int[NpOrJax, "mn_mode_pot"]] | None = None
    """Toroidal mode numbers times number of toroidal field periods ``n * nfp`` for the
    ``potvac`` coefficients.

    ``None`` for a fixed-boundary run.
    """

    # In wout these are stored as float64, although they only take integer values.
    xm: SerializeIntAsFloat[jt.Int[NpOrJax, "mn_mode"]]
    """Poloidal mode numbers ``m`` for the Fourier coefficients in the state vector."""

    xn: SerializeIntAsFloat[jt.Int[NpOrJax, "mn_mode"]]
    """Toroidal mode numbers times number of toroidal field periods ``n * nfp`` for the
    Fourier coefficients in the state vector."""

    xm_nyq: SerializeIntAsFloat[jt.Int[NpOrJax, "mn_mode_nyq"]]
    """Poloidal mode numbers ``m`` for the Fourier coefficients in the Nyquist-
    quantities."""

    xn_nyq: SerializeIntAsFloat[jt.Int[NpOrJax, "mn_mode_nyq"]]
    """Toroidal mode numbers times number of toroidal field periods ``n * nfp`` for the
    Fourier coefficients in the Nyquist-quantities."""

    mass: jt.Float[NpOrJax, "n_surfaces"]
    """Plasma mass profile ``m`` on half-grid."""

    buco: jt.Float[NpOrJax, "n_surfaces"]
    """Profile of enclosed toroidal current ``I`` on half-grid."""

    bvco: jt.Float[NpOrJax, "n_surfaces"]
    """Profile of enclosed poloidal ribbon current ``G`` on half-grid."""

    phips: jt.Float[NpOrJax, "n_surfaces"]
    """Radial derivative of enclosed toroidal magnetic flux ``phi'`` on the half-
    grid."""

    bmnc: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"]
    """Fourier coefficients (cos) of the magnetic field strength ``|B|`` on the half-
    grid."""

    gmnc: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"]
    r"""Fourier coefficients (cos) of the Jacobian :math:`\sqrt{g}` on the half-grid."""

    bsubumnc: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"]
    r"""Fourier coefficients (cos) of the covariant magnetic field component
    :math:`B_{\theta}` on the half-grid."""

    bsubvmnc: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"]
    r"""Fourier coefficients (cos) of the covariant magnetic field component
    :math:`B_{\phi}` on the half-grid."""

    bsubsmns: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"]
    """Fourier coefficients (sin) of the covariant magnetic field component
    :math:`B_{s}` on the full-grid; Fortran VMEC 8.52 writes the half-grid array."""

    bsupumnc: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"]
    r"""Fourier coefficients (cos) of the contravariant magnetic field component
    :math:`B^{\theta}` on the half-grid."""

    bsupvmnc: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"]
    r"""Fourier coefficients (cos) of the contravariant magnetic field component
    :math:`B^{\phi}` on the half-grid."""

    # Defaulted for backwards compatibility with old wout files
    currumnc: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    r"""Fourier coefficients (cos) of :math:`\sqrt{g} J^{\theta}` on the full-grid.

    Evaluate the cosine series with ``xm_nyq * theta - xn_nyq * zeta``, add
    the sine series from ``currumns`` when present, then divide by the Jacobian
    :math:`\sqrt{g}` at the same points to obtain :math:`J^{\theta}`. ``xn_nyq``
    already includes ``nfp``. These coefficients include the factor :math:`1/\mu_0`;
    do not divide by :math:`\mu_0` again. Prefer these exported currents when
    computing current-dependent quantities.

    At an interior full-grid index ``j``, the matching Jacobian is obtained by
    averaging half-grid Fourier coefficients at columns ``j`` and ``j + 1``
    of ``gmnc`` and, when present, ``gmns``. Axis and boundary currents are
    extrapolated values.

    Consumers rebuilding currents from covariant B must use the same radial
    derivative as VMEC++. With ``lbsubs=True``, the full-grid B_s is paired with
    the sqrt(s)-regularized odd-m derivative of B_u and B_v. For either component
    Q, write ``Q = sqrt(s) * q`` for odd m and evaluate at interior surface j::

        h = 1 / (ns - 1)
        s = j * h
        q_inner = Q[j] / sqrt((j - 0.5) * h)
        q_outer = Q[j + 1] / sqrt((j + 0.5) * h)
        dQ_ds = sqrt(s) * (q_outer - q_inner) / h
        dQ_ds += (q_inner + q_outer) / (4 * sqrt(s))

    Here Q is one Fourier coefficient across the stored half-grid columns;
    apply this to both sine and cosine coefficients. Even m uses the ordinary
    difference ``(Q[j + 1] - Q[j]) / h``. Angular derivatives of B_s use the
    Fourier basis. The same rule applies to other calculations combining these
    radial derivatives with B_s. Plain odd-m differences break the cancellation
    at the axis and can produce a spurious current growing as :math:`h^{-1/2}`
    under radial refinement.
    """

    # Defaulted for backwards compatibility with old wout files
    currvmnc: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    r"""Fourier coefficients (cos) of :math:`\sqrt{g} J^{\zeta}` on the full-grid.

    Reconstruct with ``xm_nyq``, ``xn_nyq``, and the sine partner ``currvmns``,
    then divide by the full-grid Jacobian. The physical toroidal current density
    is :math:`J_{\phi} = R J^{\zeta}` in A/m^2. The factor :math:`1/\mu_0` is
    already included. See ``currumnc`` for Jacobian interpolation and the required
    sqrt(s)-regularized odd-m derivative when rebuilding currents from B_s,
    B_u, and B_v.
    """

    rmnc: jt.Float[NpOrJax, "mn_mode n_surfaces"]
    """Fourier coefficients (cos) for ``R`` of the geometry of the flux surfaces on the
    full- grid."""

    zmns: jt.Float[NpOrJax, "mn_mode n_surfaces"]
    """Fourier coefficients (sin) for ``Z`` of the geometry of the flux surfaces on the
    full- grid."""

    lmns: jt.Float[NpOrJax, "mn_mode n_surfaces"]
    """Fourier coefficients (sin) for ``lambda`` stream function on the half-grid."""

    lmns_full: jt.Float[NpOrJax, "mn_mode n_surfaces"]
    """Fourier coefficients (sin) for ``lambda`` stream function on the full-grid.

    This quantity is VMEC++ specific and required for hot-restart to work properly. We
    store it with the Fortran convention for the order of the dimensions for consistency
    with lmns.
    """

    rmns: jt.Float[NpOrJax, "mn_mode n_surfaces"] | None = None
    """Fourier coefficients (sin) for `R` of the geometry of the flux surfaces on the
    full-grid; non-stellarator-symmetric."""

    zmnc: jt.Float[NpOrJax, "mn_mode n_surfaces"] | None = None
    """Fourier coefficients (cos) for `Z` of the geometry of the flux surfaces on the
    full-grid; non-stellarator-symmetric."""

    lmnc: jt.Float[NpOrJax, "mn_mode n_surfaces"] | None = None
    """Fourier coefficients (cos) for `lambda` stream function on the half-grid; non-
    stellarator-symmetric."""

    lmnc_full: jt.Float[NpOrJax, "mn_mode n_surfaces"] | None = None
    """Fourier coefficients (cos) for `lambda` stream function on the full-grid; non-
    stellarator-symmetric.

    This quantity is VMEC++ specific and required for hot-restart to work properly. We
    store it with the Fortran convention for the order of the dimensions for consistency
    with lmnc. Only populated when lasym=True (non-stellarator-symmetric
    configurations).
    """

    gmns: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] | None = None
    r"""Fourier coefficients (sin) of the Jacobian :math:`\sqrt{g}` on the half-grid;
    non-stellarator-symmetric."""

    bmns: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] | None = None
    """Fourier coefficients (sin) of the magnetic field strength ``|B|`` on the half-
    grid; non-stellarator-symmetric."""

    bsubumns: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] | None = None
    r"""Fourier coefficients (sin) of the covariant magnetic field component
    :math:`B_{\theta}` on the half-grid; non-stellarator-symmetric."""

    bsubvmns: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] | None = None
    r"""Fourier coefficients (sin) of the covariant magnetic field component
    :math:`B_{\phi}` on the half-grid; non-stellarator-symmetric."""

    bsubsmnc: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] | None = None
    """Fourier coefficients (cos) of the covariant magnetic field component
    :math:`B_{s}` on the full-grid; non-stellarator-symmetric."""

    bsupumns: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] | None = None
    r"""Fourier coefficients (sin) of the contravariant magnetic field component
    :math:`B^{\theta}` on the half-grid; non-stellarator-symmetric."""

    bsupvmns: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] | None = None
    r"""Fourier coefficients (sin) of the contravariant magnetic field component
    :math:`B^{\phi}` on the half-grid; non-stellarator-symmetric."""

    currumns: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] | None = None
    r"""Fourier coefficients (sin) of :math:`\sqrt{g} J^{\theta}` on the full-grid; non-
    stellarator-symmetric.

    Use together with ``currumnc`` as described there.
    """

    currvmns: jt.Float[NpOrJax, "mn_mode_nyq n_surfaces"] | None = None
    r"""Fourier coefficients (sin) of :math:`\sqrt{g} J^{\zeta}` on the full-grid; non-
    stellarator-symmetric.

    Use together with ``currvmnc`` as described there.
    """

    pcurr_type: ProfileType
    """Parametrization of toroidal current profile (copied from input)."""

    pmass_type: ProfileType
    """Parametrization of mass/pressure profile (copied from input)."""

    piota_type: ProfileType
    """Parametrization of iota profile (copied from input)."""

    am: ProfileCoeffType[jt.Float[NpOrJax, "_preset"]]
    """Mass/pressure profile coefficients (copied from input)."""

    ac: ProfileCoeffType[jt.Float[NpOrJax, "_preset"]]
    """Enclosed toroidal current profile coefficients (copied from input)."""

    ai: ProfileCoeffType[jt.Float[NpOrJax, "_preset"]]
    """Iota profile coefficients (copied from input)."""

    am_aux_s: AuxSType[jt.Float[NpOrJax, "_ndfmax"]]
    """Spline mass/pressure profile: knot locations in ``s`` (copied from input)."""

    am_aux_f: AuxFType[jt.Float[NpOrJax, "_ndfmax"]]
    """Spline mass/pressure profile: values at knots (copied from input)."""

    ac_aux_s: AuxSType[jt.Float[NpOrJax, "_ndfmax"]]
    """Spline toroidal current profile: knot locations in ``s`` (copied from input)."""

    ac_aux_f: AuxFType[jt.Float[NpOrJax, "_ndfmax"]]
    """Spline toroidal current profile: values at knots (copied from input)."""

    ai_aux_s: AuxSType[jt.Float[NpOrJax, "_ndfmax"]]
    """Spline iota profile: knot locations in ``s`` (copied from input)."""

    ai_aux_f: AuxFType[jt.Float[NpOrJax, "_ndfmax"]]
    """Spline iota profile: values at knots (copied from input)."""

    gamma: FloatOrJax
    r"""Adiabatic index :math:`\gamma` (copied from input)."""

    mgrid_file: typing.Annotated[str, pydantic.Field(max_length=200)]
    """Full path for vacuum Green's function data (copied from input)."""

    nextcur: int = 0
    """Number of external coil currents."""

    extcur: typing.Annotated[
        jt.Float[NpOrJax, "ext_current"],
        pydantic.BeforeValidator(lambda x: x if np.shape(x) != () else np.array([])),
        pydantic.WrapSerializer(
            lambda x, handler, _: (
                netCDF4.default_fillvals["f8"]
                if isinstance(x, (np.ndarray, list)) and np.shape(x) == (0,)
                else handler(x)
            )
        ),
    ]
    """Coil currents in A.

    for free-boundary runs, ``extcur`` has shape `(nextcur,)`
    for fixed-boundary it is a scalar float `extcur=nan`
    """

    mgrid_mode: MgridModeType
    """Indicates if the mgrid file was normalized to unit currents ("S") or not
    ("R")."""

    iotas: jt.Float[NpOrJax, "n_surfaces"]
    r"""Rotational transform :math:`\iota` on the half-grid."""

    iotaf: jt.Float[NpOrJax, "n_surfaces"]
    r"""Rotational transform :math:`\iota` on the full-grid."""

    betatotal: FloatOrJax
    r"""Total plasma beta.

    The ratio of the total thermal energy of the plasma to the total magnetic energy.

    :math:`\beta = W_{th} / W_B = \int p\, dV / \left( \int B^2 / (2 \mu_0)\, dV \right
    )`
    """

    raxis_cc: jt.Float[NpOrJax, "ntor_plus_1"]
    """Fourier coefficients of :math:`R(phi)` of the magnetic axis geometry."""

    zaxis_cs: jt.Float[NpOrJax, "ntor_plus_1"]
    """Fourier coefficients of :math:`Z(phi)` of the magnetic axis geometry."""

    raxis_cs: jt.Float[NpOrJax, "ntor_plus_1"] | None = None
    """Fourier coefficients of :math:`R(phi)` of the magnetic axis geometry; non-
    stellarator-symmetric."""

    zaxis_cc: jt.Float[NpOrJax, "ntor_plus_1"] | None = None
    """Fourier coefficients of :math:`Z(phi)` of the magnetic axis geometry; non-
    stellarator-symmetric."""

    vp: jt.Float[NpOrJax, "n_surfaces"]
    r"""Differential volume :math:`V' = \frac{\partial V}{\partial s}` on half-grid."""

    presf: jt.Float[NpOrJax, "n_surfaces"]
    """Kinetic pressure ``p`` on the full-grid."""

    pres: jt.Float[NpOrJax, "n_surfaces"]
    """Kinetic pressure ``p`` on the half-grid."""

    phi: jt.Float[NpOrJax, "n_surfaces"]
    r"""Enclosed toroidal magnetic flux :math:`\phi` on the full-grid."""

    signgs: int
    """Sign of the Jacobian of the coordinate transform between flux coordinates and
    cylindrical coordinates."""

    volavgB: FloatOrJax
    """Volume-averaged magnetic field strength."""

    # Defaulted for backwards compatibility with old wout files.
    q_factor: jt.Float[NpOrJax, "n_surfaces"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    r"""Safety factor :math:`q = 1/\iota` on the full-grid."""

    # Defaulted for backwards compatibility with old wout files.
    chi: jt.Float[NpOrJax, "n_surfaces"] = pydantic.Field(
        default_factory=lambda: np.array([])
    )
    r"""Enclosed poloidal magnetic flux :math:`\chi` on the full-grid."""

    specw: jt.Float[NpOrJax, "n_surfaces"]
    """Spectral width ``M`` on the full-grid."""

    over_r: jt.Float[NpOrJax, "n_surfaces"]
    r"""``<\tau / R> / V'`` on half-grid.

    :math:`\left\langle \frac{\tau}{R} \right\rangle / V'`
    """

    DShear: jt.Float[NpOrJax, "n_surfaces"]
    """Mercier stability criterion contribution due to magnetic shear."""

    DWell: jt.Float[NpOrJax, "n_surfaces"]
    """Mercier stability criterion contribution due to magnetic well."""

    DCurr: jt.Float[NpOrJax, "n_surfaces"]
    """Mercier stability criterion contribution due to plasma currents."""

    DGeod: jt.Float[NpOrJax, "n_surfaces"]
    """Mercier stability criterion contribution due to geodesic curvature."""

    niter: int
    """Number of force-balance iterations taken to converge."""

    beta_vol: jt.Float[NpOrJax, "n_surfaces"]
    """Flux-surface averaged plasma beta on half-grid."""

    version_: FloatOrJax
    """Version number of VMEC, that this VMEC++ wout file is compatible with.

    Some codes change how they interpret values in the wout file depending on this
    number. (E.g. COBRAVMEC checks if >6 or not)
    """

    @property
    def volume_p(self):
        """The attribute is called volume_p in the Fortran wout file, while
        simsopt.mhd.Vmec.wout uses volume.

        We expose both.
        """
        return self.volume

    @property
    def lasym__logical__(self):
        """This is how the attribute is called in the Fortran wout file."""
        return self.lasym

    @property
    def lfreeb__logical__(self):
        """This is how the attribute is called in the Fortran wout file."""
        return self.lfreeb

    @property
    def lrfp__logical__(self):
        """This is how the attribute is called in the Fortran wout file."""
        return self.lrfp

    @property
    def restart_reasons(self) -> list[tuple[int, RestartReason]]:
        """Get the restart reasons as a list of tuples.

        Each tuple contains the iteration number and the reason for the restart.
        """
        return [
            (i, RestartReason(reason))
            for i, reason in enumerate(self.restart_reason_timetrace)
            if reason != 1  # skip the "no restart" reason
        ]

    def save(self, out_path: str | Path) -> None:
        """Save contents in NetCDF3 format, e.g. ``wout.nc``.

        This is the format used by Fortran VMEC implementations and the one expected by
        SIMSOPT.
        """
        out_path = Path(out_path)
        # protect against possible confusion between the C++ WOutFileContents::Save
        # and this method
        if out_path.suffix == ".h5":
            msg = (
                "You called `save` on a VmecWOut object: this produces a NetCDF3 "
                "file, but you specified an output file name ending in '.h5', which "
                "suggests an HDF5 output was expected. Please change output filename "
                "suffix."
            )
            raise ValueError(msg)

        # Write to a temporary file in the target directory and atomically move
        # it into place at the end, so that a failed save never leaves a
        # partial wout file behind at out_path.
        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=out_path.parent, prefix=out_path.name + ".", suffix=".tmp"
        )
        os.close(tmp_fd)
        try:
            self._save_to_netcdf3(tmp_name)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        Path(tmp_name).replace(out_path)

    def _save_to_netcdf3(self, out_path: str | Path) -> None:
        """Write the NetCDF3 wout representation of this object to out_path."""
        with netCDF4.Dataset(out_path, "w", format="NETCDF3_CLASSIC") as fnc:
            # create dimensions (in the same order as VMEC2000)
            # Dimensions that are not in use yet, written for compatibility.
            # mn_mode_pot is sized from xmpot when a free-boundary run writes it.
            fnc.createDimension("current_label", 30)
            fnc.createDimension("dim_00006", 6)

            # For some dimension names, we chose a different naming convention,
            # which we consider clearer. Here we translate them to the standard
            # wout equivalents, for compatibility.
            map_dimension_names = {
                "ntor_plus_1": "n_tor",
                "n_surfaces": "radius",
            }

            # Convert VmeWOut to its NetCDF3 compatible representation
            # (wout compatible names and datatypes)
            dumped_fields = self.model_dump(by_alias=True, exclude={_DAPPER_TYPE_FIELD})

            # Make a dictionary of alias names to field info, from
            # model_fields (dictionary of non-alias names)
            alias_field_infos = {
                (
                    field_info.alias if field_info.alias is not None else field
                ): field_info
                for field, field_info in own_model_fields(VmecWOut).items()
            }
            # jaxtyping does not expose a stable public API for dimension marker
            # types. Older versions expose `_AnonymousDim`, while newer versions
            # expose `_anonymous_dim` (instance). Resolve both for compatibility.
            array_types = getattr(jt, "_array_types", None)
            named_dim_type = (
                getattr(array_types, "_NamedDim", None)
                if array_types is not None
                else None
            )
            anonymous_dim_type = (
                getattr(array_types, "_AnonymousDim", None)
                if array_types is not None
                else None
            )
            if anonymous_dim_type is None and array_types is not None:
                anonymous_dim_instance = getattr(array_types, "_anonymous_dim", None)
                if anonymous_dim_instance is not None:
                    anonymous_dim_type = type(anonymous_dim_instance)

            # Operates under the assumption that the order of the fields in
            # model_fields and model_dump are the same.
            for field, value in dumped_fields.items():
                field_type = type(value)
                # None for extra fields
                field_info = alias_field_infos.get(field)

                if field_type is int:
                    fnc.createVariable(field, np.int32)
                    fnc[field][:] = value
                elif field_type is float:
                    fnc.createVariable(field, np.float64)
                    fnc[field][:] = value
                elif field_type is str:
                    if field_info and len(field_info.metadata) > 0:
                        # Find the max_length metadata for the dimension annotation
                        # TODO(jurasic) this assumes that the first metadata is the
                        # max_length, could be generalized
                        max_len = field_info.metadata[0].max_length
                    else:
                        # No max_length metadata, dynamic length
                        max_len = len(value)
                    dim_name = f"dim_{max_len:05d}"
                    # Create the dimension if it doesn't exist yet
                    if dim_name not in fnc.dimensions:
                        fnc.createDimension(dim_name, (max_len))

                    string_variable = fnc.createVariable(field, "S1", (dim_name,))

                    # Put the string in the format netCDF3 requires. Don't know what to say.
                    padded_value_as_array = np.array(
                        value.encode(encoding="ascii").ljust(max_len)
                    )
                    padded_value_as_netcdf3_compatible_chararray = np.frombuffer(
                        padded_value_as_array, dtype="S1"
                    )
                    string_variable[:] = padded_value_as_netcdf3_compatible_chararray
                elif value is None:
                    # Skip None values (e.g., asymmetric arrays when lasym=False)
                    continue
                elif isinstance(value, (np.ndarray, list, jt.Array)):
                    value_array = np.array(value)
                    # Fallback to default dimension names like dim_00001, dim_00002, etc.
                    shape_string = tuple(
                        [f"dim_{dim:05d}" for dim in value_array.shape]
                    )
                    # Array fields are annotated as `jt.Float[NpOrJax, ...]`,
                    # which jaxtyping expands to a union of one array type per
                    # backend, and asymmetric arrays additionally as `... | None`;
                    # unwrap such unions to recover a jaxtyping array annotation
                    # that carries the dimension names.
                    annotation = (
                        field_info.annotation if field_info is not None else None
                    )
                    if typing.get_origin(annotation) in (
                        typing.Union,
                        types.UnionType,
                    ):
                        non_none_args = [
                            arg
                            for arg in typing.get_args(annotation)
                            if arg is not type(None)
                        ]
                        if all(
                            isinstance(arg, type)
                            and issubclass(arg, jt.AbstractArray)
                            and arg.dim_str == non_none_args[0].dim_str
                            for arg in non_none_args
                        ):
                            non_none_args = non_none_args[:1]
                        annotation = (
                            non_none_args[0] if len(non_none_args) == 1 else None
                        )
                    # Pydantic strips Annotated for a bare field, but not when it
                    # sits inside a union, as in `SerializeIntAsFloat[...] | None`.
                    if typing.get_origin(annotation) is typing.Annotated:
                        annotation = typing.get_args(annotation)[0]
                    if (
                        annotation is not None
                        and isinstance(annotation, type)
                        and issubclass(annotation, jt.AbstractArray)
                    ):
                        # Extract the dimension names used for NetCDF wout when available
                        annotation_dim_names = annotation.dim_str.split()
                        inferred_shape: list[str] = []
                        for dim, dim_default_name, annotation_dim_name in zip(
                            annotation.dims,
                            shape_string,
                            annotation_dim_names,
                            strict=True,
                        ):
                            dim_name: str | None = None
                            if named_dim_type is not None and isinstance(
                                dim, named_dim_type
                            ):
                                dim_name = str(dim.name).lstrip("_")
                            elif (
                                anonymous_dim_type is not None
                                and isinstance(dim, anonymous_dim_type)
                                and annotation_dim_name.startswith("_")
                            ):
                                dim_name = annotation_dim_name.lstrip("_")
                            inferred_shape.append(
                                map_dimension_names.get(dim_name, dim_name)
                                if dim_name is not None
                                else dim_default_name
                            )
                        shape_string = tuple(inferred_shape)

                    for dim_name, dim_size in zip(
                        shape_string, value_array.shape, strict=True
                    ):
                        if dim_name not in fnc.dimensions:
                            fnc.createDimension(dim_name, dim_size)

                    dtype = value_array.dtype
                    if np.issubdtype(dtype, np.integer):
                        # wout format uses 32 bit integers, Python uses 64 bit by default
                        dtype = np.int32

                    if len(shape_string) == 0:
                        # Scalar value, no dimensions
                        fnc.createVariable(field, dtype)
                        fnc[field][:] = value_array
                    elif len(shape_string) == 1:
                        fnc.createVariable(field, dtype, shape_string)
                        # Slice arrays that are padded in wout and unpadded in VMEC++
                        fnc[field][: len(value_array)] = value_array
                    elif len(shape_string) == 2:
                        # 2D arrays are transposed in Fortran, also reverse the dimension order
                        fnc.createVariable(field, dtype, shape_string[::-1])
                        fnc[field][:] = value_array.T
                    else:
                        msg = f"Field {field} has an unsupported shape: {shape_string}"
                        raise ValueError(msg)
                else:
                    msg = (
                        f"Field {field} has an unsupported type: {field_type}. "
                        "Please report this to the developers."
                    )
                    raise ValueError(msg)

    @staticmethod
    def _from_cpp_wout(cpp_wout: _vmecpp.VmecppWOut) -> VmecWOut:
        attrs = {}

        # These attributes are the same in VMEC++ and in Fortran VMEC
        for field in own_model_fields(VmecWOut):
            if field not in VmecWOut._CPP_WOUT_SPECIAL_HANDLING:
                attrs[field] = getattr(cpp_wout, field)

        # The vacuum potential and its mode numbers exist only for a
        # free-boundary run; the C++ side leaves them empty otherwise.
        for field in ["potvac", "xmpot", "xnpot"]:
            value = getattr(cpp_wout, field)
            attrs[field] = value if len(value) > 0 else None

        # Asymmetric attributes are only populated when lasym=True
        # All of them are defaulted to None when lasym=False
        if cpp_wout.lasym:
            attrs["raxis_cs"] = cpp_wout.raxis_cs
            attrs["zaxis_cc"] = cpp_wout.zaxis_cc

            # Full-grid asymmetric 2D arrays
            attrs["rmns"] = cpp_wout.rmns
            attrs["zmnc"] = cpp_wout.zmnc
            attrs["lmnc_full"] = cpp_wout.lmnc_full
            attrs["bsubsmnc"] = cpp_wout.bsubsmnc

            # Half-grid asymmetric 2D arrays
            attrs["lmnc"] = cpp_wout.lmnc
            attrs["bmns"] = cpp_wout.bmns
            attrs["bsubumns"] = cpp_wout.bsubumns
            attrs["bsubvmns"] = cpp_wout.bsubvmns
            attrs["bsupumns"] = cpp_wout.bsupumns
            attrs["bsupvmns"] = cpp_wout.bsupvmns
            attrs["currumns"] = cpp_wout.currumns
            attrs["currvmns"] = cpp_wout.currvmns
            attrs["gmns"] = cpp_wout.gmns

        return VmecWOut(**attrs)

    def _to_cpp_wout(self) -> _vmecpp.WOutFileContents:
        cpp_wout = _vmecpp.WOutFileContents()

        # These attributes are the same in VMEC++ and in Fortran VMEC
        for field in own_model_fields(VmecWOut):
            if field not in VmecWOut._CPP_WOUT_SPECIAL_HANDLING:
                setattr(cpp_wout, field, getattr(self, field))

        # Free-boundary fields; left empty on the C++ side when absent.
        for field in ["potvac", "xmpot", "xnpot"]:
            value = getattr(self, field)
            if value is not None:
                setattr(cpp_wout, field, value)

        # Asymmetric fields (only set when lasym=True)
        if self.lasym:
            cpp_wout.raxis_cs = self.raxis_cs
            cpp_wout.zaxis_cc = self.zaxis_cc

            for field in [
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
            ]:
                value = getattr(self, field)
                if value is not None:
                    setattr(cpp_wout, field, value)

        return cpp_wout

    @staticmethod
    def from_wout_file(wout_filename: str | Path) -> VmecWOut:
        """Load wout contents in NetCDF format.

        This is the format used by Fortran VMEC implementations and the one expected by
        SIMSOPT. We allow for additional attributes to be present in the file, for
        compatibility with wouf files from other VMEC versions, but require at least the
        fields produced by VMEC++.
        """
        with netCDF4.Dataset(wout_filename, "r") as fnc:
            fnc.set_auto_mask(False)
            attrs = {}
            for var_name, variable in fnc.variables.items():
                if variable.dtype is str or variable.dtype == "S1":
                    raw_bytes = fnc[var_name][()].tobytes()
                    try:
                        # Remove both zero-padding and whitespaces.
                        attrs[var_name] = (
                            raw_bytes.decode("ascii").strip("\x00").strip()
                        )
                    except UnicodeDecodeError:
                        logger.warning(
                            "Could not decode variable '%s' as ascii text; "
                            "replacing it with an empty string.",
                            var_name,
                        )
                        attrs[var_name] = ""
                elif variable.ndim == 2:
                    # We transpose the 2D arrays to map from
                    # Column-major convention (Fortran) to Row-major (Python, C++)
                    attrs[var_name] = np.transpose(fnc[var_name][()])
                else:
                    attrs[var_name] = fnc[var_name][()]

        # Fortran VMEC stores lambda on the half grid only.
        halves = [("lmns", "lmns_full")]
        if attrs["lasym__logical__"]:
            halves.append(("lmnc", "lmnc_full"))
        for half, full in halves:
            if full in attrs:
                continue
            if {half, "xm", "phipf"} <= attrs.keys():
                attrs[full] = _lambda_on_full_grid(
                    attrs[half], attrs["xm"], attrs["phipf"]
                )
            else:
                attrs[full] = np.zeros([attrs["mnmax"], attrs["ns"]])

        # Backwards compatibility: lrfp flag may not exist in older wout files
        attrs.setdefault("lrfp__logical__", 0)

        # Backwards compatibility for very old wout files
        if attrs["version_"] <= 8.0:
            attrs.setdefault("fsqr", np.nan)
            attrs.setdefault("fsqz", np.nan)
            attrs.setdefault("fsql", np.nan)
            attrs.setdefault("ftolv", np.nan)
            attrs.setdefault("pcurr_type", "UNKNOWN")
            attrs.setdefault("pmass_type", "UNKNOWN")
            attrs.setdefault("piota_type", "UNKNOWN")
            attrs.setdefault("am", np.array([]))
            attrs.setdefault("ac", np.array([]))
            attrs.setdefault("ai", np.array([]))
            attrs.setdefault("am_aux_s", np.array([]))
            attrs.setdefault("am_aux_f", np.array([]))
            attrs.setdefault("ac_aux_s", np.array([]))
            attrs.setdefault("ac_aux_f", np.array([]))
            attrs.setdefault("ai_aux_s", np.array([]))
            attrs.setdefault("ai_aux_f", np.array([]))
        return VmecWOut.model_validate(attrs, by_alias=True)


def _frozen(value):
    """A hashable stand-in for a model field value."""
    if isinstance(value, np.ndarray):
        return ("ndarray", value.shape, value.dtype.str, value.tobytes())
    if isinstance(value, float):
        return ("float", value.hex())  # NaN compares equal to NaN
    if isinstance(value, list | tuple):
        return tuple(_frozen(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, _frozen(item)) for key, item in value.items()))
    return value


class _ModelAuxData:
    """Pytree aux data of a pydantic model: its non-leaf fields.

    Equality and hash cover every field but ``unkeyed``, the solver diagnostics
    of a wout. Those do not key the jit cache, so ``jax.jit`` does not recompile
    when only ``niter`` differs; a model returned from a compiled function
    carries them as seen at trace time.
    """

    __slots__ = ("extra", "fields", "fields_set", "key")

    def __init__(self, fields, extra, fields_set, unkeyed):
        self.fields = fields
        self.extra = extra
        self.fields_set = fields_set
        self.key = _frozen(
            {
                name: value
                for name, value in {**fields, **extra}.items()
                if name not in unkeyed
            }
        )

    def __eq__(self, other):
        return isinstance(other, _ModelAuxData) and self.key == other.key

    def __hash__(self):
        return hash(self.key)


def _register_model_pytree(model_type, leaf_names, unkeyed=frozenset()) -> None:
    leaf_names = tuple(leaf_names)

    def flatten(model):
        values = model.__dict__
        fields = {
            name: value for name, value in values.items() if name not in leaf_names
        }
        extra = dict(model.__pydantic_extra__ or {})
        aux = _ModelAuxData(fields, extra, frozenset(model.model_fields_set), unkeyed)
        return tuple(values[name] for name in leaf_names), aux

    def unflatten(aux, leaves):
        return model_type.model_construct(
            _fields_set=set(aux.fields_set),
            **aux.fields,
            **dict(zip(leaf_names, leaves, strict=True)),
            **aux.extra,
        )

    jax.tree_util.register_pytree_node(model_type, flatten, unflatten)


# The physics fields and the vacuum potential are the leaves; input echoes and
# sizes key the jit cache, the solver diagnostics travel along without keying it.
_register_model_pytree(
    VmecWOut,
    (*autodiff_wout.WOUT_QUANTITIES, "potvac"),
    unkeyed=frozenset(autodiff_wout.UNKNOWN_DIAGNOSTICS),
)


class Threed1Volumetrics(BaseModelWithNumpy):
    model_config = pydantic.ConfigDict(extra="forbid")

    int_p: float
    """Total plasma pressure integrated over the plasma volume."""

    avg_p: float
    """Volume-averaged plasma pressure."""

    int_bpol: float
    """Total poloidal magnetic field energy `B_phi^2/(2 mu0)` integrated over the plasma
    volume."""

    avg_bpol: float
    """Volume-averaged poloidal magnetic field energy."""

    int_btor: float
    """Total toroidal magnetic field energy integrated over the plasma volume."""

    avg_btor: float
    """Volume-averaged toroidal magnetic field energy."""

    int_modb: float
    """Total `|B|` integrated over the plasma volume."""

    avg_modb: float
    """Volume-averaged `|B|`."""

    int_ekin: float
    """Total kinetic energy integrated over the plasma volume."""

    avg_ekin: float
    """Volume-averaged kinetic energy."""

    @staticmethod
    def _from_cpp_threed1volumetrics(
        cpp_threed1volumetrics: _vmecpp.Threed1Volumetrics,
    ) -> Threed1Volumetrics:
        threed1volumetrics = Threed1Volumetrics(
            **{
                attr: getattr(cpp_threed1volumetrics, attr)
                for attr in own_model_fields(Threed1Volumetrics)
            }
        )

        return threed1volumetrics


class Threed1FirstTable(BaseModelWithNumpy):
    """Python equivalent of the first table in VMEC's "threed1" file.

    Radial profiles on the full grid: flux-surface label, radial force balance,
    currents, pressure, and parallel-current diagnostics.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    s: jt.Float[np.ndarray, "num_full"]
    """Normalized toroidal flux `s` on the full grid."""

    radial_force: jt.Float[np.ndarray, "num_full"]
    """Radial force-balance residual on the full grid."""

    toroidal_flux: jt.Float[np.ndarray, "num_full"]
    """Toroidal flux profile on the full grid."""

    iota: jt.Float[np.ndarray, "num_full"]
    """Rotational transform profile on the full grid."""

    avg_jsupu: jt.Float[np.ndarray, "num_full"]
    """Surface-averaged poloidal current density `<JSUPU>` on the full grid."""

    avg_jsupv: jt.Float[np.ndarray, "num_full"]
    """Surface-averaged toroidal current density `<JSUPV>` on the full grid."""

    d_volume_d_phi: jt.Float[np.ndarray, "num_full"]
    """Differential volume `d(VOL)/d(PHI)` on the full grid."""

    d_pressure_d_phi: jt.Float[np.ndarray, "num_full"]
    """Radial derivative of pressure `d(PRES)/d(PHI)` on the full grid."""

    spectral_width: jt.Float[np.ndarray, "num_full"]
    """Surface-averaged spectral width `<M>` on the full grid."""

    pressure: jt.Float[np.ndarray, "num_full"]
    """Pressure `PRESF` on the full grid in Pa (without mu_0)."""

    buco_full: jt.Float[np.ndarray, "num_full"]
    """Enclosed toroidal current `<BSUBU>` on the full grid."""

    bvco_full: jt.Float[np.ndarray, "num_full"]
    """Enclosed poloidal current `<BSUBV>` on the full grid."""

    j_dot_b: jt.Float[np.ndarray, "num_full"]
    """Parallel current density `<J.B>` on the full grid."""

    b_dot_b: jt.Float[np.ndarray, "num_full"]
    """`<|B|^2>` on the full grid."""

    @staticmethod
    def _from_cpp_threed1_first_table(
        cpp_threed1_first_table: _vmecpp.Threed1FirstTable,
    ) -> Threed1FirstTable:
        return Threed1FirstTable(
            **{
                attr: getattr(cpp_threed1_first_table, attr)
                for attr in own_model_fields(Threed1FirstTable)
            }
        )


class Threed1GeometricAndMagneticQuantities(BaseModelWithNumpy):
    """Python equivalent of the geometric and magnetic quantities in VMEC's "threed1"
    file.

    Global geometry, magnetic-field limits, aspect ratio, beta values, currents, and
    radial geometric profiles.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    toroidal_flux: float
    """Total enclosed toroidal flux."""

    circum_p: float
    """Poloidal circumference of the boundary cross-section."""

    surf_area_p: float
    """Plasma surface area."""

    cross_area_p: float
    """Plasma cross-sectional area."""

    volume_p: float
    """Plasma volume."""

    Rmajor_p: float
    """Major radius."""

    Aminor_p: float
    """Minor radius."""

    aspect: float
    """Aspect ratio."""

    kappa_p: float
    """Elongation."""

    rcen: float
    """Geometric center major radius."""

    aminr1: float
    """Volume-averaged minor radius."""

    pavg: float
    """Volume-averaged pressure."""

    factor: float
    """Normalization factor used in the threed1 computation."""

    b0: float
    """On-axis R B_phi (``rbtor0``) divided by the major radius of the magnetic axis at
    phi = 0; the field strength on the axis only for a planar circular axis."""

    rmax_surf: float
    """Maximum major radius on the boundary."""

    rmin_surf: float
    """Minimum major radius on the boundary."""

    zmax_surf: float
    """Maximum height on the boundary."""

    bmin: jt.Float[np.ndarray, "num_half nThetaEff"]
    """Minimum `|B|` per half-grid surface and poloidal angle."""

    bmax: jt.Float[np.ndarray, "num_half nThetaEff"]
    """Maximum `|B|` per half-grid surface and poloidal angle."""

    waist: jt.Float[np.ndarray, "n_symmetry_planes"]
    """Plasma waist thickness in the phi = 0, pi symmetry planes."""

    height: jt.Float[np.ndarray, "n_symmetry_planes"]
    """Plasma height in the phi = 0, pi symmetry planes."""

    betapol: float
    """Poloidal beta."""

    betatot: float
    """Total beta."""

    betator: float
    """Toroidal beta."""

    VolAvgB: float
    """Volume-averaged magnetic field magnitude."""

    IonLarmor: float
    """Ion Larmor radius estimate."""

    jpar_perp: float
    """Volume-integrated ratio of parallel to perpendicular current."""

    jparPS_perp: float
    """Volume-integrated Pfirsch-Schlueter parallel/perpendicular current ratio."""

    toroidal_current: float
    """Net toroidal current in A."""

    rbtor: float
    """`R * Btor` at the boundary."""

    rbtor0: float
    """`R * Btor` on the magnetic axis."""

    psi: jt.Float[np.ndarray, "num_full"]
    """Poloidal magnetic flux on the full grid."""

    ygeo: jt.Float[np.ndarray, "two_num_full"]
    """Geometric minor radius profile, concatenated for the phi=0 and phi=pi symmetry
    planes."""

    yinden: jt.Float[np.ndarray, "two_num_full"]
    """Geometric indentation profile, concatenated for the phi=0 and phi=pi symmetry
    planes."""

    yellip: jt.Float[np.ndarray, "two_num_full"]
    """Geometric ellipticity profile, concatenated for the phi=0 and phi=pi symmetry
    planes."""

    ytrian: jt.Float[np.ndarray, "two_num_full"]
    """Geometric triangularity profile, concatenated for the phi=0 and phi=pi symmetry
    planes."""

    yshift: jt.Float[np.ndarray, "two_num_full"]
    """Geometric shift measured from the magnetic axis, concatenated for the phi=0 and
    phi=pi symmetry planes."""

    loc_jpar_perp: jt.Float[np.ndarray, "num_full"]
    """Local parallel/perpendicular current ratio profile."""

    loc_jparPS_perp: jt.Float[np.ndarray, "num_full"]
    """Local Pfirsch-Schlueter parallel/perpendicular current ratio profile."""

    @staticmethod
    def _from_cpp_threed1_geometric_and_magnetic_quantities(
        cpp_threed1_geometric_and_magnetic: _vmecpp.Threed1GeometricAndMagneticQuantities,
    ) -> Threed1GeometricAndMagneticQuantities:
        return Threed1GeometricAndMagneticQuantities(
            **{
                attr: getattr(cpp_threed1_geometric_and_magnetic, attr)
                for attr in own_model_fields(Threed1GeometricAndMagneticQuantities)
            }
        )


class Threed1AxisGeometry(BaseModelWithNumpy):
    """Python equivalent of the magnetic-axis geometry in VMEC's "threed1" file:
    Fourier coefficients of the converged magnetic axis.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    raxis_symm: jt.Float[np.ndarray, "ntor_plus_1"]
    """Stellarator-symmetric axis coefficients `R * cos(n * zeta)`."""

    zaxis_symm: jt.Float[np.ndarray, "ntor_plus_1"]
    """Stellarator-symmetric axis coefficients `Z * sin(n * zeta)`."""

    raxis_asym: jt.Float[np.ndarray, "ntor_plus_1"] | None = None
    """Non-stellarator-symmetric axis coefficients `R * sin(n * zeta)`.

    `None` when `lasym=False`.
    """

    zaxis_asym: jt.Float[np.ndarray, "ntor_plus_1"] | None = None
    """Non-stellarator-symmetric axis coefficients `Z * cos(n * zeta)`.

    `None` when `lasym=False`.
    """

    @staticmethod
    def _from_cpp_threed1_axis_geometry(
        cpp_threed1_axis: _vmecpp.Threed1AxisGeometry,
    ) -> Threed1AxisGeometry:
        attrs = {
            attr: getattr(cpp_threed1_axis, attr)
            for attr in own_model_fields(Threed1AxisGeometry)
            if attr not in ("raxis_asym", "zaxis_asym")
        }
        # raxis_asym/zaxis_asym are only populated (non-empty) when lasym=True;
        # they keep their `None` default otherwise (C++ leaves them as
        # default-constructed, empty vectors, which don't fit the "ntor_plus_1"
        # shape).
        if cpp_threed1_axis.raxis_asym.size > 0:
            attrs["raxis_asym"] = cpp_threed1_axis.raxis_asym
            attrs["zaxis_asym"] = cpp_threed1_axis.zaxis_asym
        return Threed1AxisGeometry(**attrs)


class Threed1Betas(BaseModelWithNumpy):
    """Python equivalent of the beta values in VMEC's "threed1" file."""

    model_config = pydantic.ConfigDict(extra="forbid")

    betatot: float
    """Total beta."""

    betapol: float
    """Poloidal beta."""

    betator: float
    """Toroidal beta."""

    rbtor: float
    """`R * Btor` (vacuum)."""

    betaxis: float
    """Peak beta on the magnetic axis."""

    betstr: float
    """Beta-star."""

    @staticmethod
    def _from_cpp_threed1_betas(
        cpp_threed1_betas: _vmecpp.Threed1Betas,
    ) -> Threed1Betas:
        return Threed1Betas(
            **{
                attr: getattr(cpp_threed1_betas, attr)
                for attr in own_model_fields(Threed1Betas)
            }
        )


class Threed1ShafranovIntegrals(BaseModelWithNumpy):
    """Python equivalent of the Shafranov surface integrals in VMEC's "threed1" file.

    Ref: S. P. Hirshman, Phys. Fluids B, 5, (1993) 3119.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    scaling_ratio: float
    """Scaling ratio applied to the surface integrals."""

    r_lao: float
    """Lao major radius."""

    f_lao: float
    """Lao form factor."""

    f_geo: float
    """Geometric form factor."""

    smaleli: float
    """Normalized internal inductance `li`."""

    betai: float
    """Internal beta."""

    musubi: float
    """Ratio of volume poloidal-field energy to the surface-integral estimate."""

    # `lambda` is a Python keyword, so the field is named `lambda_`; it maps to
    # the C++ `lambda` member in `_from_cpp_threed1_shafranov_integrals`.
    lambda_: float
    """Shafranov lambda parameter."""

    s11: float
    """Shafranov surface integral S1/2 (Hirshman definition)."""

    s12: float
    """Shafranov surface integral S2/2 (Hirshman definition)."""

    s13: float
    """Shafranov surface integral S3/2 (Lao definition)."""

    s2: float
    """Shafranov integral s2."""

    s3: float
    """Shafranov integral s3."""

    delta1: float
    """Shafranov shift parameter delta1."""

    delta2: float
    """Shafranov shift parameter delta2."""

    delta3: float
    """Shafranov shift parameter delta3."""

    @staticmethod
    def _from_cpp_threed1_shafranov_integrals(
        cpp_threed1_shafranov_integrals: _vmecpp.Threed1ShafranovIntegrals,
    ) -> Threed1ShafranovIntegrals:
        # `lambda_` maps to the C++ member `lambda` (a Python keyword).
        values = {}
        for field_name in own_model_fields(Threed1ShafranovIntegrals):
            cpp_name = "lambda" if field_name == "lambda_" else field_name
            values[field_name] = getattr(cpp_threed1_shafranov_integrals, cpp_name)
        return Threed1ShafranovIntegrals(**values)


class Mercier(BaseModelWithNumpy):
    model_config = pydantic.ConfigDict(extra="forbid")

    s: jt.Float[np.ndarray, "n_surfaces"]
    """Normalized toroidal flux coordinate `s`."""

    toroidal_flux: jt.Float[np.ndarray, "n_surfaces"]
    """Enclosed toroidal magnetic flux `phi`."""

    iota: jt.Float[np.ndarray, "n_surfaces"]
    """Rotational transform `iota`."""

    shear: jt.Float[np.ndarray, "n_surfaces"]
    """Magnetic shear profile."""

    d_volume_d_phi: jt.Float[np.ndarray, "n_surfaces"]
    """Derivative of plasma volume with respect to the enclosed toroidal flux `phi`."""

    well: jt.Float[np.ndarray, "n_surfaces"]
    """Magnetic well profile."""

    toroidal_current: jt.Float[np.ndarray, "n_surfaces"]
    """Enclosed toroidal current profile."""

    d_toroidal_current_d_volume: jt.Float[np.ndarray, "n_surfaces"]
    """Derivative of enclosed toroidal current with respect to plasma volume."""

    pressure: jt.Float[np.ndarray, "n_surfaces"]
    """Pressure profile `p`."""

    d_pressure_d_volume: jt.Float[np.ndarray, "n_surfaces"]
    """Derivative of pressure profile with respect to plasma volume."""

    DMerc: jt.Float[np.ndarray, "n_surfaces"]
    """Full Mercier stability criterion."""

    Dshear: jt.Float[np.ndarray, "n_surfaces"]
    """Mercier criterion contribution due to magnetic shear."""

    Dwell: jt.Float[np.ndarray, "n_surfaces"]
    """Mercier criterion contribution due to magnetic well."""

    Dcurr: jt.Float[np.ndarray, "n_surfaces"]
    """Mercier criterion contribution due to plasma currents."""

    Dgeod: jt.Float[np.ndarray, "n_surfaces"]
    """Mercier criterion contribution due to geodesic curvature."""

    @staticmethod
    def _from_cpp_mercier(cpp_mercier: _vmecpp.Mercier) -> Mercier:
        mercier = Mercier(
            **{attr: getattr(cpp_mercier, attr) for attr in own_model_fields(Mercier)}
        )

        return mercier


class JxBOut(BaseModelWithNumpy):
    model_config = pydantic.ConfigDict(extra="forbid")

    itheta: jt.Float[np.ndarray, "num_full nZnT"]
    r"""Poloidal surface current.

    :math:`itheta = (\frac{\partial B_s}{\partial \Phi} - \frac{\partial B_\phi}{\partial s}) / \mu_0`
    """

    izeta: jt.Float[np.ndarray, "num_full nZnT"]
    r"""Toroidal surface current.

    :math:`izeta = (-\frac{\partial B_s}{\partial \Theta} + \frac{\partial
    B_\theta}{\partial s}) / \mu_0`
    """

    bdotk: jt.Float[np.ndarray, "num_full nZnT"]

    amaxfor: jt.Float[np.ndarray, "n_surfaces"]
    """100 times the maximum value of the real space force residual on each radial
    surface."""

    aminfor: jt.Float[np.ndarray, "n_surfaces"]
    """100 times the minimum value of the real space force residual on each radial
    surface."""

    avforce: jt.Float[np.ndarray, "n_surfaces"]
    """Average force residual on each radial surface."""

    pprim: jt.Float[np.ndarray, "n_surfaces"]
    """Radial derivative of the pressure profile."""

    jdotb: jt.Float[np.ndarray, "n_surfaces"]
    r"""Flux-surface-averaged :math:`\langle j \cdot B \rangle` on full-grid."""

    bdotb: jt.Float[np.ndarray, "n_surfaces"]
    r"""Flux-surface-averaged :math:`\langle B \cdot B \rangle` on full-grid."""

    bdotgradv: jt.Float[np.ndarray, "n_surfaces"]

    jpar2: jt.Float[np.ndarray, "n_surfaces"]
    r"""Flux-surface-averaged squared parallel current density :math:`\langle j_{||}^2
    \rangle`."""

    jperp2: jt.Float[np.ndarray, "n_surfaces"]
    r"""Flux-surface-averaged squared perpendicular current density :math:`\langle
    j_{\perp}^2 \rangle`."""

    phin: jt.Float[np.ndarray, "n_surfaces"]
    """Normalized, enclosed toroidal flux at each radial surface.

    `phin = toroidal_flux/toroidal_flux[-1]`
    """

    jsupu3: jt.Float[np.ndarray, "num_full nZnT"]
    """Contravariant current density component `j^u` on the full grid.

    :math:`j^u = itheta/V'`
    """

    jsupv3: jt.Float[np.ndarray, "num_full nZnT"]
    """Contravariant current density component `j^v` on the full grid.

    :math:`j^u = izeta/V'`
    """

    jsups3: jt.Float[np.ndarray, "num_half nZnT"]
    r"""Contravariant current density component :math:`j^s` on the half grid.

    :math:`j^s = \frac{\partial B_\theta}{\partial \Phi} - \frac{\partial B_\phi}{\partial \Theta}{\mu_0 V'}`
    """

    bsupu3: jt.Float[np.ndarray, "num_full nZnT"]
    bsupv3: jt.Float[np.ndarray, "num_full nZnT"]
    jcrossb: jt.Float[np.ndarray, "num_full nZnT"]
    r"""Magnitude of :math:`j \times B` at each grid point."""

    jxb_gradp: jt.Float[np.ndarray, "num_full nZnT"]
    r"""Dot product of :math:`j \times B` and :math:`\nabla p` at each grid point."""

    jdotb_sqrtg: jt.Float[np.ndarray, "num_full nZnT"]
    r"""Product of :math:`j \cdot B` and :math:`\sqrt{g}` at each grid point."""

    sqrtg3: jt.Float[np.ndarray, "num_full nZnT"]
    r"""Jacobian determinant :math:`\sqrt{g}` at each grid point."""

    bsubu3: jt.Float[np.ndarray, "num_half nZnT"]
    bsubv3: jt.Float[np.ndarray, "num_half nZnT"]
    bsubs3: jt.Float[np.ndarray, "num_full nZnT"]

    @staticmethod
    def _from_cpp_jxbout(cpp_jxbout: _vmecpp.JxBOutFileContents) -> JxBOut:
        jxbout = JxBOut(
            **{attr: getattr(cpp_jxbout, attr) for attr in own_model_fields(JxBOut)}
        )

        return jxbout


class VmecOutput(BaseModelWithNumpy):
    """Container for the full output of a VMEC run."""

    input: VmecInput
    """The input to the VMEC run that produced this output."""

    jxbout: JxBOut
    """Python equivalent of VMEC's "jxbout" file."""

    mercier: Mercier
    """Python equivalent of VMEC's "mercier" file.

    Contains radial profiles and stability criteria relevant for Mercier stability
    analysis, including the Mercier criterion and its decomposition into shear, well,
    current, and geodesic contributions. Also includes profiles of rotational transform,
    toroidal flux, pressure, and their derivatives.
    """

    threed1_volumetrics: Threed1Volumetrics
    """Python equivalent of VMEC's volumetrics section in the "threed1" file.

    Contains global and flux-surface-averaged quantities such as total and average
    pressure, poloidal and toroidal magnetic field energies, kinetic energy, and related
    integrals. Useful for postprocessing and global equilibrium characterization.
    """

    threed1_first_table: Threed1FirstTable
    """Python equivalent of the first table in VMEC's "threed1" file: radial
    profiles of s, iota, currents, pressure, and force balance."""

    threed1_geometric_magnetic: Threed1GeometricAndMagneticQuantities
    """Python equivalent of the geometric and magnetic quantities in VMEC's
    "threed1" file: global geometry, beta values, currents, and geometric profiles."""

    threed1_axis: Threed1AxisGeometry
    """Python equivalent of the magnetic-axis geometry in VMEC's "threed1" file."""

    threed1_betas: Threed1Betas
    """Python equivalent of the beta values in VMEC's "threed1" file."""

    threed1_shafranov_integrals: Threed1ShafranovIntegrals
    """Python equivalent of the Shafranov surface integrals in VMEC's "threed1" file."""

    wout: VmecWOut
    """Python equivalent of VMEC's "wout" file."""


# The boundary is the differentiable input; the other fields key the jit cache.
_register_model_pytree(VmecInput, ("rbc", "zbs"))
# Every field of the output and of its C++ tables is a leaf.
for _model_type in (
    JxBOut,
    Mercier,
    Threed1Volumetrics,
    Threed1FirstTable,
    Threed1GeometricAndMagneticQuantities,
    Threed1AxisGeometry,
    Threed1Betas,
    Threed1ShafranovIntegrals,
    VmecOutput,
):
    _register_model_pytree(_model_type, own_model_fields(_model_type))


def _output_tables_from_cpp(cpp_output_quantities) -> dict[str, typing.Any]:
    """The VmecOutput members besides input and wout, from a C++ run."""
    return {
        "jxbout": JxBOut._from_cpp_jxbout(cpp_output_quantities.jxbout),
        "mercier": Mercier._from_cpp_mercier(cpp_output_quantities.mercier),
        "threed1_volumetrics": Threed1Volumetrics._from_cpp_threed1volumetrics(
            cpp_output_quantities.threed1_volumetrics
        ),
        "threed1_first_table": Threed1FirstTable._from_cpp_threed1_first_table(
            cpp_output_quantities.threed1_first_table
        ),
        "threed1_geometric_magnetic": Threed1GeometricAndMagneticQuantities._from_cpp_threed1_geometric_and_magnetic_quantities(
            cpp_output_quantities.threed1_geometric_magnetic
        ),
        "threed1_axis": Threed1AxisGeometry._from_cpp_threed1_axis_geometry(
            cpp_output_quantities.threed1_axis
        ),
        "threed1_betas": Threed1Betas._from_cpp_threed1_betas(
            cpp_output_quantities.threed1_betas
        ),
        "threed1_shafranov_integrals": (
            Threed1ShafranovIntegrals._from_cpp_threed1_shafranov_integrals(
                cpp_output_quantities.threed1_shafranov_integrals
            )
        ),
    }


def _wout_from_output_stage(vmec_input: VmecInput, cpp_output_quantities) -> VmecWOut:
    """The ``wout`` of a C++ run with its physics fields from the JAX output stage.

    Input echoes, solver diagnostics such as the spectral width and the free-boundary
    vacuum potential come from the C++ run; the mass profile too, so that every profile
    type is covered, and the prescribed iota or, with ncurr = 1, the toroidal current
    profile. The flux increments of the geometry reproduce iota only to roundoff that
    the cumulative sums amplify; solving chi' from the enclosed current as the solver
    does keeps <B_u> at the prescribed current to roundoff.
    """
    wout = VmecWOut._from_cpp_wout(cpp_output_quantities.wout)
    if vmec_input.ncurr == 1:
        profile = {"current_half": np.asarray(wout.buco)[1:]}
    else:
        profile = {"iota_half": np.asarray(wout.iotas)[1:]}
    with enable_x64(True):
        quantities = autodiff_wout.wout_quantities(
            _geometry.make(cpp_output_quantities),
            vmec_input,
            mass_half=np.asarray(wout.mass)[1:] * autodiff_wout.MU_0,
            **profile,
        )
    # writable NumPy arrays and Python floats, as the C++ wout provides
    update = {}
    for name, value in quantities.items():
        if name == "specw":
            continue
        array = None if value is None else np.array(value)
        update[name] = array.item() if array is not None and array.ndim == 0 else array
    return wout.model_copy(update=update)


def _output_mode(verbose: bool | int | OutputMode) -> OutputMode:
    output_mode = OutputMode(verbose)
    if output_mode == OutputMode.PROGRESS:
        # Rich printing has been requested, let's auto detect if the terminal
        # is TTY capable
        is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        if not is_tty:
            output_mode = OutputMode.PROGRESS_NON_TTY
    if output_mode in (OutputMode.PROGRESS, OutputMode.PROGRESS_NON_TTY):
        _print_progress_tip_once()
    return output_mode


def _run_traced(
    vmec_input: VmecInput,
    magnetic_field,
    *,
    max_threads: int | None,
    verbose: bool | int | OutputMode,
    restart_from: VmecOutput | VmecWOut | None,
    raise_on_failure: bool,
) -> VmecOutput:
    """Run() for a boundary ``rbc, zbs`` that JAX differentiates or traces.

    The forward solve is a full C++ run; its VJP needs an Enzyme-enabled build.
    When the forward solve is observable (eager calls, ``jax.grad``), jxbout,
    mercier, the threed1 tables and the wout diagnostics come from its C++
    output stage; under ``jax.jit`` they are ``None`` and
    :data:`vmecpp.autodiff_wout.UNKNOWN_DIAGNOSTICS`.
    """
    from vmecpp import autodiff  # noqa: PLC0415

    unsupported = {
        "a free-boundary input": vmec_input.lfreeb,
        "lasym=True": vmec_input.lasym,
        # VmecModel's geometry, at which the VJP linearizes, is left-handed
        "signgs=+1": vmec_input.signgs != -1,
        # the adjoint omits the dependence of the mass profile on R_00
        "gamma != 0": vmec_input.gamma != 0.0,
        "Fourier continuation": not isinstance(vmec_input.mpol, int)
        or not isinstance(vmec_input.ntor, int),
        "magnetic_field": magnetic_field is not None,
        "restart_from": restart_from is not None,
    }
    for name, present in unsupported.items():
        if present:
            msg = f"run() with a traced boundary does not support {name}"
            raise NotImplementedError(msg)
    if any(
        np.dtype(getattr(value, "dtype", np.float64)) != np.float64
        for value in (vmec_input.rbc, vmec_input.zbs)
    ):
        warnings.warn(
            "The traced boundary is not float64, so the solve sees it rounded; "
            "enable jax_enable_x64 to differentiate at full precision.",
            stacklevel=3,
        )
    shape = np.shape(vmec_input.rbc)
    profiles = {
        name: getattr(vmec_input, name)
        for name in (*autodiff_wout.PROFILE_PARAMETERS, "phiedge")
        if isinstance(getattr(vmec_input, name), jax.core.Tracer)
    }
    # concrete placeholders; the forward solve receives the traced values
    placeholders = {name: np.zeros(np.shape(value)) for name, value in profiles.items()}
    template = vmec_input.model_copy(
        update={"rbc": np.zeros(shape), "zbs": np.zeros(shape), **placeholders}
    )
    solver = autodiff._RunSolver(
        template,
        raise_on_failure=raise_on_failure,
        max_threads=max_threads,
        verbose=_output_mode(verbose).value,
    )
    with enable_x64(True):
        boundary = jax.numpy.stack(
            [
                jax.numpy.asarray(vmec_input.rbc, dtype=np.float64),
                jax.numpy.asarray(vmec_input.zbs, dtype=np.float64),
            ]
        )
        geometry, extra = solver._solve(boundary, profiles)
        extra = jax.lax.stop_gradient(extra)
        mass_half, iotas, buco = jax.numpy.split(extra[:-1], 3)
        # the solver's profiles, with the derivative of their parameterization
        half = autodiff_wout.half_grid_profiles(
            template,
            solver.ns,
            {name: value for name, value in profiles.items() if name != "phiedge"},
        )
        half = half - jax.lax.stop_gradient(half)
        mass_half, iotas, buco = (
            mass_half + half[0],
            iotas + extra[-1] * half[1],
            buco + half[2],
        )
        # With ncurr = 1, iota follows from the geometry through the current
        # constraint, and so does its derivative; otherwise it is prescribed.
        if vmec_input.ncurr == 1:
            profile = {"current_half": buco}
        else:
            profile = {"iota_half": iotas}
        # The forward callback has run unless this is a jax.jit trace.
        jax.effects_barrier()
        forward = solver.forward_outputs()
        if forward is None:
            fields = {
                **autodiff_wout.static_fields(vmec_input),
                **autodiff_wout.UNKNOWN_DIAGNOSTICS,
            }
            others = dict.fromkeys(
                (
                    "jxbout",
                    "mercier",
                    "threed1_volumetrics",
                    "threed1_first_table",
                    "threed1_geometric_magnetic",
                    "threed1_axis",
                    "threed1_betas",
                    "threed1_shafranov_integrals",
                )
            )
        else:
            # the C++ echoes of traced profile coefficients carry no derivative
            echoes = autodiff_wout.static_fields(vmec_input)
            echoes = {
                name: echoes[name] for name in ("am", "ac", "ai") if name in profiles
            }
            fields = {**forward["wout_fields"], **echoes}
            others = forward["tables"]
        quantities = autodiff_wout.wout_quantities(
            geometry,
            template.model_copy(update={"phiedge": vmec_input.phiedge}),
            mass_half=mass_half,
            **profile,
        )
    wout = VmecWOut.model_construct(**{**fields, **quantities})
    return VmecOutput.model_construct(input=vmec_input, wout=wout, **others)


_progress_tip_shown = False


def _print_progress_tip_once() -> None:
    global _progress_tip_shown  # noqa: PLW0603
    if not _progress_tip_shown:
        _progress_tip_shown = True
        print(  # noqa: T201
            "Tip: Use vmecpp.run(..., verbose=1) for classic table output."
        )


@dataclasses.dataclass(frozen=True)
class HalfGridFields:
    """The fields of a force evaluation on the half grid, at the angles ``theta_l = 2 pi
    l / ntheta_even``, ``l < ntheta_eff``, and ``zeta_k = 2 pi k / (nfp nzeta)``, ``k <
    nzeta``.

    Without ``lasym`` the poloidal points cover [0, pi], and a field on the rest
    of a surface follows from ``f(theta, zeta) = f(-theta, -zeta)``.
    """

    gsqrt: np.ndarray
    """[ns - 1, nzeta * ntheta_eff], each row zeta-major: the Jacobian sqrt(g),
    whose sign is ``signgs``."""

    bsupu: np.ndarray
    """[ns - 1, nzeta * ntheta_eff] contravariant poloidal component of B."""

    bsupv: np.ndarray
    """[ns - 1, nzeta * ntheta_eff] contravariant toroidal component of B."""

    bsubu: np.ndarray
    """[ns - 1, nzeta * ntheta_eff] covariant poloidal component of B."""

    bsubv: np.ndarray
    """[ns - 1, nzeta * ntheta_eff] covariant toroidal component of B."""

    weight: np.ndarray
    """[ntheta_eff] weight of each point in an angle average, ``<f> = sum_{k,l} weight_l
    f_kl``."""

    buco: np.ndarray
    """[ns - 1] ``<B_theta>``, the ``buco`` of the wout file."""

    bvco: np.ndarray
    """[ns - 1] ``<B_zeta>``, the ``bvco`` of the wout file."""

    iota: np.ndarray
    """[ns - 1] rotational transform, the ``iotas`` of the wout file."""

    phip: np.ndarray
    """[ns - 1] toroidal flux derivative, the ``phips`` of the wout file."""

    vp: np.ndarray
    """[ns - 1] ``signgs <sqrt(g)>``, the ``vp`` of the wout file."""

    ntheta_even: int
    ntheta_eff: int
    nzeta: int
    nfp: int
    signgs: int

    @staticmethod
    def _from_cpp(cpp_fields: _vmecpp.HalfGridFields) -> HalfGridFields:
        return HalfGridFields(
            gsqrt=np.array(cpp_fields.gsqrt),
            bsupu=np.array(cpp_fields.bsupu),
            bsupv=np.array(cpp_fields.bsupv),
            bsubu=np.array(cpp_fields.bsubu),
            bsubv=np.array(cpp_fields.bsubv),
            weight=np.array(cpp_fields.weight),
            buco=np.array(cpp_fields.buco),
            bvco=np.array(cpp_fields.bvco),
            iota=np.array(cpp_fields.iota),
            phip=np.array(cpp_fields.phip),
            vp=np.array(cpp_fields.vp),
            ntheta_even=cpp_fields.ntheta_even,
            ntheta_eff=cpp_fields.ntheta_eff,
            nzeta=cpp_fields.nzeta,
            nfp=cpp_fields.nfp,
            signgs=cpp_fields.signgs,
        )


_SOLVER_STATE_SCALAR_FIELDS = (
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


@dataclasses.dataclass(frozen=True)
class SolverState:
    """The state of the solver after one force iteration, handed to the
    ``iteration_callback`` of :func:`run`."""

    iteration: int
    """Iteration counter of the current multigrid stage, as printed."""

    multigrid_step: int
    """Index into ``ns_array`` of the current stage; -1 for the inserted ns = 3
    stage."""

    ns: int
    """Number of flux surfaces of the current stage."""

    fsqr: float
    """Invariant force residual of R."""

    fsqz: float
    """Invariant force residual of Z."""

    fsql: float
    """Invariant force residual of lambda."""

    ftol: float
    """Tolerance the three residuals are tested against."""

    delt: float
    """Current time step."""

    restart_reason: int
    """1 no restart, 2 bad Jacobian, 3 bad progress, 4 huge initial forces; any value
    but 1 means the state was reverted to the last backup."""

    jacobian_resets: int
    """Jacobian resets so far in this stage."""

    vacuum_pressure_active: bool
    """Whether the vacuum pressure is part of the force balance yet."""

    mhd_energy: float
    """MHD energy of the state."""

    geometry: _geometry.Geometry
    """R, Z and lambda coefficients of the state."""

    half_grid: HalfGridFields
    """The fields of the force evaluation of this iteration, which the time step that
    followed it has moved ``geometry`` away from, except on the iteration that
    converges."""

    curr_h: np.ndarray
    """[ns - 1] with ``ncurr = 1``, the enclosed toroidal current that the force
    evaluations prescribe, in the units of ``half_grid.buco``: each evaluation solves
    for chi' so that ``buco`` equals it. Empty with ``ncurr = 0``. The callback may
    change its values in place, and the force evaluations prescribe the changed
    current from the next iteration to the end of the multigrid step."""

    @staticmethod
    def _from_cpp(cpp_state: _vmecpp.SolverState) -> SolverState:
        return SolverState(
            **{name: getattr(cpp_state, name) for name in _SOLVER_STATE_SCALAR_FIELDS},
            geometry=_geometry.from_cpp(cpp_state.geometry),
            half_grid=HalfGridFields._from_cpp(cpp_state.half_grid),
            curr_h=np.array(cpp_state.curr_h),
        )


class _LazySolverState(SolverState):
    """SolverState wrapper that materializes geometry and half_grid only on access.

    The precision setting active when the callback received the state is kept with
    the state: converting the C++ geometry under whatever ``jax_enable_x64`` context
    happens to be active at first property access would otherwise silently downgrade
    a stashed float64 snapshot to float32.

    Keep a local reference to the C++ state before checking either cache. Another
    reader can fill both caches and release the state during conversion. If two
    readers convert the same field, setdefault returns the first published value.
    """

    # SolverState's array fields make the generated hash fail at runtime, and
    # defining __eq__ here drops the inherited hash anyway. Disable hashing
    # explicitly so the class is unhashable by declaration.
    __hash__: typing.ClassVar[None] = None

    def __new__(cls, *args, **kwargs):
        # ``dataclasses.replace`` constructs ``cls(**fields)``. A plain
        # SolverState is the correct result for that, and this avoids the
        # dataclass __init__ rejecting the unexpected arguments it passes.
        return SolverState(*args, **kwargs)

    @classmethod
    def _from_cpp_lazy(cls, cpp_state: _vmecpp.SolverState) -> _LazySolverState:
        self = object.__new__(cls)
        object.__setattr__(self, "_cpp_state", cpp_state)
        object.__setattr__(
            self,
            "_x64_enabled",
            bool(
                jax.config.jax_enable_x64  # pyright: ignore[reportAttributeAccessIssue]
            ),
        )
        for name in _SOLVER_STATE_SCALAR_FIELDS:
            object.__setattr__(self, name, getattr(cpp_state, name))
        object.__setattr__(self, "curr_h", np.array(cpp_state.curr_h))
        return self

    def _release_cpp_state_if_materialized(self) -> None:
        if "_geometry_cache" in self.__dict__ and "_half_grid_cache" in self.__dict__:
            object.__setattr__(self, "_cpp_state", None)

    def _materialize_geometry(self) -> _geometry.Geometry:
        cpp_state = object.__getattribute__(self, "_cpp_state")
        cached = self.__dict__.get("_geometry_cache")
        if cached is None:
            with (
                jax.ensure_compile_time_eval(),
                enable_x64(object.__getattribute__(self, "_x64_enabled")),
            ):
                cached = _geometry.from_cpp(cpp_state.geometry)
            cached = self.__dict__.setdefault("_geometry_cache", cached)
            self._release_cpp_state_if_materialized()
        return cached

    def _materialize_half_grid(self) -> HalfGridFields:
        cpp_state = object.__getattribute__(self, "_cpp_state")
        cached = self.__dict__.get("_half_grid_cache")
        if cached is None:
            cached = HalfGridFields._from_cpp(cpp_state.half_grid)
            cached = self.__dict__.setdefault("_half_grid_cache", cached)
            self._release_cpp_state_if_materialized()
        return cached

    if typing.TYPE_CHECKING:
        # The lazy properties below must look like the plain attributes they
        # override to type checkers, which reject a property assigned over a
        # mutable dataclass field.
        geometry: _geometry.Geometry
        half_grid: HalfGridFields
    else:

        @property
        def geometry(self) -> _geometry.Geometry:
            return self._materialize_geometry()

        @property
        def half_grid(self) -> HalfGridFields:
            return self._materialize_half_grid()

    def _to_eager(self) -> SolverState:
        scalars = {name: getattr(self, name) for name in _SOLVER_STATE_SCALAR_FIELDS}
        return SolverState(
            **scalars,
            geometry=self._materialize_geometry(),
            half_grid=self._materialize_half_grid(),
            curr_h=self.curr_h,
        )

    def __copy__(self) -> SolverState:
        return self._to_eager()

    def __deepcopy__(self, memo) -> SolverState:
        return copy.deepcopy(self._to_eager(), memo)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, SolverState) or type(other) not in (
            SolverState,
            _LazySolverState,
        ):
            return NotImplemented
        left_scalars = tuple(
            getattr(self, name) for name in _SOLVER_STATE_SCALAR_FIELDS
        )
        right_scalars = tuple(
            getattr(other, name) for name in _SOLVER_STATE_SCALAR_FIELDS
        )
        if left_scalars != right_scalars:
            return False
        left = self._to_eager()
        right = other._to_eager() if isinstance(other, _LazySolverState) else other
        # Compare payloads as tuples so CPython's element-identity short-circuit
        # handles shared array fields (like empty curr_h) on Python 3.14+ too.
        return (left.geometry, left.half_grid, left.curr_h) == (
            right.geometry,
            right.half_grid,
            right.curr_h,
        )

    def __reduce__(self):
        eager = self._to_eager()
        return (
            SolverState,
            tuple(
                getattr(eager, field.name) for field in dataclasses.fields(SolverState)
            ),
        )


def run(
    input: VmecInput,
    magnetic_field: MagneticFieldResponseTable | MagneticFieldFunction | None = None,
    *,
    max_threads: int | None = None,
    verbose: bool | int | OutputMode = OutputMode.PROGRESS,
    restart_from: VmecOutput | VmecWOut | None = None,
    iteration_callback: typing.Callable[[SolverState], bool | None] | None = None,
    raise_on_failure: bool = True,
) -> VmecOutput:
    """Run VMEC++ using the provided input. This is the main entrypoint for both fixed-
    and free-boundary calculations.

    Args:
        input: a VmecInput instance, corresponding to the contents of a classic VMEC input file
        magnetic_field: the external magnetic field of a free-boundary run, used instead of the
            mgrid file in the input: either a MagneticFieldResponseTable, which is weighted by
            `input.extcur` and interpolated like an mgrid, or a :data:`MagneticFieldFunction`
            ``b_r, b_phi, b_z = f(r, phi, z)`` evaluated at the plasma boundary points.
        max_threads: maximum number of threads that VMEC++ should spawn. The actual number might still
            be lower that this in case there are too few flux surfaces to keep these many threads
            busy. If None, a number of threads equal to the number of logical cores is used.
        verbose: controls the output format. Accepts bool for backward compatibility:
            0. silent, no logging (False)
            1. legacy table output (True)
            2. animated progress bar for TTY enabled terminals
            3. animated progress bar for non-TTY outputs (e.g. Jupyter)
        restart_from: if present, VMEC++ is initialized using the converged equilibrium from the
            provided VmecOutput or VmecWOut (e.g. loaded with `VmecWOut.from_wout_file`). This can dramatically decrease the number of iterations to
            convergence when running VMEC++ on a configuration that is very similar to the `restart_from` equilibrium.
            If `input.mpol`/`input.ntor` is a sequence (see below), this is used to hot-restart
            only the first continuation step; later steps always hot-restart from the previous one.
        iteration_callback: called once per force iteration with a :class:`SolverState`
            of the state just reached, after every thread has finished the step. Returning
            ``False`` stops the run, which then returns the outputs of that state with
            ``wout.ier_flag`` reporting no convergence; returning ``None`` or ``True`` continues.
            An exception raised inside the callback stops the run and propagates, and a return
            value that does not convert to a bool stops the run with a ``TypeError``. With
            ``ncurr = 1`` the callback may change the values of ``state.curr_h``, the
            enclosed current the following force evaluations prescribe.
        raise_on_failure: if false, a run that fails to converge returns NaN in every traced
            field of the output, and NaN derivatives, instead of raising. This uses the
            differentiable fixed-boundary solver, so it is limited like a traced boundary:
            no C++ tables, and no ``restart_from``, ``magnetic_field`` or ``iteration_callback``.
            Input-validation errors still raise.

    If `input.mpol` and/or `input.ntor` is a sequence rather than a plain int, `run` performs
    continuation in Fourier resolution: each entry pairs with the corresponding `input.ns_array`
    entry (a scalar mpol/ntor broadcasts to every step), and each step is solved in turn,
    hot-restarting from the previous step's solution interpolated to the new resolution (see
    `interpolate_solution`).

    Example:
        >>> import vmecpp
        >>> path = "examples/data/solovev.json"
        >>> vmec_input = vmecpp.VmecInput.from_file(path)
        >>> output = vmecpp.run(vmec_input, verbose=False, max_threads=1)
        >>> round(output.wout.b0, 10) # Exact value may differ by C library
        0.2033313711
    """
    input = VmecInput.model_validate(input)

    traceable = ("rbc", "zbs", "phiedge", *autodiff_wout.PROFILE_PARAMETERS)
    if not raise_on_failure or any(
        isinstance(getattr(input, name), jax.core.Tracer) for name in traceable
    ):
        if iteration_callback is not None:
            msg = "run() with a traced boundary does not support iteration_callback"
            raise NotImplementedError(msg)
        if max_threads is not None and max_threads <= 0:
            msg = "The number of threads must be >=1; pass None to use all available threads"
            raise ValueError(msg)
        return _run_traced(
            input,
            magnetic_field,
            max_threads=max_threads,
            verbose=verbose,
            restart_from=restart_from,
            raise_on_failure=raise_on_failure,
        )

    if not isinstance(input.mpol, int) or not isinstance(input.ntor, int):
        if isinstance(restart_from, VmecWOut):
            msg = "Fourier continuation requires restart_from to be a VmecOutput"
            raise TypeError(msg)
        return _run_fourier_continuation(
            input,
            magnetic_field,
            max_threads=max_threads,
            verbose=verbose,
            restart_from=restart_from,
            iteration_callback=iteration_callback,
        )

    cpp_indata = input._to_cpp_vmecindata()

    if restart_from is None:
        initial_state = None
    elif isinstance(restart_from, VmecWOut):
        for name in ("lasym", "mpol", "ntor"):
            if getattr(restart_from, name) != getattr(input, name):
                msg = (
                    f"Mismatch in variable '{name}' between hot restart wout "
                    f"({getattr(restart_from, name)}) and input ({getattr(input, name)})."
                )
                raise HotRestartMismatchError(msg)
        initial_state = _vmecpp.HotRestartState(
            wout=restart_from._to_cpp_wout(), indata=cpp_indata
        )
    else:
        initial_state = _vmecpp.HotRestartState(
            wout=restart_from.wout._to_cpp_wout(),
            indata=restart_from.input._to_cpp_vmecindata(),
        )

    if max_threads is not None and max_threads <= 0:
        msg = (
            "The number of threads must be >=1. To automatically use all "
            "available threads, pass max_threads=None"
        )
        raise RuntimeError(msg)

    _verbose = _output_mode(verbose)

    cpp_iteration_callback = None
    if iteration_callback is not None:
        user_callback = iteration_callback

        def forward(cpp_state: _vmecpp.SolverState) -> bool | None:
            state = _LazySolverState._from_cpp_lazy(cpp_state)
            keep_going = user_callback(state)
            cpp_state.curr_h = state.curr_h
            return keep_going

        cpp_iteration_callback = forward

    if magnetic_field is None:
        cpp_output_quantities = _vmecpp.run(
            cpp_indata,
            initial_state=initial_state,
            max_threads=max_threads,
            verbose=_verbose.value,
            iteration_callback=cpp_iteration_callback,
        )
    elif isinstance(magnetic_field, MagneticFieldResponseTable):
        # magnetic_response_table takes precedence anyway, but let's be explicit, to ensure
        # we don't silently use the mgrid file in input, instead of the magnetic_response_table object.
        cpp_indata.mgrid_file = "NONE"
        cpp_output_quantities = _vmecpp.run(
            cpp_indata,
            magnetic_response_table=magnetic_field._to_cpp_magnetic_field_response_table(),
            initial_state=initial_state,
            max_threads=max_threads,
            verbose=_verbose.value,
            iteration_callback=cpp_iteration_callback,
        )
    elif callable(magnetic_field):
        cpp_indata.mgrid_file = "NONE"
        cpp_output_quantities = _vmecpp.run(
            cpp_indata,
            magnetic_field=magnetic_field,
            initial_state=initial_state,
            max_threads=max_threads,
            verbose=_verbose.value,
            iteration_callback=cpp_iteration_callback,
        )
    else:
        msg = (
            "magnetic_field must be a MagneticFieldResponseTable or a callable, but is "
            f"{type(magnetic_field).__name__}"
        )
        raise TypeError(msg)

    wout = VmecWOut._from_cpp_wout(cpp_output_quantities.wout)
    return VmecOutput(
        input=input, wout=wout, **_output_tables_from_cpp(cpp_output_quantities)
    )


def has_exact_force_jacobian() -> bool:
    """Returns true if this build has the exact force Jacobian (Enzyme plugin).

    This is a static build feature, cheap to query and independent of any
    particular equilibrium: it does not require creating a `VmecModel`. Use it
    to check ahead of time whether reverse-mode differentiation through
    `vmecpp.autodiff` is available in the current installation. A model's
    `has_exact_force_jacobian` property additionally depends on that model's
    force-balance formulation and can be false even when this function is true.
    """
    return bool(_vmecpp.VMECPP_ENABLE_ENZYME)


def is_vmec2000_input(input_file: Path) -> bool:
    """Returns true if the input file looks like a Fortran VMEC/VMEC2000 INDATA file."""
    # we peek at the first few non-blank, non-comment lines in the file:
    # if one of them is "&INDATA", then this is an INDATA file
    with open(input_file) as f:
        for line in f:
            stripped_line = line.strip()
            if not stripped_line or stripped_line.startswith("!"):
                continue
            # Fortran namelist group names are case-insensitive
            return stripped_line.split()[0].upper() == "&INDATA"
    return False


@contextlib.contextmanager
def ensure_vmecpp_input(input_path: Path) -> Generator[Path, None, None]:
    """If input_path looks like a Fortran INDATA file, convert it to a VMEC++ JSON input
    and return the path to this new JSON file.

    Otherwise assume it is a VMEC++ json input: simply return the input_path unchanged.
    """
    if is_vmec2000_input(input_path):
        logger.debug(
            f"VMEC++ is being run with input file '{input_path}', which looks like "
            "a Fortran INDATA file. It will be converted to a VMEC++ JSON input "
            "on the fly. Please consider permanently converting the input to a "
            " VMEC++ input JSON using the //third_party/indata2json tool."
        )

        # We also add the PID to the output file to ensure that the output file
        # is different for multiple processes that run indata_to_json
        # concurrently on the same input, as it happens e.g. when the SIMSOPT
        # wrapper is run under `mpirun`.
        configuration_name = _util.get_vmec_configuration_name(input_path)
        output_file = input_path.with_name(f"{configuration_name}.{os.getpid()}.json")

        vmecpp_input_path = _util.indata_to_json(
            input_path, output_override=output_file
        )
        assert vmecpp_input_path == output_file.resolve()
        try:
            yield vmecpp_input_path
        finally:
            os.remove(vmecpp_input_path)
    else:
        # if the file is not a VMEC2000 indata file, we assume
        # it is a VMEC++ JSON input file
        yield input_path


@contextlib.contextmanager
def ensure_vmec2000_input(input_path: Path) -> Generator[Path, None, None]:
    """If input_path does not look like a VMEC2000 INDATA file, assume it is a VMEC++
    JSON input file, convert it to VMEC2000's format and return the path to the
    converted file.

    Otherwise simply return the input_path unchanged.

    Given a VMEC++ JSON input file with path 'path/to/[input.]NAME[.json]' the converted
    INDATA file will have path 'some/tmp/dir/input.NAME'.
    A temporary directory is used in order to avoid race conditions when calling this
    function multiple times on the same input concurrently; the `NAME` section of the
    file name is preserved as it is common to have logic that extracts it and re-uses
    it e.g. to decide how related files should be called.
    """

    if is_vmec2000_input(input_path):
        # nothing to do: must yield result on first generator call,
        # then exit (via a return)
        yield input_path
        return

    vmecpp_input_basename = input_path.name.removesuffix(".json").removeprefix("input.")
    indata_file = f"input.{vmecpp_input_basename}"

    with open(input_path) as vmecpp_json_f:
        vmecpp_json_dict = json.load(vmecpp_json_f)

    indata_contents = _util.vmecpp_json_to_indata(vmecpp_json_dict)

    # Otherwise we actually need to perform the JSON -> INDATA conversion.
    # We need the try/finally in order to correctly clean up after
    # ourselves even in case of errors raised from the body of the `with`
    # in user code.
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / indata_file
        with open(out_path, "w") as out_f:
            out_f.write(indata_contents)
        yield out_path


def set_profile(
    vmec_input: VmecInput,
    field: typing.Literal["pressure", "iota", "current"],
    f: typing.Callable[[np.ndarray], np.ndarray],
) -> VmecInput:
    """Populate a line segment profile using callable ``f``.

    This allows users to set a precise pressure/iota/curent profile on flux
    surfaces without any precision loss by fitting the profile to e.g.
    experimental data first.

    The callable is evaluated on all unique ``s`` values required for the
    multi-grid steps (full and half grids). The resulting knots and values are
    stored in the auxiliary arrays for the chosen profile. Therefore you should
    populate the multigrid ``ns_array`` resolutions before calling this function.

    Args:
        vmec_input: The vmec input to be modified.
        field: The profile quantity to set.
        f: A callable taking an array of flux coordinates ``s`` and returning
            the value of the selected quantity (pressure/iota/current)
    Returns:
        A modified copy of the given ``VmecInput``.
    """
    s_values: set[float] = set()
    for ns in vmec_input.ns_array:
        full_grid = np.linspace(0.0, 1.0, ns)
        half_grid = full_grid - 0.5 * (full_grid[1] - full_grid[0])
        s_values.update(full_grid)
        s_values.update(half_grid)
    knots = np.array(np.sort(np.array(list(s_values))))
    values = np.array(f(knots))
    if field == "pressure":
        return vmec_input.model_copy(
            update={
                "pmass_type": "line_segment",
                "am_aux_s": knots,
                "am_aux_f": values,
                "am": np.array([]),
            }
        )
    if field == "iota":
        return vmec_input.model_copy(
            update={
                "piota_type": "line_segment",
                "ai_aux_s": knots,
                "ai_aux_f": values,
                "ai": np.array([]),
            }
        )
    if field == "current":
        return vmec_input.model_copy(
            update={
                "pcurr_type": "line_segment_i",
                "ac_aux_s": knots,
                "ac_aux_f": values,
                "ac": np.array([]),
            }
        )
    msg = "field must be one of 'pressure', 'iota', 'current'"
    raise ValueError(msg)


# Backwards compatible name
populate_raw_profile = set_profile


# Ordered this way to ensure run, VmecInput, and VmecOutput are the first three
# items in the generated documentation.
__all__ = [  # noqa: RUF022
    "HotRestartMismatchError",
    "run",
    "interpolate_solution",
    "rescale",
    "VmecInput",
    "VmecOutput",
    "VmecWOut",
    "JxBOut",
    "Mercier",
    "Threed1Volumetrics",
    "MakegridParameters",
    "MagneticFieldFunction",
    "MagneticFieldResponseTable",
    "FreeBoundaryMethod",
    "IterationStyle",
    "set_profile",
    "iterate",
    "solve_equilibrium",
    "solve_multigrid",
    "IterationResult",
    "IterationState",
    "SolverState",
    "HalfGridFields",
    "has_exact_force_jacobian",
]
