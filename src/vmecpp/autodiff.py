"""JAX access to an in-memory VMEC++ solve and its implicit derivatives.

The solver is deliberately kept outside the JAX trace. A forward call runs
VMEC++ through the C++ model. Its JVP solves the interior force system for the
state tangents of the boundary and profile tangents, and the transpose of that JVP solves
the transposed system for the cotangents, so ``jax.jvp``, ``jax.jacfwd`` and
``jax.linearize`` take the first and ``jax.grad`` and ``jax.jacrev`` the second.
Both use one factorization of the interior force Jacobian per solved state.

The solve pins the m=1 poloidal-origin gauge (``VmecInput.always_fix_m1_gauge``):
the native iteration lets that gauge drift under its force until ``fsqz`` drops
below 1e-6 and freezes it wherever it is, so the converged state would depend on
the iteration history and the fixed-gauge force Jacobian would not describe it.
With the gauge pinned, the gauge entries of the state are a linear function of
the boundary, and the VJP pulls them back to the boundary like the boundary
entries themselves.

The first public parameterization is the fixed-boundary case, with either a
prescribed iota or a prescribed toroidal current profile (``ncurr``). The
differentiable parameter is one dense array with rows ``rbc`` and ``zbs`` and
shape ``(2, mpol, 2 * ntor + 1)``. This first solver wrapper deliberately
supports the stellarator-symmetric fixed-boundary case. The geometry API
itself already supports asymmetric snapshots. Power-series profile parameters
and ``phiedge`` are differentiable as well; free-boundary parameters are not.
"""

from __future__ import annotations

import collections
import functools
import itertools
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from jax.core import ShapedArray
from jax.custom_derivatives import SymbolicZero
from jax.extend import core as jax_core
from jax.interpreters import ad, batching, mlir

from vmecpp import autodiff_wout, geometry
from vmecpp.cpp import _vmecpp  # type: ignore

_GEOMETRY_COEFFICIENTS = (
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


def _cpp_geometry_flat(value, ns: int, mpol: int, ntor: int) -> np.ndarray:
    shape = (ns, mpol, ntor + 1)
    arrays = [
        np.asarray(value.toroidal_flux, dtype=np.float64).reshape(ns),
        np.asarray(value.poloidal_flux, dtype=np.float64).reshape(ns),
    ]
    coefficients = value.coefficients
    for name in _GEOMETRY_COEFFICIENTS:
        raw = np.asarray(getattr(coefficients, name), dtype=np.float64)
        raw = np.zeros(shape, dtype=np.float64) if raw.size == 0 else raw.reshape(shape)
        arrays.append(raw.ravel())
    return np.concatenate(arrays)


def _make_indata(template, boundary: np.ndarray, profiles=None):
    indata = template.copy()
    indata.rbc[...] = boundary[0]
    indata.zbs[...] = boundary[1]
    for name, value in (profiles or {}).items():
        setattr(indata, name, float(value) if np.ndim(value) == 0 else value)
    return indata


def _key(solver_id: int, boundary: np.ndarray, profiles: dict) -> tuple[int, bytes]:
    values = [
        (name, np.shape(value), np.asarray(value).tobytes())
        for name, value in sorted(profiles.items())
    ]
    return solver_id, repr((np.asarray(boundary).tobytes(), values)).encode()


# VmecModel.status's integer value for vmecpp::VmecStatus::SUCCESSFUL_TERMINATION (see
# common/util/util.h); every other status, including NORMAL_TERMINATION (no fatal
# error, but the iteration budget was exhausted before ftol was met), means the step
# did not converge.
_VMEC_STATUS_SUCCESSFUL_TERMINATION = 11

# Recent forward solves, keyed by solver and parameters: the solved state, the
# forward output and, from the latest VJP until a solve or VJP at other
# parameters, the LU factors of the transposed interior system. NumPy data only,
# since JAX retains callback closures.
_FORWARD_SOLVES: collections.OrderedDict[tuple[int, bytes], dict[str, Any]] = (
    collections.OrderedDict()
)
_FORWARD_SOLVES_SIZE = 2
# Unique per solver, so solvers of different inputs never share a cache entry.
_SOLVER_IDS = itertools.count()

_MU_0 = 4.0e-7 * np.pi


def _solve_model(template, boundary: np.ndarray, profiles=None):
    """Run all requested VMEC++ resolutions and return the final model.

    Each entry of ``ns_array`` converges to its own ``ftol_array`` entry.
    Coarse, non-final steps are allowed to exhaust their iteration budget
    without reaching ``ftol``: their only job is to hand a good initial guess
    to the next, finer step, exactly as ``vmecpp.run`` treats them. The final
    step is the one that must actually converge; a schedule truncated to its
    first steps for a cheap solve is only valid if its new last step is
    standalone-convergent.
    """
    indata = _make_indata(template, boundary, profiles)
    indata.always_fix_m1_gauge = True
    resolutions = [int(value) for value in np.asarray(indata.ns_array)]
    model = None
    for ns in resolutions:
        if ns < 3:
            continue
        if model is None:
            model = _vmecpp.VmecModel.create(indata, ns)
        else:
            model.refine_to(ns)
        model.solve()
    if model is None:
        error_message = "VMEC input has no resolution with ns >= 3"
        raise ValueError(error_message)
    if model.status != _VMEC_STATUS_SUCCESSFUL_TERMINATION:
        error_message = (
            f"VMEC++ did not converge at the final multi-grid step (ns = {model.ns}): "
            f"status {model.status}, ftol = {model.ftolv:.3e}, final force residuals "
            f"fsqr = {model.fsqr:.3e}, fsqz = {model.fsqz:.3e}, fsql = {model.fsql:.3e}. "
            "If ns_array was truncated to its first steps, its new last entry must be "
            "standalone-convergent at its own ftol_array/niter_array entry."
        )
        raise RuntimeError(error_message)
    return model


def _span_slices(model) -> dict[str, slice]:
    """Return slices in VmecModel's canonical active-state ordering."""
    names: list[str] = ["r_cc"]
    if model.lthreed:
        names.append("r_ss")
    if model.lasym:
        names.append("r_sc")
    if model.lasym and model.lthreed:
        names.append("r_cs")
    names.append("z_sc")
    if model.lthreed:
        names.append("z_cs")
    if model.lasym:
        names.append("z_cc")
    if model.lasym and model.lthreed:
        names.append("z_ss")
    names.append("lambda_sc")
    if model.lthreed:
        names.append("lambda_cs")
    if model.lasym:
        names.append("lambda_cc")
    if model.lasym and model.lthreed:
        names.append("lambda_ss")
    span_size = model.ns * model.mpol * (model.ntor + 1)
    return {
        name: slice(index * span_size, (index + 1) * span_size)
        for index, name in enumerate(names)
    }


def _interior_and_boundary(model) -> tuple[np.ndarray, np.ndarray]:
    slices = _span_slices(model)
    state_size = int(np.asarray(model.get_state()).size)
    boundary: list[int] = []
    modes_per_surface = model.mpol * (model.ntor + 1)
    edge_start = (model.ns - 1) * modes_per_surface
    for name in (
        "r_cc",
        "r_ss",
        "r_sc",
        "r_cs",
        "z_sc",
        "z_cs",
        "z_cc",
        "z_ss",
    ):
        if name in slices:
            span = slices[name]
            boundary.extend(range(span.start + edge_start, span.stop))
    boundary_array = np.asarray(sorted(boundary), dtype=np.int64)
    interior_array = np.setdiff1d(np.arange(state_size), boundary_array)
    return interior_array, boundary_array


def _gauge_entries(model) -> np.ndarray:
    """State entries holding the m=1 poloidal-origin gauge on interior surfaces.

    ``FourierCoeffs::m1Constraint`` stores ``(r_ss - z_cs) / 2`` for ``m = 1``
    in the ``z_cs`` slot. Its force is zeroed when the gauge is fixed, so with
    ``always_fix_m1_gauge`` the solve leaves these entries at the initial guess:
    the boundary value scaled by ``sqrt(s)`` on every surface. The ``n = 0``
    entry is identically zero and is left to the structural deflation. Modes
    excluded by the geometry resolution are zeroed during force evaluation.
    """
    if not model.lthreed or model.mpol_geometry <= 1:
        return np.zeros(0, dtype=np.int64)
    slices = _span_slices(model)
    modes_per_surface = model.mpol * (model.ntor + 1)
    span = slices["z_cs"]
    entries = [
        span.start + j * modes_per_surface + 1 * (model.ntor + 1) + n
        for j in range(1, model.ns - 1)
        for n in range(1, model.ntor_geometry + 1)
    ]
    return np.asarray(entries, dtype=np.int64)


def _gauge_radial_weight(model, gauge: np.ndarray) -> np.ndarray:
    """``sqrt(s_j)`` for every gauge entry: the factor mapping the boundary gauge
    to surface ``j`` in ``FourierGeometry::interpFromBoundaryAndAxis``."""
    modes_per_surface = model.mpol * (model.ntor + 1)
    span_start = _span_slices(model)["z_cs"].start
    surface = (gauge - span_start) // modes_per_surface
    return np.sqrt(surface / (model.ns - 1.0))


def _pull_gauge_back_to_boundary(
    model, state_bar: np.ndarray, gauge: np.ndarray
) -> np.ndarray:
    """Fold the gauge cotangents onto the boundary gauge entries they derive from."""
    result = state_bar.copy()
    modes_per_surface = model.mpol * (model.ntor + 1)
    span_start = _span_slices(model)["z_cs"].start
    mode = (gauge - span_start) % modes_per_surface
    edge = span_start + (model.ns - 1) * modes_per_surface + mode
    np.add.at(result, edge, _gauge_radial_weight(model, gauge) * state_bar[gauge])
    result[gauge] = 0.0
    return result


def _boundary_from_state_vjp(model, state_bar: np.ndarray) -> np.ndarray:
    """Transpose the fixed-boundary parser for a symmetric input."""
    if model.lasym:
        error_message = (
            "DifferentiableVmec currently requires lasym=false; the asymmetric "
            "poloidal-origin shift is not a differentiable parameterization"
        )
        raise RuntimeError(error_message)
    slices = _span_slices(model)
    mpol = model.mpol
    ntor = model.ntor
    modes_per_surface = mpol * (ntor + 1)
    edge = model.ns - 1
    result = np.zeros((2, mpol, 2 * ntor + 1), dtype=np.float64)

    def edge_value(name: str, m: int, n: int) -> float:
        if name not in slices:
            return 0.0
        values = state_bar[slices[name]]
        return float(values[edge * modes_per_surface + m * (ntor + 1) + n])

    # Undo the state scaling and the m=1 gauge transform used by
    # Boundaries::ensureM1Constrained. The boundary parser itself is the
    # transpose of the positive/negative-toroidal-mode accumulation below.
    rbcc_bar = np.zeros((mpol, ntor + 1))
    zbsc_bar = np.zeros((mpol, ntor + 1))
    rbss_bar = np.zeros((mpol, ntor + 1))
    zbcs_bar = np.zeros((mpol, ntor + 1))
    for m in range(mpol):
        for n in range(ntor + 1):
            if m >= model.mpol_geometry or n > model.ntor_geometry:
                continue
            scale = (1.0 if m == 0 else np.sqrt(2.0)) * (
                1.0 if n == 0 else np.sqrt(2.0)
            )
            rbcc_bar[m, n] = edge_value("r_cc", m, n) / scale
            zbsc_bar[m, n] = edge_value("z_sc", m, n) / scale
            if model.lthreed:
                rbss_bar[m, n] = edge_value("r_ss", m, n) / scale
                zbcs_bar[m, n] = edge_value("z_cs", m, n) / scale
    if model.lthreed and mpol > 1:
        for n in range(ntor + 1):
            r_bar = rbss_bar[1, n]
            z_bar = zbcs_bar[1, n]
            rbss_bar[1, n] = 0.5 * (r_bar + z_bar)
            zbcs_bar[1, n] = 0.5 * (r_bar - z_bar)

    if model.have_to_flip_theta:
        for m in range(1, mpol):
            parity = 1.0 if m % 2 == 0 else -1.0
            rbcc_bar[m] *= parity
            zbsc_bar[m] *= -parity
            if model.lthreed:
                rbss_bar[m] *= -parity
                zbcs_bar[m] *= parity

    for m in range(mpol):
        for signed_n in range(-ntor, ntor + 1):
            source = ntor + signed_n
            target = abs(signed_n)
            sign = 1.0 if signed_n > 0 else -1.0 if signed_n < 0 else 0.0
            result[0, m, source] += rbcc_bar[m, target]
            if model.lthreed and m > 0:
                result[0, m, source] += sign * rbss_bar[m, target]
            if m > 0:
                result[1, m, source] += zbsc_bar[m, target]
            if model.lthreed:
                result[1, m, source] -= sign * zbcs_bar[m, target]
    return result


def _boundary_to_state_jvp(
    model, boundary_dot: np.ndarray, gauge: np.ndarray
) -> np.ndarray:
    """The prescribed state entries along ``boundary_dot``, the edge and the pinned
    gauge: the transpose of :func:`_boundary_from_state_vjp` and
    :func:`_pull_gauge_back_to_boundary`."""
    if model.lasym:
        error_message = (
            "DifferentiableVmec currently requires lasym=false; the asymmetric "
            "poloidal-origin shift is not a differentiable parameterization"
        )
        raise RuntimeError(error_message)
    slices = _span_slices(model)
    mpol = model.mpol
    ntor = model.ntor
    m = np.arange(mpol)[:, None]
    n = np.arange(ntor + 1)[None, :]
    signed_n = np.arange(-ntor, ntor + 1)
    target = np.abs(signed_n)
    sign = np.sign(signed_n).astype(np.float64)
    positive_m = m > 0
    rbcc = np.zeros((mpol, ntor + 1))
    zbsc = np.zeros((mpol, ntor + 1))
    rbss = np.zeros((mpol, ntor + 1))
    zbcs = np.zeros((mpol, ntor + 1))
    for k, n_abs in enumerate(target):
        rbcc[:, n_abs] += boundary_dot[0, :, k]
        zbsc[:, n_abs] += positive_m[:, 0] * boundary_dot[1, :, k]
        if model.lthreed:
            rbss[:, n_abs] += positive_m[:, 0] * sign[k] * boundary_dot[0, :, k]
            zbcs[:, n_abs] -= sign[k] * boundary_dot[1, :, k]

    if model.have_to_flip_theta:
        parity = np.where(m % 2 == 0, 1.0, -1.0)
        rbcc *= parity
        zbsc *= np.where(positive_m, -parity, 1.0)
        rbss *= np.where(positive_m, -parity, 1.0)
        zbcs *= parity
    if model.lthreed and mpol > 1:
        r_dot = rbss[1].copy()
        rbss[1] = 0.5 * (r_dot + zbcs[1])
        zbcs[1] = 0.5 * (r_dot - zbcs[1])

    scale = np.where(m == 0, 1.0, np.sqrt(2.0)) * np.where(n == 0, 1.0, np.sqrt(2.0))
    resolved = (m < model.mpol_geometry) & (n <= model.ntor_geometry)
    state_dot = np.zeros(int(np.asarray(model.get_state()).size))
    modes_per_surface = mpol * (ntor + 1)
    edge = (model.ns - 1) * modes_per_surface
    for name, values in (
        ("r_cc", rbcc),
        ("r_ss", rbss),
        ("z_sc", zbsc),
        ("z_cs", zbcs),
    ):
        if name in slices:
            start = slices[name].start + edge
            state_dot[start : start + modes_per_surface] = np.where(
                resolved, values / scale, 0.0
            ).ravel()
    if gauge.size:
        span_start = slices["z_cs"].start
        mode = (gauge - span_start) % modes_per_surface
        state_dot[gauge] = (
            _gauge_radial_weight(model, gauge) * state_dot[span_start + edge + mode]
        )
    return state_dot


_DIFFERENCE_STEP = 3.0e-9
"""Relative step of a differenced Hessian product at the balance of truncation and
roundoff along the soft modes."""


def _force_product(model, vector: np.ndarray, *, exact: bool = True) -> np.ndarray:
    """``H v`` from Enzyme or from a central difference of the force."""
    vector = np.ascontiguousarray(vector)
    product = (
        model.exact_hessian_vector_product(vector)
        if exact
        else model.hessian_vector_product(vector, _DIFFERENCE_STEP)
    )
    return np.asarray(product, dtype=np.float64)


def _structural_nullfree_interior(
    model,
    interior: np.ndarray,
    n_probe: int = 6,
    tol: float = 1.0e-9,
    seed: int = 0,
    *,
    exact: bool = True,
) -> np.ndarray:
    """Interior DOFs that actually enter the force.

    The augmented Hessian has a structural null space: state-independent gauge
    and parity modes that no force depends on and that produce no force. They
    make the transposed interior system singular, and the objective cotangent
    generally has a component outside its range, so the adjoint solve is
    inconsistent and stagnates rather than converging. In two dimensions the
    surviving null directions happen to stay orthogonal to the cotangent; in
    three dimensions the extra ``r_ss``, ``z_cs`` and ``lambda_cs`` blocks bring
    in modes that do not, which is why this deflation is not optional there.

    A DOF is kept when both its Hessian column and its row are nonzero. Column
    ``i`` is zero iff ``(H^T v)[i] = 0`` for random ``v``, and row ``i`` is zero
    iff ``(H v)[i] = 0``, so a handful of probes finds every structural zero. The
    set depends only on the mode structure, not on the state, so it is detected
    once per model and reused across adjoint solves. Differenced products have no
    transpose, and the rows alone then decide.
    """
    state_size = int(np.asarray(model.get_state()).size)
    generator = np.random.default_rng(seed)
    column = np.zeros(state_size)
    row = np.zeros(state_size)
    for _ in range(n_probe):
        probe = np.ascontiguousarray(generator.standard_normal(state_size))
        if exact:
            column = np.maximum(
                column,
                np.abs(
                    np.asarray(
                        model.exact_hessian_vector_product_transpose(probe),
                        dtype=np.float64,
                    )
                ),
            )
        row = np.maximum(row, np.abs(_force_product(model, probe, exact=exact)))
    if not exact:
        column = row
    threshold = tol * max(column.max(), row.max(), 1.0)
    keep = [i for i in interior if column[i] > threshold and row[i] > threshold]
    if not keep:
        error_message = (
            "VMEC++ adjoint: the interior force operator is entirely structurally "
            "null; the model is not in a differentiable state"
        )
        raise RuntimeError(error_message)
    return np.asarray(keep, dtype=np.int64)


class _BlockTridiagonal:
    """A matrix that is block tridiagonal in the surface index, solved by block LU.

    ``surface[k]`` is the surface of unknown ``k``. Unknowns on the same surface
    form one diagonal block; ``lower[j]`` and ``upper[j]`` couple surface ``j`` to
    ``j - 1`` and ``j + 1``. Blocks are stored dense and padded to the largest
    surface.
    """

    def __init__(self, surface: np.ndarray) -> None:
        self.surface = surface
        self.ns = int(surface.max()) + 1
        self.members = [np.nonzero(surface == j)[0] for j in range(self.ns)]
        self.local = np.zeros(surface.size, dtype=np.int64)
        for members in self.members:
            self.local[members] = np.arange(members.size)
        width = max(members.size for members in self.members)
        # the lower, diagonal and upper blocks in one array, set by flat position
        self.blocks = np.zeros((3, self.ns, width, width))
        self.lower, self.diagonal, self.upper = self.blocks
        self._lu: list[tuple[np.ndarray, np.ndarray]] = []
        self._lowers: list[np.ndarray] = []
        self._uppers: list[np.ndarray] = []
        self._factors: Any = None

    def _block(self, blocks: np.ndarray, j: int, k: int) -> np.ndarray:
        return blocks[j, : self.members[j].size, : self.members[k].size]

    def matvec(self, vector: np.ndarray) -> np.ndarray:
        result = np.zeros_like(vector)
        for j, members in enumerate(self.members):
            result[members] = self._block(self.diagonal, j, j) @ vector[members]
            if j > 0:
                result[members] += (
                    self._block(self.lower, j, j - 1) @ vector[self.members[j - 1]]
                )
            if j + 1 < self.ns:
                result[members] += (
                    self._block(self.upper, j, j + 1) @ vector[self.members[j + 1]]
                )
        return result

    def factorize(self) -> None:
        """Block Thomas elimination: LU-factor each Schur complement."""
        lu_blocks: list[np.ndarray] = []
        pivs: list[np.ndarray] = []
        lowers: list[np.ndarray] = [np.zeros((0, 0))]
        uppers: list[np.ndarray] = []
        for j in range(self.ns):
            schur = self._block(self.diagonal, j, j).copy()
            if j > 0:
                lower = self._block(self.lower, j, j - 1)
                upper = scipy.linalg.lu_solve(
                    (lu_blocks[-1], pivs[-1]),
                    self._block(self.upper, j - 1, j),
                    check_finite=False,
                )
                schur -= lower @ upper
                lowers.append(lower)
                uppers.append(upper)
            lu, piv = scipy.linalg.lu_factor(schur, check_finite=False)
            lu_blocks.append(lu)
            pivs.append(piv.astype(np.int32))
        uppers.append(np.zeros((0, 0)))
        self._lu = list(zip(lu_blocks, pivs, strict=True))
        self._lowers = lowers
        self._uppers = uppers
        self._factors = _vmecpp.BlockTridiagonalFactors(
            lu_blocks,
            pivs,
            lowers,
            uppers,
            [members.astype(np.int32) for members in self.members],
        )

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        if rhs.ndim == 1 or rhs.shape[1] == 1:
            vec = np.ascontiguousarray(rhs.ravel(), dtype=np.float64)
            out = np.asarray(self._factors.solve_vector(vec), dtype=np.float64)
            return out if rhs.ndim == 1 else out[:, None]
        solved: list[np.ndarray] = []
        for j, members in enumerate(self.members):
            forward = rhs[members].copy()
            if j > 0:
                forward -= self._lowers[j] @ solved[j - 1]
            solved.append(
                scipy.linalg.lu_solve(self._lu[j], forward, check_finite=False)
            )
        result = np.zeros_like(rhs, dtype=np.float64)
        for j in range(self.ns - 1, -1, -1):
            x_j = solved[j]
            if j + 1 < self.ns:
                x_j = x_j - self._uppers[j] @ solved[j + 1]
                solved[j] = x_j
            result[self.members[j]] = x_j
        return result

    def solve_transposed(self, rhs: np.ndarray) -> np.ndarray:
        """Solve with the transpose of the factored matrix.

        The factorization is ``L U`` with ``L`` block lower bidiagonal (diagonal
        blocks the Schur complements) and ``U`` unit block upper bidiagonal, so the
        transpose is solved as ``U^T`` forward and ``L^T`` backward.
        """
        forward: list[np.ndarray] = []
        for j, members in enumerate(self.members):
            z_j = rhs[members].copy()
            if j > 0:
                z_j -= self._uppers[j - 1].T @ forward[j - 1]
            forward.append(z_j)
        result = np.zeros_like(rhs, dtype=np.float64)
        x_next = None
        for j in range(self.ns - 1, -1, -1):
            z_j = forward[j]
            if x_next is not None:
                z_j = z_j - self._lowers[j + 1].T @ x_next
            x_next = scipy.linalg.lu_solve(
                self._lu[j], z_j, trans=1, check_finite=False
            )
            result[self.members[j]] = x_next
        return result


@dataclass(frozen=True)
class _AssemblyPlan:
    """The probe groups and block offsets of a block-tridiagonal force system."""

    solved_surface: np.ndarray
    state_size: int
    group_offsets: np.ndarray
    group_indices: np.ndarray
    row_offsets: np.ndarray
    row_gather: np.ndarray
    row_targets: np.ndarray


def _build_assembly_plan(
    model, solved: np.ndarray, *, transposed: bool = True
) -> _AssemblyPlan:
    state_size = int(np.asarray(model.get_state()).size)
    modes_per_surface = model.mpol * (model.ntor + 1)
    surface = np.zeros(state_size, dtype=np.int64)
    mode = np.zeros(state_size, dtype=np.int64)
    for index, span in enumerate(_span_slices(model).values()):
        local = np.arange(span.stop - span.start)
        surface[span] = local // modes_per_surface
        mode[span] = index * modes_per_surface + local % modes_per_surface
    solved_surface = surface[solved]
    ns = int(solved_surface.max()) + 1
    members = [np.nonzero(solved_surface == j)[0] for j in range(ns)]
    local_index = np.zeros(solved.size, dtype=np.int64)
    for group_members in members:
        local_index[group_members] = np.arange(group_members.size)
    width = max(group_members.size for group_members in members)
    n_modes = int(mode.max()) + 1
    group_key = (solved_surface % 3) * n_modes + mode[solved]
    order = np.argsort(group_key, kind="stable")
    boundaries = np.flatnonzero(np.diff(group_key[order])) + 1
    entry = np.full((ns + 2, n_modes), -1, dtype=np.int64)
    entry[solved_surface + 1, mode[solved]] = np.arange(solved.size)
    stride = width if transposed else 1
    probed, start = [], []
    for color in range(3):
        column_surface = solved_surface - ((solved_surface - color + 1) % 3 - 1)
        band = column_surface - solved_surface + 1
        if transposed:
            start.append(((2 - band) * ns + column_surface) * width**2 + local_index)
        else:
            start.append(((band * ns + solved_surface) * width + local_index) * width)
        probed.append(column_surface + 1)
    groups = np.split(order, boundaries)
    group_parts, gather_parts, target_parts = [], [], []
    for group in groups:
        color, probed_mode = divmod(int(group_key[group[0]]), n_modes)
        group_parts.append(solved[group].astype(np.int32))
        column = entry[probed[color], probed_mode]
        rows = np.flatnonzero(column >= 0)
        gather_parts.append(solved[rows].astype(np.int32))
        target_parts.append(
            (start[color][rows] + stride * local_index[column[rows]]).astype(np.int32)
        )
    group_offsets = np.cumsum([0, *(p.size for p in group_parts)], dtype=np.int32)
    row_offsets = np.cumsum([0, *(p.size for p in gather_parts)], dtype=np.int32)
    empty = np.zeros(0, dtype=np.int32)
    return _AssemblyPlan(
        solved_surface,
        state_size,
        group_offsets,
        np.concatenate(group_parts) if group_parts else empty,
        row_offsets,
        np.concatenate(gather_parts) if gather_parts else empty,
        np.concatenate(target_parts) if target_parts else empty,
    )


def _assemble_block_tridiagonal(
    model,
    solved: np.ndarray,
    *,
    transposed: bool = True,
    extra_models=(),
    exact: bool = True,
    plan: _AssemblyPlan | None = None,
) -> _BlockTridiagonal:
    """``H^T`` or ``H`` restricted to ``solved`` from coloured Hessian products on one
    thread per model.

    ``extra_models`` hold the state of ``model``.

    The force on surface ``j`` depends only on the state on surfaces ``j - 1``,
    ``j`` and ``j + 1``, so the operator is block tridiagonal in the surface index.
    One product ``H p`` with ``p`` the indicator of every solved entry of one
    mode on the surfaces ``j % 3 == c`` recovers all of those columns at once:
    rows on surface ``i`` can only come from the one probed surface among
    ``i - 1, i, i + 1``. That is ``3 * (modes per surface)`` products in total,
    independent of ``ns``. ``H`` rather than ``H^T`` is probed because the
    forward product is several times cheaper; the transpose is taken on storage.
    """
    if plan is None:
        plan = _build_assembly_plan(model, solved, transposed=transposed)
    matrix = _BlockTridiagonal(plan.solved_surface)
    _vmecpp.assemble_block_tridiagonal(
        [model, *extra_models],
        plan.state_size,
        plan.group_offsets,
        plan.group_indices,
        plan.row_offsets,
        plan.row_gather,
        plan.row_targets,
        matrix.blocks.reshape(-1),
        exact,
        _DIFFERENCE_STEP,
    )
    return matrix


@dataclass(frozen=True)
class _Factorization:
    """The transposed interior force system of one solved state, LU-factored."""

    interior: np.ndarray
    prescribed: np.ndarray
    gauge: np.ndarray
    matrix: _BlockTridiagonal


def _factorize(model) -> _Factorization:
    """Assemble and factor ``H^T`` on the interior of the model's evaluated state."""
    interior, boundary = _interior_and_boundary(model)
    # The pinned gauge entries are prescribed by the boundary, like the boundary
    # entries themselves: they leave the interior system and are pulled back.
    gauge = _gauge_entries(model)
    interior = np.setdiff1d(interior, gauge)
    prescribed = np.concatenate([boundary, gauge])
    # Deflate the structural null space; without this the transposed
    # interior system is singular and inconsistent in 3D.
    interior = _structural_nullfree_interior(model, interior)
    matrix = _assemble_block_tridiagonal(model, interior)
    matrix.factorize()
    return _Factorization(interior, prescribed, gauge, matrix)


def _require_exact_force_jacobian(model) -> None:
    if not getattr(model, "has_exact_force_jacobian", False):
        error_message = (
            "This VMEC++ build has no exact residual transpose. Rebuild with "
            "VMECPP_ENABLE_ENZYME to differentiate a solved equilibrium. "
            "No finite-difference derivative is used."
        )
        raise RuntimeError(error_message)
    if not model.always_fix_m1_gauge:
        error_message = (
            "VMEC++ adjoint: the model was solved with a free m=1 gauge; the exact "
            "force Jacobian describes the solve only with always_fix_m1_gauge"
        )
        raise RuntimeError(error_message)


def _implicit_vjps(
    model,
    geometry_bars: np.ndarray,
    with_profiles: bool = False,
    factorization: _Factorization | None = None,
) -> tuple[np.ndarray, np.ndarray, _Factorization | None]:
    """Boundary and half-grid profile cotangents of each row of ``geometry_bars``, and
    the factorization of the transposed interior system that serves them all."""
    _require_exact_force_jacobian(model)
    geometry_bars = np.asarray(geometry_bars, dtype=np.float64).reshape(
        -1, np.shape(geometry_bars)[-1]
    )
    ns = model.ns
    state = np.ascontiguousarray(np.asarray(model.get_state(), dtype=np.float64))
    boundary_bars = []
    profile_bars = []
    for geometry_bar in geometry_bars:
        # The VJP products use the model's state buffers as scratch, so each
        # cotangent starts from the solved state.
        model.set_state(state)
        state_bar = np.asarray(
            model.geometry_state_vjp(geometry_bar[2 * ns :], geometry_bar[ns : 2 * ns]),
            dtype=np.float64,
        )
        model.set_state(state)
        model.evaluate(2, 2, True)
        if factorization is None:
            factorization = _factorize(model)
        interior = factorization.interior
        prescribed = factorization.prescribed
        embedded = np.zeros(state.size)
        embedded[interior] = factorization.matrix.solve(state_bar[interior])
        transposed = np.asarray(
            model.exact_hessian_vector_product_transpose(
                np.ascontiguousarray(embedded)
            ),
            dtype=np.float64,
        )
        # The interior rows of the same product are the residual of the direct
        # solve: a free check that the assembly and the factorization are sound.
        residual = float(np.linalg.norm(transposed[interior] - state_bar[interior]))
        residual_scale = max(float(np.linalg.norm(state_bar[interior])), 1.0e-300)
        if residual > 1.0e-6 * residual_scale:
            error_message = (
                "VMEC++ implicit adjoint solve failed: relative residual "
                f"{residual / residual_scale:.3e}"
            )
            raise RuntimeError(error_message)
        full_state_bar = np.zeros(state.size)
        full_state_bar[prescribed] = state_bar[prescribed] - transposed[prescribed]
        full_state_bar = _pull_gauge_back_to_boundary(
            model, full_state_bar, factorization.gauge
        )
        profile_bar = np.zeros((3, ns - 1))
        if with_profiles:
            # dJ/dp = J_p - adjoint^T F_p, J_p through the poloidal flux
            poloidal_flux_bar = geometry_bar[ns : 2 * ns]
            profile_bar = np.stack(model.profile_vjp(-embedded, poloidal_flux_bar))
            profile_bar[1] *= -1.0 if model.have_to_flip_theta else 1.0
        boundary_bars.append(_boundary_from_state_vjp(model, full_state_bar))
        profile_bars.append(profile_bar)
    return np.stack(boundary_bars), np.stack(profile_bars), factorization


def _implicit_vjp(
    model, geometry_bar: np.ndarray, with_profiles: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The boundary cotangent and that of :func:`autodiff_wout.half_grid_profiles`."""
    boundary_bars, profile_bars, _ = _implicit_vjps(
        model, np.asarray(geometry_bar)[None], with_profiles
    )
    return boundary_bars[0], profile_bars[0]


def _implicit_jvps(
    model,
    boundary_dots: np.ndarray,
    factorization: _Factorization | None = None,
    half_dots: np.ndarray | None = None,
) -> tuple[np.ndarray, _Factorization]:
    """Geometry tangents of each row of ``boundary_dots`` and ``half_dots``, the half-
    grid profile tangents, and the factorization of the transposed interior system that
    serves them all.

    The prescribed entries follow the boundary and the interior ones solve ``H_II
    x_I = -H_IP x_P - F_p p``.
    """
    _require_exact_force_jacobian(model)
    state = np.ascontiguousarray(np.asarray(model.get_state(), dtype=np.float64))
    model.set_state(state)
    model.evaluate(2, 2, True)
    if factorization is None:
        factorization = _factorize(model)
    interior = factorization.interior
    tangents = np.stack(
        [
            _boundary_to_state_jvp(model, boundary_dot, factorization.gauge)
            for boundary_dot in np.asarray(boundary_dots, dtype=np.float64)
        ],
        axis=1,
    )
    forcing = np.stack(
        [_force_product(model, tangent)[interior] for tangent in tangents.T], axis=1
    )
    ns = model.ns
    profile_forcing = np.zeros_like(forcing)
    profile_flux_dots = np.zeros((tangents.shape[1], ns))
    if half_dots is not None:
        # the inverse of profile_vjp's sign of the unflipped iota
        flip = np.asarray([1.0, -1.0 if model.have_to_flip_theta else 1.0, 1.0])
        for k, half_dot in enumerate(np.asarray(half_dots, dtype=np.float64)):
            pres_dot, iota_dot, curr_dot = (
                np.ascontiguousarray(row) for row in flip[:, None] * half_dot
            )
            force_dot, profile_flux_dots[k] = model.profile_jvp(
                pres_dot, iota_dot, curr_dot
            )
            profile_forcing[:, k] = np.asarray(force_dot)[interior]
    forcing += profile_forcing
    tangents[interior] = factorization.matrix.solve_transposed(-forcing)
    # The force along one combination of the tangents checks the solve.
    weights = np.random.default_rng(0).standard_normal(tangents.shape[1])
    residual = float(
        np.linalg.norm(
            _force_product(model, tangents @ weights)[interior]
            + profile_forcing @ weights
        )
    )
    residual_scale = max(float(np.linalg.norm(forcing @ weights)), 1.0e-300)
    if residual > 1.0e-6 * residual_scale:
        error_message = (
            "VMEC++ implicit tangent solve failed: relative residual "
            f"{residual / residual_scale:.3e}"
        )
        raise RuntimeError(error_message)
    geometry_dots = np.zeros(
        (
            tangents.shape[1],
            2 * ns + len(_GEOMETRY_COEFFICIENTS) * ns * model.mpol * (model.ntor + 1),
        )
    )
    for row, tangent in zip(geometry_dots, tangents.T, strict=True):
        coefficient_dot, poloidal_flux_dot = model.geometry_state_jvp(
            np.ascontiguousarray(tangent)
        )
        row[ns : 2 * ns] = poloidal_flux_dot
        row[2 * ns :] = coefficient_dot
    geometry_dots[:, ns : 2 * ns] += profile_flux_dots
    return geometry_dots, factorization


def _concrete(values: dict) -> dict[str, np.ndarray]:
    return {name: np.asarray(value) for name, value in values.items()}


class _TangentRule:
    """The solver and the profile structure of one traced solve, compared by
    identity."""

    def __init__(self, solver, treedef, half_shape: tuple[int, ...]) -> None:
        self.solver = solver
        self.treedef = treedef
        self.half_shape = half_shape


def _leading(arrays, batch_ndim: int) -> tuple[int, ...]:
    return np.broadcast_shapes(*(np.shape(array)[:batch_ndim] for array in arrays))


# The tangent of a solve, linear in its last two operands, the boundary and
# half-grid profile tangents. Its operands before them are the parameters and the
# solved output, which orders it after the forward solve. JAX's reverse mode
# transposes it into the implicit VJP, so jax.grad never evaluates it. Every
# operand carries ``batch_ndim`` leading batch axes, of size one where unbatched.
_solve_tangent_p = jax_core.Primitive("vmecpp_solve_tangent")


def _solve_tangent(*operands, rule, batch_ndim, profile_tangent):
    value, *leaves, _, value_dot, half_dot = operands
    lead = _leading((value, *leaves, value_dot, half_dot), batch_ndim)
    spec = jax.ShapeDtypeStruct((*lead, *rule.solver.output_shape), value.dtype)
    return jax.pure_callback(
        functools.partial(rule.solver._tangent_callback, with_profiles=profile_tangent),
        spec,
        value,
        rule.treedef.unflatten(leaves),
        value_dot,
        half_dot,
        vmap_method="expand_dims",
    )


def _solve_tangent_abstract_eval(*operands, rule, batch_ndim, profile_tangent):
    del profile_tangent
    lead = _leading(operands, batch_ndim)
    return ShapedArray((*lead, *rule.solver.output_shape), operands[0].dtype)


def _solve_tangent_batch(operands, dims, *, rule, batch_ndim, profile_tangent):
    operands = [
        jnp.expand_dims(operand, 0) if dim is None else jnp.moveaxis(operand, dim, 0)
        for operand, dim in zip(operands, dims, strict=True)
    ]
    out = _solve_tangent_p.bind(
        *operands,
        rule=rule,
        batch_ndim=batch_ndim + 1,
        profile_tangent=profile_tangent,
    )
    return out, 0


def _solve_tangent_transpose(cotangent, *operands, rule, batch_ndim, profile_tangent):
    del profile_tangent
    value, *leaves, out, value_dot, half_dot = operands
    if any(map(ad.is_undefined_primal, (value, *leaves, out))):
        error_message = "the solve tangent is linear only in its tangents"
        raise NotImplementedError(error_message)
    if type(cotangent) is ad.Zero:
        return [None] * len(operands)
    lead = _leading((value, *leaves, cotangent), batch_ndim)
    specs = (
        jax.ShapeDtypeStruct((*lead, *value.shape[batch_ndim:]), value.dtype),
        jax.ShapeDtypeStruct((*lead, *rule.half_shape), value.dtype),
    )
    bars = jax.pure_callback(
        rule.solver._cotangent_callback,
        specs,
        value,
        rule.treedef.unflatten(leaves),
        cotangent,
        vmap_method="expand_dims",
    )

    def summed(bar, operand):
        if not ad.is_undefined_primal(operand):
            return None
        shape = operand.aval.shape
        axes = tuple(
            i for i in range(batch_ndim) if shape[i] == 1 and bar.shape[i] != 1
        )
        return jnp.sum(bar, axis=axes, keepdims=True) if axes else bar

    return [
        None,
        *([None] * len(leaves)),
        None,
        summed(bars[0], value_dot),
        summed(bars[1], half_dot),
    ]


_solve_tangent_p.def_impl(_solve_tangent)
_solve_tangent_p.def_abstract_eval(_solve_tangent_abstract_eval)
mlir.register_lowering(
    _solve_tangent_p, mlir.lower_fun(_solve_tangent, multiple_results=False)
)
batching.primitive_batchers[_solve_tangent_p] = _solve_tangent_batch
ad.primitive_transposes[_solve_tangent_p] = _solve_tangent_transpose


@dataclass(frozen=True)
class DifferentiableVmec:
    """A callable JAX view of one fixed-boundary VMEC++ input.

    The exact VJP covers the boundary coefficients and the power-series profile
    parameters passed as ``profiles`` (see
    :data:`autodiff_wout.PROFILE_PARAMETERS`) and ``phiedge``.
    """

    vmec_input: Any
    raise_on_failure: bool = True
    _solver_id: int = field(
        default_factory=lambda: next(_SOLVER_IDS),
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.vmec_input.lfreeb:
            error_message = "DifferentiableVmec currently requires lfreeb=false"
            raise ValueError(error_message)
        if self.vmec_input.lasym:
            error_message = (
                "DifferentiableVmec currently requires lasym=false; use the "
                "product-basis geometry API for asymmetric snapshots"
            )
            raise ValueError(error_message)
        if self.vmec_input.toroidal_transits != 1:
            error_message = "DifferentiableVmec currently requires toroidal_transits=1"
            raise ValueError(error_message)
        if not isinstance(self.vmec_input.mpol, int) or not isinstance(
            self.vmec_input.ntor, int
        ):
            error_message = "DifferentiableVmec currently requires scalar mpol and ntor"
            raise ValueError(error_message)
        resolutions = np.asarray(self.vmec_input.ns_array)
        if resolutions.size == 0 or resolutions[-1] < 3:
            error_message = "DifferentiableVmec requires an ns_array entry >= 3"
            raise ValueError(error_message)

    @property
    def parameter_shape(self) -> tuple[int, int, int]:
        return (2, self.vmec_input.mpol, 2 * self.vmec_input.ntor + 1)

    @property
    def ns(self) -> int:
        return int(np.asarray(self.vmec_input.ns_array)[-1])

    @property
    def geometry_size(self) -> int:
        modes = self.vmec_input.mpol * (self.vmec_input.ntor + 1)
        return 2 * self.ns + len(_GEOMETRY_COEFFICIENTS) * self.ns * modes

    @property
    def extra_size(self) -> int:
        """Size of the non-differentiated outputs that follow the geometry."""
        return 0

    @property
    def output_shape(self) -> tuple[int]:
        return (self.geometry_size + self.extra_size,)

    def _remember(self, boundary: np.ndarray, profiles: dict, solve: dict) -> None:
        # A solve at other parameters releases the held factorization.
        for other in _FORWARD_SOLVES.values():
            other.pop("factorization", None)
        _FORWARD_SOLVES[_key(self._solver_id, boundary, profiles)] = solve
        while len(_FORWARD_SOLVES) > _FORWARD_SOLVES_SIZE:
            _FORWARD_SOLVES.popitem(last=False)

    def _cached(self, boundary: np.ndarray, profiles: dict) -> dict | None:
        key = _key(self._solver_id, boundary, profiles)
        solve = _FORWARD_SOLVES.get(key)
        if solve is not None:
            _FORWARD_SOLVES.move_to_end(key)
        return solve

    def _forward_callback(self, boundary: np.ndarray, profiles=None) -> np.ndarray:
        profiles = profiles or {}
        solve = self._cached(boundary, profiles)
        if solve is not None and "output" in solve:
            return solve["output"]
        model = _solve_model(self.vmec_input._to_cpp_vmecindata(), boundary, profiles)
        output = _cpp_geometry_flat(
            model.get_geometry(), model.ns, model.mpol, model.ntor
        )
        self._remember(
            boundary, profiles, {"state": np.array(model.get_state()), "output": output}
        )
        return output

    def _solved_state(self, boundary: np.ndarray, profiles: dict) -> np.ndarray:
        """The state vector of a fresh forward solve, for a cache miss."""
        model = _solve_model(self.vmec_input._to_cpp_vmecindata(), boundary, profiles)
        return np.array(model.get_state())

    def _solve_for_vjp(self, boundary: np.ndarray, profiles: dict) -> dict:
        """The cache entry of the forward solve, solving on a miss."""
        solve = self._cached(boundary, profiles)
        if solve is None:
            solve = {"state": self._solved_state(boundary, profiles)}
            self._remember(boundary, profiles, solve)
        return solve

    def _solved_model(self, boundary: np.ndarray, profiles: dict | None = None):
        """A model at the forward solve's state, for the VJP.

        A model created cold and set to a solved state reproduces the solved model's
        forces, Hessian products and preconditioner exactly.
        """
        profiles = profiles or {}
        state = self._solve_for_vjp(boundary, profiles)["state"]
        indata = _make_indata(self.vmec_input._to_cpp_vmecindata(), boundary, profiles)
        indata.always_fix_m1_gauge = True
        model = _vmecpp.VmecModel.create(indata, self.ns)
        model.set_state(np.ascontiguousarray(state))
        return model

    def _failure_fill(
        self, boundary: np.ndarray, profiles: dict, rows: np.ndarray
    ) -> np.ndarray | None:
        """NaN for each row of a failed solve that is not zero, zero for the others.

        A zero row stays zero, so the unused branch of a conditional does not turn the
        gradient of the used one into NaN. ``None`` if the solve did not fail.
        """
        solve = self._cached(boundary, profiles)
        if solve is None or "failure" not in solve:
            return None
        return np.where(np.any(rows != 0, axis=-1), np.nan, 0.0)

    def _backward_callback(
        self, boundary: np.ndarray, geometry_bars: np.ndarray, profiles=None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The boundary and profile cotangents of each row of ``geometry_bars``."""
        profiles = profiles or {}
        fill = self._failure_fill(boundary, profiles, geometry_bars)
        if fill is not None:
            return (
                np.broadcast_to(
                    fill[:, None, None, None], (len(fill), *self.parameter_shape)
                ).copy(),
                np.broadcast_to(
                    fill[:, None, None], (len(fill), 3, self.ns - 1)
                ).copy(),
            )
        model = self._solved_model(boundary, profiles)
        solve = self._solve_for_vjp(boundary, profiles)
        # One factorization is held at a time: another point's is released before
        # this one is built.
        for other in _FORWARD_SOLVES.values():
            if other is not solve:
                other.pop("factorization", None)
        boundary_bars, profile_bars, solve["factorization"] = _implicit_vjps(
            model,
            geometry_bars,
            with_profiles=bool(profiles),
            factorization=solve.get("factorization"),
        )
        return boundary_bars, profile_bars

    def _tangent_rows(
        self,
        boundary: np.ndarray,
        rows: np.ndarray,
        profiles: dict,
        *,
        with_profiles: bool,
    ) -> np.ndarray:
        """The output tangents of each row of boundary and half-grid profile tangents,
        flattened one after the other."""
        size = int(np.prod(self.parameter_shape))
        boundary_dots = rows[:, :size].reshape(-1, *self.parameter_shape)
        half_dots = (
            rows[:, size:].reshape(-1, 3, self.ns - 1) if with_profiles else None
        )
        fill = self._failure_fill(boundary, profiles, rows)
        if fill is not None:
            return np.broadcast_to(
                fill[:, None], (len(fill), *self.output_shape)
            ).copy()
        model = self._solved_model(boundary, profiles)
        solve = self._solve_for_vjp(boundary, profiles)
        for other in _FORWARD_SOLVES.values():
            if other is not solve:
                other.pop("factorization", None)
        geometry_dots, solve["factorization"] = _implicit_jvps(
            model, boundary_dots, solve.get("factorization"), half_dots
        )
        return np.pad(geometry_dots, [(0, 0), (0, self.extra_size)])

    def _by_point(self, value, values, rows, compute) -> tuple[np.ndarray, ...]:
        """``compute(point, point_rows, point_values)`` at each parameter point.

        Batch axes lead every argument, with size one where unbatched. The rows at one
        parameter point share one call, and with it one factorization.
        """
        value = np.asarray(value)
        values = _concrete(values)
        lead = value.ndim - len(self.parameter_shape)
        parameter_batches = [value.shape[:lead]] + [
            array.shape[:lead] for array in values.values()
        ]
        batch = np.broadcast_shapes(rows.shape[:lead], *parameter_batches)
        row_shape = rows.shape[lead:]
        rows = np.broadcast_to(rows, (*batch, *row_shape)).reshape(-1, *row_shape)
        if all(size == 1 for shape in parameter_batches for size in shape):
            results = compute(
                value.reshape(value.shape[lead:]),
                rows,
                {
                    name: array.reshape(array.shape[lead:])
                    for name, array in values.items()
                },
            )
        else:
            points = np.broadcast_to(value, (*batch, *value.shape[lead:])).reshape(
                -1, *value.shape[lead:]
            )
            point_values = {
                name: np.broadcast_to(array, (*batch, *array.shape[lead:])).reshape(
                    -1, *array.shape[lead:]
                )
                for name, array in values.items()
            }
            per_point = [
                compute(
                    points[k],
                    rows[k : k + 1],
                    {name: array[k] for name, array in point_values.items()},
                )
                for k in range(points.shape[0])
            ]
            results = tuple(
                np.concatenate(parts) for parts in zip(*per_point, strict=True)
            )
        return tuple(
            result.reshape(*batch, *result.shape[1:]).astype(value.dtype)
            for result in results
        )

    def _tangent_callback(
        self, value, values, value_dot, half_dot, *, with_profiles: bool
    ) -> np.ndarray:
        """The output tangents of ``value_dot`` and ``half_dot``, batched as
        :meth:`_by_point`."""
        value_dot = np.asarray(value_dot)
        half_dot = np.asarray(half_dot)
        lead = value_dot.ndim - len(self.parameter_shape)
        batch = np.broadcast_shapes(value_dot.shape[:lead], half_dot.shape[:lead])
        rows = np.concatenate(
            [
                np.broadcast_to(value_dot, (*batch, *value_dot.shape[lead:])).reshape(
                    *batch, -1
                ),
                np.broadcast_to(half_dot, (*batch, *half_dot.shape[lead:])).reshape(
                    *batch, -1
                ),
            ],
            axis=-1,
        )
        return self._by_point(
            value,
            values,
            rows,
            lambda point, point_rows, point_values: (
                self._tangent_rows(
                    point, point_rows, point_values, with_profiles=with_profiles
                ),
            ),
        )[0]

    def _cotangent_callback(
        self, value, values, cotangent
    ) -> tuple[np.ndarray, np.ndarray]:
        """The boundary and profile cotangents of ``cotangent``, batched as
        :meth:`_by_point`."""
        cotangent = np.asarray(cotangent)[..., : self.geometry_size]
        boundary_bars, profile_bars = self._by_point(
            value, values, cotangent, self._backward_callback
        )
        return boundary_bars, profile_bars

    def __call__(self, boundary, profiles=None) -> geometry.Geometry:
        """The geometry for ``boundary`` and optional ``profiles`` values."""
        return self._solve(boundary, profiles)[0]

    def _solve(self, boundary, profiles=None) -> tuple[geometry.Geometry, jax.Array]:
        """The geometry and the non-differentiated outputs of :attr:`extra_size`."""
        boundary = jnp.asarray(boundary, dtype=jnp.float64)
        if boundary.shape != self.parameter_shape:
            error_message = (
                f"boundary has shape {boundary.shape}, expected {self.parameter_shape}"
            )
            raise ValueError(error_message)
        ns = self.ns
        profiles = profiles or {}
        # the solve sees the coefficients; its VJP is taken with respect to the
        # half-grid profiles, from which JAX differentiates the coefficients
        values = jax.lax.stop_gradient(profiles)
        half = autodiff_wout.half_grid_profiles(
            self.vmec_input,
            ns,
            {name: value for name, value in profiles.items() if name != "phiedge"},
        )
        # The equilibrium at (c phiedge, c^2 p, iota, c I) is the one at
        # (phiedge, p, iota, I) with both fluxes scaled by c.
        ratio = jnp.ones(())
        if "phiedge" in profiles:
            ratio = profiles["phiedge"] / values["phiedge"]
            half = half * jnp.stack([ratio**-2, jnp.ones(()), 1.0 / ratio])[:, None]
        output_spec = jax.ShapeDtypeStruct(self.output_shape, boundary.dtype)

        def forward_callback(value, values):
            point, concrete = np.asarray(value), _concrete(values)
            try:
                solve = self._cached(point, concrete)
                if solve is not None and "failure" in solve:
                    raise solve["failure"]
                flat = self._forward_callback(point, concrete)
            except RuntimeError as failure:
                if self.raise_on_failure:
                    raise
                # the derivatives of the failed solve are NaN as well
                self._remember(point, concrete, {"failure": failure})
                return np.full(self.output_shape, np.nan, point.dtype)
            return flat.astype(point.dtype, copy=False)

        def forward(value, values):
            return jax.pure_callback(
                forward_callback, output_spec, value, values, vmap_method="sequential"
            )

        rule = _TangentRule(self, jax.tree.structure(values), half.shape)

        @jax.custom_jvp
        def solve_flat(value, half, values):
            del half
            return forward(value, values)

        @functools.partial(solve_flat.defjvp, symbolic_zeros=True)
        def solve_jvp(primals, tangents):
            value, half, values = primals
            value_dot, half_dot, _ = tangents
            profile_tangent = not isinstance(half_dot, SymbolicZero)
            if isinstance(value_dot, SymbolicZero):
                value_dot = jnp.zeros_like(value)
            if not profile_tangent:
                half_dot = jnp.zeros_like(half)
            # the solved output orders the tangent after the forward solve
            out = forward(value, values)
            tangent = _solve_tangent_p.bind(
                value,
                *jax.tree.leaves(values),
                out,
                value_dot,
                half_dot,
                rule=rule,
                batch_ndim=0,
                profile_tangent=profile_tangent,
            )
            return out, tangent

        flat = solve_flat(boundary, half, values)
        mpol = self.vmec_input.mpol
        ntor = self.vmec_input.ntor
        modes = ns * mpol * (ntor + 1)
        arrays = [ratio * flat[:ns], ratio * flat[ns : 2 * ns]]
        offset = 2 * ns
        for _ in _GEOMETRY_COEFFICIENTS:
            arrays.append(flat[offset : offset + modes].reshape(ns, mpol, ntor + 1))
            offset += modes
        return geometry.Geometry(*arrays, nfp=self.vmec_input.nfp), flat[offset:]


def make_solver(vmec_input, *, raise_on_failure: bool = True) -> DifferentiableVmec:
    """Return a JAX-compatible callable that runs VMEC++ for vmec_input.

    Example:

        from vmecpp import autodiff, simsopt_compat

        solver = autodiff.make_solver(input)
        objective = lambda boundary: simsopt_compat.quasisymmetry_total(
            solver(boundary), [0.6]
        )
        value, gradient = jax.value_and_grad(objective)(boundary)

    Forward execution, the JVP and the VJP all invoke VMEC++ in memory. The
    derivatives are available only in an Enzyme-enabled build, because they
    require the exact force Jacobian. No finite-difference derivative is used.

    A solve that fails raises ``RuntimeError``. With ``raise_on_failure=False`` it
    returns NaN geometry and NaN derivatives instead, except for zero cotangents
    and tangents, which stay zero; branch on ``jnp.isnan`` of the result.
    """
    if not _vmecpp.VMECPP_ENABLE_ENZYME:
        error_message = (
            "vmecpp.autodiff.make_solver requires a build with the exact force "
            "Jacobian; rebuild with the CMake option VMECPP_ENABLE_ENZYME=ON. "
            "No finite-difference derivative is used."
        )
        raise RuntimeError(error_message)
    return DifferentiableVmec(vmec_input, raise_on_failure=raise_on_failure)


@dataclass(frozen=True)
class _RunSolver(DifferentiableVmec):
    """:class:`DifferentiableVmec` whose forward solve is a pinned-gauge C++ run.

    The C++ output of the forward solve supplies what the JAX output stage does
    not compute (jxbout, mercier, threed1, the solver diagnostics) and, as the
    outputs after the geometry, the half-grid mass, iota and buco profiles and the
    sign the solver gives iota. The VJP
    linearizes at the state of a ``VmecModel`` hot-restarted from the forward
    solve's wout, which reproduces it to roundoff.
    """

    max_threads: int | None = None
    verbose: int = 0

    @property
    def extra_size(self) -> int:
        return 3 * (self.ns - 1) + 1

    def _run(self, boundary: np.ndarray, profiles: dict):
        indata = _make_indata(self.vmec_input._to_cpp_vmecindata(), boundary, profiles)
        indata.always_fix_m1_gauge = True
        output = _vmecpp.run(
            indata,
            max_threads=self.max_threads,
            verbose=_vmecpp.OutputMode(self.verbose),
        )
        initial_state = _vmecpp.HotRestartState(wout=output.wout, indata=indata)
        model = _vmecpp.VmecModel.create(indata, self.ns, initial_state=initial_state)
        flip = -1.0 if model.have_to_flip_theta else 1.0
        return output, np.array(model.get_state()), flip

    def _forward_callback(self, boundary: np.ndarray, profiles=None) -> np.ndarray:
        import vmecpp  # noqa: PLC0415

        profiles = profiles or {}
        solve = self._cached(boundary, profiles)
        if solve is not None and "output" in solve:
            return solve["output"]
        output, state, flip = self._run(boundary, profiles)
        wout = vmecpp.VmecWOut._from_cpp_wout(output.wout)
        geometry_flat = _cpp_geometry_flat(
            _vmecpp.make_geometry(output),
            self.ns,
            self.vmec_input.mpol,
            self.vmec_input.ntor,
        )
        mass_half = np.asarray(wout.mass, dtype=np.float64)[1:] * _MU_0
        iota_half = np.asarray(wout.iotas, dtype=np.float64)[1:]
        buco_half = np.asarray(wout.buco, dtype=np.float64)[1:]
        extra = [mass_half, iota_half, buco_half, [flip]]
        flat = np.concatenate([geometry_flat, *extra])
        self._remember(
            boundary,
            profiles,
            {
                "state": state,
                "wout_fields": dict(wout.__dict__),
                "tables": vmecpp._output_tables_from_cpp(output),
                "output": flat,
            },
        )
        return flat

    def _solved_state(self, boundary: np.ndarray, profiles: dict) -> np.ndarray:
        return self._run(boundary, profiles)[1]

    def forward_outputs(self) -> dict[str, Any] | None:
        """The C++ outputs of this solver's latest forward solve, if it has run."""
        for (solver_id, _), solve in reversed(_FORWARD_SOLVES.items()):
            if solver_id == self._solver_id:
                return None if "failure" in solve else solve
        return None


__all__ = ["DifferentiableVmec", "make_solver"]
