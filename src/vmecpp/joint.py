# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Optimize a fixed boundary and its VMEC state under the constraint of force balance.

Each Levenberg-Marquardt step solves::

    min |r + J_x dx + J_b db|^2 + damping |db|^2  subject to  F + H dx + F_b db = 0

over the state ``x`` and the boundary ``b``. Eliminating ``dx`` gives ``dx = dn + T db``
with ``dn = -H^-1 F`` and ``T = -H^-1 F_b``, and merit ``|r + J_x dn|^2`` with ``dn``
limited to a fraction of the major radius. Trial steps without a clear drop of ``|r|^2``
take ``dn`` from GMRES preconditioned by the last point's factors and assemble ``H``
only if that merit falls. ``nested=True`` converges every step to ``NESTED_TOLERANCE``
instead. Constraints ``c`` enter as ``weight (c + shift - z)`` with ``z`` clamped to
``[lower, upper]`` inside bounded-variable least squares and augmented-Lagrangian shift
updates on the final stage.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize

from vmecpp import _iteration, _qs, autodiff, geometry
from vmecpp.cpp import _vmecpp  # type: ignore

NESTED_TOLERANCE = 1.0e-12
"""Force tolerance of the nested baseline and the tightest tolerance of any step."""

LOOSEST_TOLERANCE = 1.0e-5
"""Loosest force tolerance of a step."""

STAGE_DROP = 1.0e-2
"""Relative merit drop per step below which a stage has stalled."""

RELAXATION_ITERATIONS = 3000
"""Iteration cap of one intermediate VMEC relaxation."""

CONSTRAINT_TOLERANCE = 1.0e-4
"""Relative shift move below which the constraints have converged."""

_FIRST_TOLERANCE = 1.0e-6
_NORMAL_RADIUS = 0.05
_SMALLEST_DROP = 1.0e-5
_FIRST_DAMPING = 1.0e-3
_CLEAR_DROP = 0.5
_NORMAL_ERROR = 1.0e-2
_NORMAL_ITERATIONS = 64
_TANGENT_CHUNK = 32
_SHIFT_UPDATES = 8
_SLOW_SHIFT = 0.25
_STIFFNESS = 10.0


def boundary_modes(max_mode: int, ntor: int) -> list[tuple[int, int, int]]:
    """Indices ``(row, m, ntor + n)`` of the free boundary modes with ``rbc(0, 0)``
    fixed."""
    return [
        (row, m, ntor + n)
        for row in (0, 1)
        for m in range(max_mode + 1)
        for n in range(-max_mode, max_mode + 1)
        if m > 0 or n > 0
    ]


def _gmres(apply, precondition, rhs: np.ndarray) -> np.ndarray:
    """Right-preconditioned GMRES stopping when the preconditioned residual reaches
    ``_NORMAL_ERROR``."""
    norm = float(np.linalg.norm(rhs))
    if not np.isfinite(norm):
        message = "the right-hand side is not finite"
        raise ValueError(message)
    if norm == 0.0:
        return np.zeros_like(rhs)
    basis = [rhs / norm]
    directions = []
    hessenberg = np.zeros((_NORMAL_ITERATIONS + 1, _NORMAL_ITERATIONS))
    weights = np.zeros(0)
    for k in range(_NORMAL_ITERATIONS):
        directions.append(precondition(basis[k]))
        image = apply(directions[k])
        if not np.all(np.isfinite(image)):
            message = "a Hessian product is not finite"
            raise ValueError(message)
        for i in range(k + 1):
            hessenberg[i, k] = image @ basis[i]
            image = image - hessenberg[i, k] * basis[i]
        hessenberg[k + 1, k] = np.linalg.norm(image)
        block = hessenberg[: k + 2, : k + 1]
        target = np.eye(1, k + 2)[0] * norm
        weights = np.linalg.lstsq(block, target, rcond=None)[0]
        if hessenberg[k + 1, k] == 0.0:
            break
        basis.append(image / hessenberg[k + 1, k])
        misfit = target - block @ weights
        if np.linalg.norm(misfit) <= _NORMAL_ERROR * norm:
            solution = np.stack(directions, axis=1) @ weights
            error = np.linalg.norm(precondition(np.stack(basis, axis=1) @ misfit))
            if error <= _NORMAL_ERROR * np.linalg.norm(solution):
                break
    return np.stack(directions, axis=1) @ weights


@dataclass
class Evaluation:
    """Penalized residual vector, named diagnostic scalars and raw constraint values."""

    residuals: np.ndarray
    parts: dict[str, float]
    constraints: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def merit(self) -> float:
        return float(self.residuals @ self.residuals)


@dataclass
class Costs:
    """Operation counts and wall-clock seconds accumulated by a problem."""

    force_evaluations: int = 0
    normal_products: int = 0
    assemblies: int = 0
    solve_seconds: float = 0.0
    assembly_seconds: float = 0.0
    tangent_seconds: float = 0.0
    objective_seconds: float = 0.0


@dataclass
class Shifts:
    """Augmented-Lagrangian shifts, weights and previous relative violations."""

    values: np.ndarray
    weights: np.ndarray
    violations: np.ndarray


def _constraint_bounds(
    lower: Any, upper: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    given = [
        None if bound is None else np.atleast_1d(np.asarray(bound, dtype=float))
        for bound in (lower, upper)
    ]
    count = max((bound.size for bound in given if bound is not None), default=0)
    if any(bound is not None and bound.size not in (1, count) for bound in given):
        message = "the constraints need as many lower bounds as upper ones"
        raise ValueError(message)
    low = np.full(count, -np.inf if given[0] is None else given[0])
    high = np.full(count, np.inf if given[1] is None else given[1])
    if np.any(low > high):
        message = "the constraints need each lower bound at or below its upper one"
        raise ValueError(message)
    sizes = np.maximum(
        np.where(np.isfinite(low), np.abs(low), 0.0),
        np.where(np.isfinite(high), np.abs(high), 0.0),
    )
    sizes[sizes == 0.0] = 1.0
    return low, high, sizes


def _boundary_bounds(
    boundary0: np.ndarray, lower: Any, upper: Any, max_mode: int, ntor: int
) -> tuple[np.ndarray, np.ndarray]:
    shape = boundary0.shape
    low = np.broadcast_to(
        np.asarray(-np.inf if lower is None else lower, float), shape
    ).copy()
    high = np.broadcast_to(
        np.asarray(np.inf if upper is None else upper, float), shape
    ).copy()
    if any(
        not low[key] <= boundary0[key] <= high[key]
        for key in boundary_modes(max_mode, ntor)
    ):
        message = (
            "vmecpp.joint needs the free coefficients of the input within their bounds"
        )
        raise ValueError(message)
    return low, high


_ACTIVE_SYMMETRIC_BLOCKS = (0, 1, 4, 5, 8, 9)


class _TwistedMatrix:
    def __init__(self, factors: Any, workers: int) -> None:
        self._factors = factors
        self._workers = workers

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        if rhs.ndim == 1:
            return np.asarray(
                self._factors.solve_vector(np.ascontiguousarray(rhs, dtype=np.float64)),
                dtype=np.float64,
            )
        if rhs.shape[1] == 1:
            vec = np.ascontiguousarray(rhs.ravel(), dtype=np.float64)
            return np.asarray(self._factors.solve_vector(vec), dtype=np.float64)[
                :, None
            ]
        return np.asarray(
            self._factors.solve_matrix(
                np.asfortranarray(rhs, dtype=np.float64), self._workers
            ),
            dtype=np.float64,
        )


@dataclass
class JointProblem:
    """A JAX-differentiable least-squares objective over a fixed boundary and state."""

    vmec_input: Any
    max_mode: int = 3
    workers: int = 1
    exact_products: bool = bool(_vmecpp.VMECPP_ENABLE_ENZYME)
    costs: Costs = field(default_factory=Costs)
    lower: Any = None
    upper: Any = None
    weights: Any = None
    boundary_lower: Any = None
    boundary_upper: Any = None
    shifts: Any = None

    def __post_init__(self) -> None:
        if not jax.config.read("jax_enable_x64"):
            message = "vmecpp.joint needs jax_enable_x64 for its residuals"
            raise ValueError(message)
        if self.vmec_input.lfreeb or self.vmec_input.lasym:
            message = "vmecpp.joint needs a fixed-boundary, stellarator-symmetric input"
            raise ValueError(message)
        self.mpol, self.ntor = self.vmec_input.mpol, self.vmec_input.ntor
        if self.max_mode >= self.mpol or self.max_mode > self.ntor:
            message = "max_mode needs mpol above it and ntor at least as high"
            raise ValueError(message)
        self.lower, self.upper, self._bound_sizes = _constraint_bounds(
            self.lower, self.upper
        )
        count = self.lower.size
        if self.shifts is None:
            w = np.ones(count) if self.weights is None else self.weights
            self.shifts = Shifts(
                np.zeros(count),
                np.broadcast_to(np.asarray(w, float), count).copy(),
                np.full(count, np.inf),
            )
        self.template = self.vmec_input._to_cpp_vmecindata()
        self.template.always_fix_m1_gauge = True
        self.ns = int(np.asarray(self.vmec_input.ns_array)[-1])
        self.template.ns_array = np.asarray([self.ns])
        self.template.ftol_array = np.asarray(self.vmec_input.ftol_array)[-1:]
        self.template.niter_array = np.asarray(self.vmec_input.niter_array)[-1:]
        self.boundary0 = np.stack(
            [np.asarray(self.vmec_input.rbc), np.asarray(self.vmec_input.zbs)]
        )
        self.boundary_lower, self.boundary_upper = _boundary_bounds(
            self.boundary0,
            self.boundary_lower,
            self.boundary_upper,
            self.max_mode,
            self.ntor,
        )
        self._init_linear_maps()
        self._extra_models: list[Any] = []
        self._extra_states: list[bytes | None] = []
        self._chip_cache: tuple[bytes, np.ndarray, np.ndarray] | None = None
        self._eval_cache: tuple[bytes, Any] | None = None
        self._last: tuple[tuple[bytes, bytes], np.ndarray] | None = None
        self._residuals = jax.jit(self._flat_residuals)
        self._linearized = jax.jit(
            lambda a, b, da, bd: jax.vmap(
                jax.linearize(self._active_residuals, a, b)[1]
            )(da, bd)
        )
        self._along = jax.jit(
            lambda a, b, da: jax.jvp(
                lambda at: self._active_residuals(at, b), (a,), (da,)
            )[1]
        )

    def _init_linear_maps(self) -> None:
        model = self.create_model(self.boundary0)
        model.evaluate(2, 2, True)
        if model.restart_reason == _iteration.RestartReason.BAD_JACOBIAN:
            model.reinitialize()
            model.evaluate(2, 2, True)
        interior, edge = autodiff._interior_and_boundary(model)
        gauge = autodiff._gauge_entries(model)
        self.prescribed = np.concatenate([edge, gauge])
        self.interior = autodiff._structural_nullfree_interior(
            model, np.setdiff1d(interior, gauge), exact=self.exact_products
        )
        base = np.array(self.create_model(self.boundary0).get_state())
        self.state_size = base.size
        self.boundary_map = {}
        for key in boundary_modes(self.max_mode, self.ntor):
            shifted = self.boundary0.copy()
            shifted[key] += 1.0e-3
            col = np.zeros(base.size)
            diff = np.asarray(self.create_model(shifted).get_state()) - base
            col[self.prescribed] = diff[self.prescribed] / 1.0e-3
            self.boundary_map[key] = col
        span = self.ns * self.mpol * (self.ntor + 1)
        self.coefficient_map = np.stack(
            [
                np.asarray(
                    model.geometry_state_vjp(np.kron(np.eye(12)[b], np.ones(span)))
                ).reshape(-1, span)
                for b in range(12)
            ]
        )
        self._active_blocks = [
            (int(b), int(a))
            for b, a in np.argwhere(np.any(self.coefficient_map, axis=-1))
        ]
        slot_of = {b: idx for idx, b in enumerate(_ACTIVE_SYMMETRIC_BLOCKS)}
        self._active_sym_blocks = [
            (slot_of[b], a, self.coefficient_map[b, a])
            for b, a in self._active_blocks
            if b in slot_of
        ]
        self._assembly_plan = autodiff._build_assembly_plan(
            model, self.interior, transposed=False
        )
        solved_surf = self._assembly_plan.solved_surface
        self._block_ns = int(solved_surf.max()) + 1
        self._block_members = [
            np.nonzero(solved_surf == j)[0].astype(np.int32)
            for j in range(self._block_ns)
        ]
        self._block_width = max(m.size for m in self._block_members)
        self._toroidal_flux0 = jnp.asarray(
            np.asarray(model.get_geometry().toroidal_flux, dtype=np.float64).reshape(
                self.ns
            )
        )

    def residuals(self, solved: geometry.Geometry, boundary: jax.Array) -> jax.Array:
        """Unconstrained residual vector at ``solved`` and ``boundary``."""
        raise NotImplementedError

    def constraints(self, solved: geometry.Geometry, boundary: jax.Array) -> jax.Array:  # noqa: ARG002
        """Constrained quantities held between ``lower`` and ``upper``."""
        return jnp.zeros(0)

    def parts(self, residuals: np.ndarray) -> dict[str, float]:  # noqa: ARG002
        """Named scalar summaries of ``residuals``."""
        return {}

    def _outside(self, constraints: np.ndarray) -> np.ndarray:
        return constraints - np.clip(constraints, self.lower, self.upper)

    def _distance(self, constraints: np.ndarray) -> np.ndarray:
        return self._outside(constraints + self.shifts.values)

    def _penalized(self, raw: np.ndarray) -> np.ndarray:
        residuals = np.array(raw, dtype=float)
        first = residuals.size - self.lower.size
        residuals[first:] = self.shifts.weights * self._distance(residuals[first:])
        return residuals

    def violations(self, constraints: np.ndarray) -> np.ndarray:
        """Relative bound distance of each constraint."""
        return np.abs(self._outside(constraints)) / self._bound_sizes

    def shift(self, constraints: np.ndarray, tolerance: float) -> np.ndarray | None:
        """Update constraint shifts or return ``None`` if all moves are within
        ``tolerance``."""
        shifts = self.shifts
        distance = self._distance(constraints)
        if not np.any(np.abs(distance - shifts.values) > tolerance * self._bound_sizes):
            return None
        violations = self.violations(constraints)
        slow = (violations > tolerance) & (violations > _SLOW_SHIFT * shifts.violations)
        shifts.values[:], shifts.violations[:] = distance, violations
        return slow

    def stiffen(self, marked: np.ndarray) -> None:
        """Multiply marked constraint weights by ten at fixed Lagrange multiplier."""
        self.shifts.weights[marked] *= 10.0
        self.shifts.values[marked] /= 100.0

    def balance(self, jacobian: np.ndarray) -> bool:
        """Scale constraint weights to ``_STIFFNESS`` times the residual curvature."""
        if self.weights is not None or not self.lower.size:
            return False
        first = jacobian.shape[0] - self.lower.size
        normal = jacobian[:first].T @ jacobian[:first]
        if not normal.any():
            return False
        gradients = jacobian[first:]
        damped = normal + _FIRST_DAMPING * np.diag(_step_scale(normal))
        softness = np.einsum(
            "ij,ji->i", gradients, np.linalg.solve(damped, gradients.T)
        )
        moved = softness > 1.0e-12 * softness.max()
        weights = np.sqrt(_STIFFNESS / softness[moved])
        self.shifts.values[moved] *= (self.shifts.weights[moved] / weights) ** 2
        self.shifts.weights[moved] = weights
        return bool(moved.any())

    def multipliers(self) -> np.ndarray:
        """Lagrange multipliers ``2 weight^2 shift`` as of the last shift update."""
        return 2.0 * self.shifts.weights**2 * self.shifts.values

    def create_model(self, boundary, ftol=None, niter=None):
        indata = autodiff._make_indata(self.template, boundary)
        if ftol is not None:
            indata.ftol_array = np.asarray([float(ftol)])
        if niter is not None:
            indata.niter_array = np.asarray([int(niter)])
        return _vmecpp.VmecModel.create(indata, self.ns)

    def relax(self, boundary, state=None, ftol=None, niter=None):
        """Run VMEC's descent from ``state`` to ``ftol``."""
        start = time.perf_counter()
        model = self.create_model(boundary, ftol, niter)
        if state is not None:
            model.set_state(np.ascontiguousarray(state))
            model.save_backup()
        try:
            model.solve()
        finally:
            self.costs.force_evaluations += int(model.force_eval_count)
            self.costs.solve_seconds += time.perf_counter() - start
        self._eval_cache = (np.ascontiguousarray(boundary).tobytes(), model)
        return model

    def _scratch_model(self, boundary):
        b_key = np.ascontiguousarray(boundary).tobytes()
        if self._eval_cache is not None and self._eval_cache[0] == b_key:
            return self._eval_cache[1]
        model = self.create_model(boundary)
        self._eval_cache = (b_key, model)
        return model

    def _models_at(self, model, state, *, precondition: bool) -> list:
        """``model`` and ``workers - 1`` further models, evaluated at ``state`` on one
        C++ thread each."""
        needed = max(0, self.workers - 1)
        while len(self._extra_models) < needed:
            self._extra_models.append(self.create_model(self.boundary0))
            self._extra_states.append(None)
        extra = self._extra_models[:needed]
        contiguous = np.ascontiguousarray(state)
        key = contiguous.tobytes() if precondition and self.exact_products else None
        stale = [
            worker
            for worker, held in zip(extra, self._extra_states[:needed], strict=True)
            if key is None or held != key
        ]
        _vmecpp.evaluate_on_models([model, *stale], contiguous, precondition)
        self._extra_states[:needed] = [key] * needed
        return [model, *extra]

    def _geometry(self, flat) -> geometry.Geometry:
        ns = self.ns
        coeffs = flat[2 * ns :].reshape(12, ns, self.mpol, self.ntor + 1)
        return geometry.Geometry(
            flat[:ns], flat[ns : 2 * ns], *coeffs, nfp=self.vmec_input.nfp
        )

    def _active_geometry(self, active) -> geometry.Geometry:
        ns = self.ns
        shape = (ns, self.mpol, self.ntor + 1)
        active_coeffs = active[ns:].reshape(6, *shape)
        zero = jnp.zeros(shape, dtype=active.dtype)
        return geometry.Geometry(
            self._toroidal_flux0,
            active[:ns],
            active_coeffs[0],
            active_coeffs[1],
            zero,
            zero,
            active_coeffs[2],
            active_coeffs[3],
            zero,
            zero,
            active_coeffs[4],
            active_coeffs[5],
            zero,
            zero,
            nfp=self.vmec_input.nfp,
        )

    def _active_residuals(self, active, boundary):
        solved = self._active_geometry(active)
        constraints = self.constraints(solved, boundary)
        if constraints.shape != self.lower.shape:
            message = (
                f"{constraints.shape[0]} constraints have {self.lower.size} bounds"
            )
            raise ValueError(message)
        return jnp.concatenate([self.residuals(solved, boundary), constraints])

    def _active_flat(self, flat: np.ndarray) -> np.ndarray:
        ns = self.ns
        span = ns * self.mpol * (self.ntor + 1)
        blocks = flat[2 * ns :].reshape(12, span)
        return np.concatenate(
            [flat[ns : 2 * ns], blocks[_ACTIVE_SYMMETRIC_BLOCKS, :].ravel()]
        )

    def _flat_residuals(self, flat, boundary):
        solved = self._geometry(flat)
        constraints = self.constraints(solved, boundary)
        if constraints.shape != self.lower.shape:
            message = (
                f"{constraints.shape[0]} constraints have {self.lower.size} bounds"
            )
            raise ValueError(message)
        return jnp.concatenate([self.residuals(solved, boundary), constraints])

    def _flat_geometry(self, model) -> np.ndarray:
        return autodiff._cpp_geometry_flat(
            model.get_geometry(), self.ns, self.mpol, self.ntor
        )

    def _poloidal_flux_along(self, model, state, direction) -> np.ndarray:
        step = 1.0e-7 / max(np.abs(direction).max(), 1.0e-3)
        sides = []
        for sign in (1.0, -1.0):
            model.set_state(np.ascontiguousarray(state + sign * step * direction))
            model.evaluate(2, 2, False)
            sides.append(np.asarray(model.get_geometry().poloidal_flux, dtype=float))
        return (sides[0] - sides[1]) / (2.0 * step)

    def _chip_cotangents(
        self, model, state: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        contiguous = np.ascontiguousarray(state)
        state_key = contiguous.tobytes()
        if self._chip_cache is not None and self._chip_cache[0] == state_key:
            return self._chip_cache[1], self._chip_cache[2]
        model.set_state(contiguous)
        model.evaluate(2, 2, True)
        phi = np.asarray(model.get_geometry().toroidal_flux, dtype=float)
        unit = self.vmec_input.signgs * 2.0 * np.pi / (self.ns - 1)
        scale = np.where(np.diff(phi) != 0.0, unit, 0.0)
        bars = [np.zeros(self.ns - 1), np.zeros(self.ns - 1)]
        bars[0][0::2], bars[1][1::2] = scale[0::2], scale[1::2]
        _, arrays, span = self.coefficient_map.shape
        shape = (arrays, self.ns, span // self.ns)
        even, odd = (
            np.asarray(model.chip_state_vjp(bar), float).reshape(shape) for bar in bars
        )
        self._chip_cache = (state_key, even, odd)
        return even, odd

    def _geometry_directions(self, model, state, directions) -> np.ndarray:
        ns, count = self.ns, directions.shape[1]
        blocks, arrays, span = self.coefficient_map.shape
        parts = directions.reshape(arrays, span, count)
        coeffs = np.zeros((blocks, span, count))
        for block, array in self._active_blocks:
            coeffs[block] += self.coefficient_map[block, array, :, None] * parts[array]
        result = np.zeros((count, 2 * ns + blocks * span))
        result[:, 2 * ns :] = coeffs.transpose(2, 0, 1).reshape(count, -1)
        if self.vmec_input.ncurr != 0:
            if self.exact_products:
                even_vjp, odd_vjp = self._chip_cotangents(model, state)
                by_surface = parts.reshape(arrays, ns, span // ns, count)
                even_sum = np.einsum("ajm,ajmk->jk", even_vjp, by_surface)
                odd_sum = np.einsum("ajm,ajmk->jk", odd_vjp, by_surface)
                steps = np.zeros((ns - 1, count))
                steps[0::2] = even_sum[:-1:2] + even_sum[1::2]
                steps[1::2] = odd_sum[1:-1:2] + odd_sum[2::2]
                result[:, ns + 1 : 2 * ns] = np.cumsum(steps, axis=0).T
            else:
                result[:, ns : 2 * ns] = [
                    self._poloidal_flux_along(model, state, directions[:, i])
                    for i in range(count)
                ]
        return result

    def _active_directions(self, model, state, directions) -> np.ndarray:
        ns, count = self.ns, directions.shape[1]
        _, arrays, span = self.coefficient_map.shape
        parts_t = np.ascontiguousarray(directions.T).reshape(count, arrays, span)
        result = np.zeros((count, ns + 6 * span))
        sym = result[:, ns:].reshape(count, 6, span)
        for slot, array, scale in self._active_sym_blocks:
            sym[:, slot, :] += parts_t[:, array, :] * scale
        if self.vmec_input.ncurr != 0:
            if self.exact_products:
                even_vjp, odd_vjp = self._chip_cotangents(model, state)
                by_surface = directions.reshape(arrays, ns, span // ns, count)
                even_sum = np.einsum("ajm,ajmk->jk", even_vjp, by_surface)
                odd_sum = np.einsum("ajm,ajmk->jk", odd_vjp, by_surface)
                steps = np.zeros((ns - 1, count))
                steps[0::2] = even_sum[:-1:2] + even_sum[1::2]
                steps[1::2] = odd_sum[1:-1:2] + odd_sum[2::2]
                result[:, 1:ns] = np.cumsum(steps, axis=0).T
            else:
                result[:, :ns] = [
                    self._poloidal_flux_along(model, state, directions[:, i])
                    for i in range(count)
                ]
        return result

    def _evaluation(self, raw: np.ndarray) -> Evaluation:
        first = raw.size - self.lower.size
        parts = self.parts(raw[:first])
        if self.lower.size:
            parts["violation"] = float(self.violations(raw[first:]).max())
        return Evaluation(self._penalized(raw), parts, np.array(raw[first:]))

    def _values(self, flat: np.ndarray, boundary: np.ndarray) -> np.ndarray:
        key = (flat.tobytes(), boundary.tobytes())
        if self._last is None or self._last[0] != key:
            self._last = (key, np.asarray(self._residuals(flat, jnp.asarray(boundary))))
        return self._last[1].copy()

    def evaluate(self, model, boundary) -> Evaluation:
        """Evaluate the residuals and constraints at the model's current state."""
        model.evaluate(2, 2, False)
        return self._evaluation(
            self._values(self._flat_geometry(model), np.asarray(boundary))
        )

    def force_jacobian(self, model, state):
        """Assemble and factor ``H`` on ``interior`` across the worker models."""
        start = time.perf_counter()
        models = self._models_at(model, state, precondition=True)
        plan = self._assembly_plan
        factors = _vmecpp.assemble_and_factor_block_tridiagonal(
            models,
            plan.state_size,
            plan.group_offsets,
            plan.group_indices,
            plan.row_offsets,
            plan.row_gather,
            plan.row_targets,
            self._block_ns,
            self._block_width,
            self._block_members,
            self.exact_products,
            autodiff._DIFFERENCE_STEP,
        )
        self.costs.assembly_seconds += time.perf_counter() - start
        self.costs.assemblies += 1
        return _TwistedMatrix(factors, self.workers)

    def state_tangents(self, model, state, keys, matrix=None) -> np.ndarray:
        """Implicit state tangents ``-H^-1 F_b`` for ``keys``."""
        if matrix is None:
            matrix = self.force_jacobian(model, state)
        start = time.perf_counter()
        models = self._models_at(model, state, precondition=True)
        tangents = np.asfortranarray(
            np.stack([self.boundary_map[key] for key in keys], axis=1)
        )
        forcing = np.asarray(
            _vmecpp.force_products_on_models(
                models, tangents, self.exact_products, autodiff._DIFFERENCE_STEP
            ),
            dtype=np.float64,
        )[self.interior]
        tangents[self.interior, :] = matrix.solve(-forcing)
        self.costs.tangent_seconds += time.perf_counter() - start
        return tangents

    def residual_jacobian(self, model, state, boundary, keys, tangents):
        """Evaluation and total derivatives along ``tangents`` for ``keys``."""
        start = time.perf_counter()
        state = np.ascontiguousarray(state)
        directions = self._active_directions(model, state, tangents)
        model.set_state(state)
        model.evaluate(2, 2, False)
        flat = self._flat_geometry(model)
        boundary = np.asarray(boundary)
        values = self._values(flat, boundary)
        if not keys:
            self.costs.objective_seconds += time.perf_counter() - start
            return self._evaluation(values), np.zeros((values.size, 0))
        b_dirs = np.zeros((len(keys), *boundary.shape))
        for i, key in enumerate(keys):
            b_dirs[(i, *key)] = 1.0
        active_flat = jnp.asarray(self._active_flat(flat))
        wide = jnp.asarray(boundary)
        rows = []
        for first in range(0, len(keys), _TANGENT_CHUNK):
            chunk = range(first, min(first + _TANGENT_CHUNK, len(keys)))
            pad = _TANGENT_CHUNK - len(chunk)
            d_pad = (
                directions[chunk]
                if pad == 0
                else np.pad(directions[chunk], [(0, pad), (0, 0)])
            )
            b_pad = (
                b_dirs[chunk]
                if pad == 0
                else np.pad(b_dirs[chunk], [(0, pad), (0, 0), (0, 0), (0, 0)])
            )
            rows.append(
                np.asarray(
                    self._linearized(
                        active_flat, wide, jnp.asarray(d_pad), jnp.asarray(b_pad)
                    )
                )[: len(chunk)]
            )
        self.costs.objective_seconds += time.perf_counter() - start
        return self._evaluation(values), np.vstack(rows).T

    def _normal_step(self, model, state, force, matrix) -> np.ndarray:
        model.evaluate(2, 2, True)

        def apply(vector: np.ndarray) -> np.ndarray:
            self.costs.normal_products += 1
            full = np.zeros(state.size)
            full[self.interior] = vector
            return autodiff._force_product(model, full, exact=self.exact_products)[
                self.interior
            ]

        return _gmres(apply, matrix.solve, -force)

    def balanced_residuals(self, boundary, state, matrix):
        """Raw residuals ``r``, first-order force-balanced ``r + J_x dn`` and ``dn``."""
        start = time.perf_counter()
        state = np.ascontiguousarray(state)
        full = np.ascontiguousarray(boundary)
        model = self._scratch_model(full)
        model.set_state(state)
        model.evaluate(2, 2, False)
        flat = self._flat_geometry(model)
        force = np.array(model.get_forces())[self.interior]
        values = self._values(flat, full)
        normal = np.zeros(state.size)
        try:
            normal[self.interior] = self._normal_step(model, state, force, matrix)
        except ValueError:
            normal[:] = np.nan
        change = np.full_like(values, np.nan)
        if np.all(np.isfinite(normal)):
            direction = self._active_directions(model, state, normal[:, None])[0]
            change = np.asarray(
                self._along(
                    jnp.asarray(self._active_flat(flat)),
                    jnp.asarray(full),
                    jnp.asarray(direction),
                )
            )
        self.costs.objective_seconds += time.perf_counter() - start
        return values, values + _normal_fraction(full, normal) * change, normal


def _normal_fraction(boundary: np.ndarray, normal: np.ndarray) -> float:
    radius = _NORMAL_RADIUS * np.abs(boundary[0]).max()
    return min(1.0, radius / max(float(np.abs(normal).max()), 1.0e-300))


def _mean_iota(solved: geometry.Geometry) -> jax.Array:
    return (solved.poloidal_flux[-1] - solved.poloidal_flux[0]) / (
        solved.toroidal_flux[-1] - solved.toroidal_flux[0]
    )


@dataclass(kw_only=True)
class QuasisymmetryProblem(JointProblem):
    """SIMSOPT's ``QuasisymmetryRatioResidual`` with aspect-ratio and mean-iota
    constraints or unit-weight targets."""

    surfaces: tuple[float, ...] = tuple(np.arange(1, 11) / 10.0)
    helicity_m: int = 1
    helicity_n: int = 0
    aspect: float = 6.0
    mean_iota: float = 0.42
    ntheta: int = 32
    nphi: int = 32
    targets: bool = False

    def __post_init__(self) -> None:
        if self.lower is None and self.upper is None and not self.targets:
            self.lower = self.upper = [self.aspect, self.mean_iota]
        super().__post_init__()

    def _aspect(self, boundary):
        theta = 2.0 * jnp.pi * jnp.arange(64) / 64
        zeta = 2.0 * jnp.pi * jnp.arange(64) / (64 * self.vmec_input.nfp)
        m = jnp.arange(self.mpol, dtype=jnp.float64)
        n = jnp.arange(-self.ntor, self.ntor + 1, dtype=jnp.float64) * (
            self.vmec_input.nfp
        )
        cos_m, sin_m = jnp.cos(jnp.outer(theta, m)), jnp.sin(jnp.outer(theta, m))
        cos_n, sin_n = jnp.cos(jnp.outer(n, zeta)), jnp.sin(jnp.outer(n, zeta))
        r = cos_m @ boundary[0] @ cos_n + sin_m @ boundary[0] @ sin_n
        bm = boundary[1] * m[:, None]
        z_theta = cos_m @ bm @ cos_n + sin_m @ bm @ sin_n
        area = jnp.abs(2.0 * jnp.pi * jnp.mean(r * z_theta))
        volume = jnp.abs(4.0 * jnp.pi**2 * jnp.mean(0.5 * r**2 * z_theta))
        return volume / (2.0 * jnp.pi**2 * jnp.sqrt(area / jnp.pi) ** 3)

    def residuals(self, solved: geometry.Geometry, boundary: jax.Array) -> jax.Array:
        qs = _qs.quasisymmetry_residuals(
            solved,
            self.surfaces,
            helicity_m=self.helicity_m,
            helicity_n=self.helicity_n,
            ntheta=self.ntheta,
            nphi=self.nphi,
        )
        if not self.targets:
            return qs
        misses = jnp.stack(
            [self._aspect(boundary) - self.aspect, _mean_iota(solved) - self.mean_iota]
        )
        return jnp.concatenate([misses, qs])

    def constraints(self, solved: geometry.Geometry, boundary: jax.Array) -> jax.Array:
        if self.targets:
            return jnp.zeros(0)
        return jnp.stack([self._aspect(boundary), _mean_iota(solved)])

    def parts(self, residuals: np.ndarray) -> dict[str, float]:
        if not self.targets:
            return {"quasisymmetry": float(residuals @ residuals)}
        return {
            "aspect": float(residuals[0]) + self.aspect,
            "mean_iota": float(residuals[1]) + self.mean_iota,
            "quasisymmetry": float(residuals[2:] @ residuals[2:]),
        }


@dataclass
class Step:
    """One accepted step of the optimization."""

    max_mode: int
    evaluation: Evaluation
    force_residual: float
    force_evaluations: int
    seconds: float


@dataclass
class Stage:
    """Termination reason and step counters of one boundary-mode stage."""

    max_mode: int
    stopped: str = "max_steps"
    rejected_steps: int = 0
    failed_solves: int = 0
    tightened: int = 0
    shift_updates: int = 0


@dataclass
class Result:
    """Final boundary, converged state, evaluation, step trace and multipliers."""

    boundary: np.ndarray
    state: np.ndarray
    evaluation: Evaluation
    force_residual: float
    steps: list[Step]
    stages: list[Stage]
    multipliers: np.ndarray


@dataclass
class _Point:
    boundary: np.ndarray
    state: np.ndarray
    residuals: np.ndarray
    balanced: np.ndarray
    normal: np.ndarray | None = None
    matrix: Any = None
    relaxable: bool = True
    constraints: np.ndarray = field(default_factory=lambda: np.zeros(0))
    plain: np.ndarray = field(default_factory=lambda: np.zeros(0))
    outside: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def _unconstrained(self) -> np.ndarray:
        return self.balanced[: self.balanced.size - self.constraints.size]

    @property
    def merit(self) -> float:
        return float(self.balanced @ self.balanced)

    @property
    def size(self) -> float:
        free = self._unconstrained()
        return float(free @ free + self.outside @ self.outside)

    @property
    def raw(self) -> np.ndarray:
        return np.concatenate([self._unconstrained(), self.constraints])

    @property
    def normal_size(self) -> float:
        return 0.0 if self.normal is None else float(np.abs(self.normal).max())

    def normal_step(self) -> np.ndarray:
        if self.normal is None or not np.isfinite(self.normal_size):
            return np.zeros_like(self.state)
        return _normal_fraction(self.boundary, self.normal) * self.normal

    @property
    def merit_error(self) -> float:
        if self.normal is None:
            return 0.0
        frac = _normal_fraction(self.boundary, self.normal)
        change = np.linalg.norm(self.balanced - self.residuals) / frac
        major_r = np.abs(self.boundary[0]).max()
        return float(
            2.0 * np.linalg.norm(self.balanced) * change * self.normal_size / major_r
        )


@dataclass
class _Iterate:
    point: _Point
    tolerance: float
    ceiling: float = LOOSEST_TOLERANCE
    damping: float = _FIRST_DAMPING


@dataclass
class _Trial:
    point: _Point
    force_residual: float
    gain: float
    drop: float
    allowed_error: float


def _penalized(problem: JointProblem, values, balanced) -> dict[str, Any]:
    first = balanced.size - problem.lower.size
    return {
        "residuals": problem._penalized(values),
        "balanced": problem._penalized(balanced),
        "constraints": np.array(balanced[first:]),
        "plain": np.array(values[first:]),
        "outside": problem.shifts.weights * problem._outside(balanced[first:]),
    }


def _on_shifts(problem: JointProblem, point: _Point) -> _Point:
    first = point.balanced.size - problem.lower.size
    values = np.concatenate([point.residuals[:first], point.plain])
    return replace(point, **_penalized(problem, values, point.raw))


def _joint_point(problem: JointProblem, boundary, state, matrix=None) -> _Point:
    state = np.ascontiguousarray(state)
    if matrix is None:
        matrix = problem.force_jacobian(problem._scratch_model(boundary), state)
    vals, bal, normal = problem.balanced_residuals(boundary, state, matrix)
    return _Point(
        boundary, state, normal=normal, matrix=matrix, **_penalized(problem, vals, bal)
    )


def _nested_point(problem: JointProblem, boundary, model) -> _Point:
    state = np.ascontiguousarray(np.array(model.get_state()))
    ev = problem.evaluate(model, boundary)
    out = problem.shifts.weights * problem._outside(ev.constraints)
    return _Point(
        boundary,
        state,
        ev.residuals,
        ev.residuals,
        constraints=ev.constraints,
        plain=ev.constraints,
        outside=out,
    )


def _relaxed_further(
    problem: JointProblem, point: _Point, tolerance: float
) -> _Point | None:
    try:
        model = problem.relax(
            point.boundary, point.state, tolerance, RELAXATION_ITERATIONS
        )
    except RuntimeError:
        return None
    state = np.ascontiguousarray(np.array(model.get_state()))
    if point.matrix is None:
        further = _nested_point(problem, point.boundary, model)
    else:
        vals, bal, normal = problem.balanced_residuals(
            point.boundary, state, point.matrix
        )
        further = replace(
            point, state=state, normal=normal, **_penalized(problem, vals, bal)
        )
    return further if np.isfinite(further.merit) else None


def _tightened(
    problem: JointProblem,
    point: _Point,
    tolerance: float,
    allowed: float,
    end: Stage,
    *,
    single_decade: bool = False,
) -> tuple[_Point, float]:
    while (
        point.relaxable
        and tolerance > NESTED_TOLERANCE
        and (single_decade or point.merit_error > allowed)
    ):
        tighter = max(tolerance / 10.0, NESTED_TOLERANCE)
        further = _relaxed_further(problem, point, tighter)
        if further is None:
            return replace(point, relaxable=False), tolerance
        end.tightened += 1
        point, tolerance = further, tighter
        if single_decade:
            break
    return point, tolerance


def _restored(problem: JointProblem, point: _Point, end: Stage) -> _Point:
    try:
        model = problem.relax(
            point.boundary,
            point.state + point.normal_step(),
            NESTED_TOLERANCE,
            RELAXATION_ITERATIONS,
        )
    except RuntimeError:
        return point
    end.tightened += 1
    restored = _joint_point(problem, point.boundary, model.get_state())
    return restored if np.isfinite(restored.merit) else point


def _step_scale(normal: np.ndarray) -> np.ndarray:
    diag = np.diag(normal)
    return np.maximum(diag, max(1.0e-4 * diag.max(), 1.0e-10))


def _free_step(point: _Point, jacobian, damping: float) -> tuple[np.ndarray, float]:
    normal = jacobian.T @ jacobian
    damped = normal + damping * np.diag(_step_scale(normal))
    delta = -np.linalg.solve(damped, jacobian.T @ point.balanced)
    return delta, point.merit - float(np.sum((point.balanced + jacobian @ delta) ** 2))


def _ridge(
    problem: JointProblem, point: _Point, jacobian, damping: float
) -> np.ndarray:
    first = jacobian.shape[0] - problem.lower.size
    slopes = problem.shifts.weights[:, None] * jacobian[first:]
    active = slopes[problem._distance(point.constraints) != 0.0]
    return damping * _step_scale(
        jacobian[:first].T @ jacobian[:first] + active.T @ active
    )


def _qr_triangle(jacobian: np.ndarray, balanced: np.ndarray, first: int) -> np.ndarray:
    return np.asarray(
        np.linalg.qr(np.column_stack([jacobian[:first], balanced[:first]]), mode="r")
    )


def _bounded_step(
    problem: JointProblem,
    point: _Point,
    keys,
    jacobian,
    damping: float,
    triangle: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    count, size = problem.lower.size, len(keys)
    first = jacobian.shape[0] - count
    weights = problem.shifts.weights
    if triangle is None:
        triangle = _qr_triangle(jacobian, point.balanced, first)
    rows = triangle.shape[0]
    between = problem.lower < problem.upper
    held = rows + size
    matrix = np.zeros((held + count, size + int(between.sum())))
    target = np.zeros(held + count)
    matrix[:rows, :size], target[:rows] = triangle[:, :size], -triangle[:, size]
    matrix[rows:held, :size] = np.diag(
        np.sqrt(_ridge(problem, point, jacobian, damping))
    )
    matrix[held:, :size] = weights[:, None] * jacobian[first:]
    matrix[held + np.flatnonzero(between), size + np.arange(between.sum())] = -weights[
        between
    ]
    offset = (
        point.constraints
        + problem.shifts.values
        - np.where(between, 0.0, problem.lower)
    )
    target[held:] = -weights * offset
    at = np.asarray([point.boundary[key] for key in keys])
    low_b = np.asarray([problem.boundary_lower[key] for key in keys]) - at
    high_b = np.asarray([problem.boundary_upper[key] for key in keys]) - at
    bounds = (
        np.concatenate([low_b, problem.lower[between]]),
        np.concatenate([high_b, problem.upper[between]]),
    )
    solution = scipy.optimize.lsq_linear(matrix, target, bounds=bounds, method="bvls").x
    misfit = matrix @ solution - target
    misfit[rows:held] = 0.0
    return solution[:size], point.merit - float(misfit @ misfit)


def _displaced_boundary(
    problem: JointProblem,
    boundary: np.ndarray,
    keys,
    delta: np.ndarray,
    *,
    bounded: bool,
) -> np.ndarray:
    trial = boundary.copy()
    for key, value in zip(keys, delta, strict=True):
        trial[key] += value
        if bounded:
            trial[key] = np.clip(
                trial[key], problem.boundary_lower[key], problem.boundary_upper[key]
            )
    return trial


def _first_accepted_step(
    problem: JointProblem,
    iterate: _Iterate,
    keys,
    tangents,
    jacobian,
    end: Stage,
    *,
    nested: bool,
    error_fraction: float,
) -> _Trial | None:
    bounded = any(
        np.isfinite(problem.boundary_lower[k]) or np.isfinite(problem.boundary_upper[k])
        for k in keys
    )
    constrained = bounded or problem.lower.size > 0
    cached: tuple[_Point | None, np.ndarray | None] = (None, None)

    def proposal():
        nonlocal cached
        pt = iterate.point
        if constrained:
            if cached[0] is not pt:
                first = jacobian.shape[0] - problem.lower.size
                cached = (pt, _qr_triangle(jacobian, pt.balanced, first))
            step, pred = _bounded_step(
                problem, pt, keys, jacobian, iterate.damping, cached[1]
            )
        else:
            step, pred = _free_step(pt, jacobian, iterate.damping)
        return step, pred, error_fraction * max(pred, STAGE_DROP * pt.size)

    take_normal = not nested
    for _ in range(12):
        delta, predicted, allowed = proposal()
        if predicted < _SMALLEST_DROP * iterate.point.size:
            return None
        if not nested and iterate.point.merit_error > allowed:
            iterate.point, iterate.tolerance = _tightened(
                problem, iterate.point, iterate.tolerance, allowed, end
            )
            delta, predicted, allowed = proposal()
        point = iterate.point
        trial = _displaced_boundary(
            problem, point.boundary, keys, delta, bounded=bounded
        )
        moved = point.state + tangents @ delta
        if take_normal:
            moved = moved + point.normal_step()
        try:
            niter = None if nested else RELAXATION_ITERATIONS
            relaxed = problem.relax(trial, moved, iterate.tolerance, niter)
        except RuntimeError:
            end.failed_solves += 1
            iterate.damping *= 4.0
            take_normal = False
            continue
        force_residual = relaxed.fsqr + relaxed.fsqz + relaxed.fsql
        candidate = _nested_point(problem, trial, relaxed)
        holds = force_residual <= max(30.0 * iterate.tolerance, 1.0e-4)
        if holds and not nested:
            plain = float(point.residuals @ point.residuals)
            holds = (
                candidate.merit <= plain + abs(plain - point.merit) + 0.25 * predicted
            )
            if holds:
                clear = point.merit - candidate.merit > _CLEAR_DROP * predicted
                factors = None if clear else point.matrix
                candidate = _joint_point(problem, trial, candidate.state, factors)
                candidate, iterate.tolerance = _tightened(
                    problem, candidate, iterate.tolerance, allowed, end
                )
        if holds:
            scale = max(predicted, 1.0e-300)
            gain = (point.merit - candidate.merit) / scale
            if not nested and gain > 1.0e-3 and candidate.matrix is point.matrix:
                factored = _joint_point(problem, trial, candidate.state)
                if np.isfinite(factored.merit):
                    candidate = factored
                    gain = (point.merit - candidate.merit) / scale
            if gain > 1.0e-3:
                drop = (point.merit - candidate.merit) / max(point.size, 1.0e-300)
                return _Trial(candidate, force_residual, gain, drop, allowed)
            if not nested and point.relaxable and iterate.tolerance > NESTED_TOLERANCE:
                iterate.point, iterate.tolerance = _tightened(
                    problem, point, iterate.tolerance, 0.0, end, single_decade=True
                )
                if iterate.point.relaxable:
                    iterate.ceiling = iterate.tolerance
        end.rejected_steps += 1
        iterate.damping *= 4.0
        take_normal = take_normal and holds
    return None


def _moved_shifts(
    problem: JointProblem, iterate: _Iterate, end: Stage, tolerance: float
) -> bool:
    point = iterate.point
    if end.shift_updates >= _SHIFT_UPDATES:
        return False
    slow = problem.shift(point.constraints, tolerance)
    if slow is None:
        return False
    end.shift_updates += 1
    free = point._unconstrained()
    faint = point.outside**2 < free @ free
    problem.stiffen(
        slow | ((problem.violations(point.constraints) > tolerance) & faint)
    )
    iterate.point = _on_shifts(problem, point)
    return True


def _run_stage(
    problem: JointProblem,
    iterate: _Iterate,
    max_mode: int,
    *,
    last: bool,
    nested: bool,
    error_fraction: float,
    max_steps: int,
    constraint_tolerance: float,
    start: float,
    steps: list[Step],
    log,
) -> Stage:
    end = Stage(max_mode)
    iterate.damping, iterate.ceiling = _FIRST_DAMPING, LOOSEST_TOLERANCE
    if not nested:
        if last:
            iterate.point = _restored(problem, iterate.point, end)
            iterate.tolerance = iterate.ceiling = NESTED_TOLERANCE
        elif iterate.tolerance <= NESTED_TOLERANCE:
            allowed_floor = error_fraction * STAGE_DROP * iterate.point.size
            cap = max(iterate.tolerance, min(_FIRST_TOLERANCE, allowed_floor))
            ratio = 0.5 * allowed_floor / max(iterate.point.merit_error, 1.0e-300)
            iterate.tolerance = float(
                np.clip(iterate.tolerance * ratio, iterate.tolerance, cap)
            )
    keys = boundary_modes(max_mode, problem.ntor)
    slow, restored, weighed = 0, False, False
    for _ in range(max_steps):
        point = iterate.point
        model = problem._scratch_model(point.boundary)
        tangents = problem.state_tangents(model, point.state, keys, point.matrix)
        _, jacobian = problem.residual_jacobian(
            model, point.state, point.boundary, keys, tangents
        )
        if not weighed:
            if problem.balance(jacobian):
                iterate.point = _on_shifts(problem, point)
            weighed = True
        refused = end.rejected_steps + end.failed_solves
        trial = _first_accepted_step(
            problem,
            iterate,
            keys,
            tangents,
            jacobian,
            end,
            nested=nested,
            error_fraction=error_fraction,
        )
        if trial is None:
            if nested or restored or refused == end.rejected_steps + end.failed_solves:
                if last and _moved_shifts(problem, iterate, end, constraint_tolerance):
                    restored, slow, iterate.damping = False, 0, _FIRST_DAMPING
                    continue
                end.stopped = "no_step"
                break
            iterate.point = _restored(problem, iterate.point, end)
            iterate.tolerance, iterate.damping, restored = (
                NESTED_TOLERANCE,
                _FIRST_DAMPING,
                True,
            )
            continue
        restored = False
        limited = iterate.damping > _FIRST_DAMPING and trial.gain > 0.5
        if trial.gain > 0.5:
            iterate.damping = max(iterate.damping / (10.0 if limited else 3.0), 1.0e-9)
        elif trial.gain < 0.25:
            iterate.damping *= 2.0
        iterate.point = trial.point
        if not nested:
            ratio = 0.5 * trial.allowed_error / max(trial.point.merit_error, 1.0e-300)
            cap = min(10.0 * iterate.tolerance, iterate.ceiling)
            iterate.tolerance = float(
                np.clip(iterate.tolerance * ratio, iterate.tolerance, cap)
            )
        ev = problem._evaluation(trial.point.raw)
        steps.append(
            Step(
                max_mode,
                ev,
                trial.force_residual,
                problem.costs.force_evaluations,
                time.perf_counter() - start,
            )
        )
        if log is not None:
            named = "".join(f" {k} {v:.5g}" for k, v in ev.parts.items())
            log(
                f"modes {max_mode} step {len(steps):3d} merit {ev.merit:.4e}{named}"
                f" force {trial.force_residual:.1e} evals {problem.costs.force_evaluations}"
            )
        if trial.drop >= STAGE_DROP:
            slow = 0
        elif not limited:
            slow += 1
        if slow >= 3:
            if last and _moved_shifts(problem, iterate, end, constraint_tolerance):
                slow = 0
                continue
            end.stopped = "stalled"
            break
    if log is not None:
        shifts = f", {end.shift_updates} shift updates" if problem.lower.size else ""
        log(
            f"modes {max_mode} stopped: {end.stopped}, {end.rejected_steps} rejected"
            f" steps, {end.failed_solves} failed solves, {end.tightened} tightened{shifts}"
        )
    return end


def optimize(
    problem: JointProblem,
    stages=(1, 2, 3),
    *,
    nested: bool = False,
    error_fraction: float = 0.01,
    max_steps: int = 120,
    constraint_tolerance: float = CONSTRAINT_TOLERANCE,
    log=None,
) -> Result:
    """Optimize ``problem`` across ``stages`` jointly or with converged steps."""
    if max(stages) > problem.max_mode:
        message = f"stage {max(stages)} is above max_mode {problem.max_mode}"
        raise ValueError(message)
    start = time.perf_counter()
    boundary = problem.boundary0.copy()
    model = problem.relax(boundary, ftol=_FIRST_TOLERANCE)
    if nested:
        first = _nested_point(problem, boundary, model)
        if np.isfinite(first.merit):
            first = _relaxed_further(problem, first, NESTED_TOLERANCE) or first
        iterate = _Iterate(first, NESTED_TOLERANCE)
    else:
        iterate = _Iterate(
            _joint_point(problem, boundary, model.get_state()), _FIRST_TOLERANCE
        )
    if not np.isfinite(iterate.point.merit):
        message = "the residuals are not finite at the first state"
        raise ValueError(message)
    steps: list[Step] = []
    ends = [
        _run_stage(
            problem,
            iterate,
            max_mode,
            last=index == len(stages) - 1,
            nested=nested,
            error_fraction=error_fraction,
            max_steps=max_steps,
            constraint_tolerance=constraint_tolerance,
            start=start,
            steps=steps,
            log=log,
        )
        for index, max_mode in enumerate(stages)
    ]
    point = iterate.point
    try:
        model = problem.relax(
            point.boundary, point.state + point.normal_step(), NESTED_TOLERANCE
        )
    except RuntimeError:
        model = problem.relax(point.boundary, point.state, NESTED_TOLERANCE)
    force_residual = model.fsqr + model.fsqz + model.fsql
    return Result(
        point.boundary,
        np.array(model.get_state()),
        problem.evaluate(model, point.boundary),
        force_residual,
        steps,
        ends,
        problem.multipliers(),
    )


def converged_input(problem: JointProblem, boundary, *, pin_gauge: bool, ns: int = 51):
    """Two-stage multigrid ``VmecInput`` for a cold verification solve of
    ``boundary``."""
    return problem.vmec_input.model_copy(
        update={
            "rbc": boundary[0],
            "zbs": boundary[1],
            "always_fix_m1_gauge": pin_gauge,
            "ns_array": np.asarray([16, ns]),
            "ftol_array": np.asarray([1.0e-8, 1.0e-13]),
            "niter_array": np.asarray([5000, 50000]),
        }
    )


__all__ = [
    "CONSTRAINT_TOLERANCE",
    "LOOSEST_TOLERANCE",
    "NESTED_TOLERANCE",
    "RELAXATION_ITERATIONS",
    "STAGE_DROP",
    "Costs",
    "Evaluation",
    "JointProblem",
    "QuasisymmetryProblem",
    "Result",
    "Shifts",
    "Stage",
    "Step",
    "boundary_modes",
    "converged_input",
    "optimize",
]
