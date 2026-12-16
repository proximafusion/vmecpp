# SPDX-FileCopyrightText: 2026-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Coil currents of a free-boundary equilibrium for a target aspect ratio and mean iota:
the currents, the boundary and the interior VMEC state move together under VMEC++'s
discrete free-boundary force equations.

VMEC++'s own free-boundary run checks each result.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import vmecpp
from vmecpp import _iteration, _qs, autodiff, geometry
from vmecpp.cpp import _vmecpp  # type: ignore[import]

jax.config.update("jax_enable_x64", True)

TEST_DATA = (
    Path(__file__)
    .resolve()
    .parents[1]
    .joinpath("src", "vmecpp", "cpp", "vmecpp", "test_data")
)

MAX_MOVE = 1.0e-2  # largest boundary-coefficient move in one optimization step, in m


def cth_like(ns: int):
    """The CTH-like free-boundary input on one radial grid and the response table of its
    two coil groups."""
    vmec_input = vmecpp.VmecInput.from_file(TEST_DATA / "cth_like_free_bdy.json")
    vmec_input.ns_array = np.array([ns])
    vmec_input.ftol_array = np.array([1.0e-12])
    vmec_input.niter_array = np.array([20000])
    vmec_input.lfreeb = True
    vmec_input.mgrid_file = "NONE"
    vmec_input.always_fix_m1_gauge = True
    vmec_input.return_outputs_even_if_not_converged = True
    response = vmecpp.MagneticFieldResponseTable.from_coils_file(
        TEST_DATA / "coils.cth_like",
        vmecpp.MakegridParameters.from_file(
            TEST_DATA / "makegrid_parameters_cth_like.json"
        ),
    )
    return vmec_input, response


def solovev_free_boundary(ns: int):
    """The axisymmetric Solovev free-boundary input on one radial grid and its response
    table."""
    vmec_input = vmecpp.VmecInput.from_file(TEST_DATA / "solovev_free_bdy.json")
    vmec_input.ns_array = np.array([ns])
    vmec_input.ftol_array = np.array([1.0e-12])
    vmec_input.niter_array = np.array([20000])
    vmec_input.lfreeb = True
    vmec_input.mgrid_file = "NONE"
    vmec_input.always_fix_m1_gauge = True
    vmec_input.return_outputs_even_if_not_converged = True
    response = vmecpp.MagneticFieldResponseTable.from_coils_file(
        TEST_DATA / "coils.solovev",
        vmecpp.MakegridParameters.from_file(
            TEST_DATA / "makegrid_parameters_solovev.json"
        ),
    )
    return vmec_input, response


class CoilCurrents:
    """External magnetic field of coil groups whose controls are their currents."""

    def __init__(self, response: vmecpp.MagneticFieldResponseTable) -> None:
        self.response = response
        self._cpp_table = response._to_cpp_magnetic_field_response_table()

    def create_model(self, indata, ns: int, controls: np.ndarray):
        copy = indata.copy()
        copy.extcur = np.asarray(controls, dtype=float)
        return _vmecpp.VmecModel.create(copy, ns, self._cpp_table)

    def apply_to_model(self, model, controls: np.ndarray) -> None:
        model.set_magnetic_field_response(
            self._cpp_table, np.asarray(controls, dtype=float)
        )

    def for_run(self, controls: np.ndarray):
        """The response table and coil currents that ``vmecpp.run`` takes."""
        return self.response, np.asarray(controls, dtype=float)


def _aspect_from_geometry(solved: geometry.Geometry) -> jax.Array:
    """Aspect ratio of the last closed flux surface of ``solved``."""
    mpol = solved.r_cc.shape[1]
    ntor = solved.r_cc.shape[2] - 1
    theta = 2.0 * jnp.pi * jnp.arange(64) / 64
    zeta = 2.0 * jnp.pi * jnp.arange(64) / (64 * solved.nfp)
    m = jnp.arange(mpol, dtype=jnp.float64)
    n = jnp.arange(ntor + 1, dtype=jnp.float64)
    cos_m = jnp.cos(m[:, None] * theta[None, :])
    sin_m = jnp.sin(m[:, None] * theta[None, :])
    cos_n = jnp.cos(n[:, None] * solved.nfp * zeta[None, :])
    sin_n = jnp.sin(n[:, None] * solved.nfp * zeta[None, :])
    r_cc = solved.r_cc[-1]
    r_ss = solved.r_ss[-1]
    z_sc = solved.z_sc[-1]
    z_cs = solved.z_cs[-1]
    r = jnp.einsum("mn,mt,nz->tz", r_cc, cos_m, cos_n) + jnp.einsum(
        "mn,mt,nz->tz", r_ss, sin_m, sin_n
    )
    z_theta = jnp.einsum("mn,mt,nz->tz", z_sc * m[:, None], cos_m, cos_n) - jnp.einsum(
        "mn,mt,nz->tz", z_cs * m[:, None], sin_m, sin_n
    )
    area = jnp.abs(2.0 * jnp.pi * jnp.mean(r * z_theta))
    volume = jnp.abs(4.0 * jnp.pi**2 * jnp.mean(0.5 * r**2 * z_theta))
    return volume / (2.0 * jnp.pi**2 * jnp.sqrt(area / jnp.pi) ** 3)


def _mean_iota(solved: geometry.Geometry) -> jax.Array:
    return (solved.poloidal_flux[-1] - solved.poloidal_flux[0]) / (
        solved.toroidal_flux[-1] - solved.toroidal_flux[0]
    )


def _active_interior_and_boundary(
    model, *, exact: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Active interior and boundary state entries, excluding structural nulls and the
    pinned ``m = 1`` gauge."""
    interior_all, edge_all = autodiff._interior_and_boundary(model)
    gauge = autodiff._gauge_entries(model)
    interior_cand = np.setdiff1d(interior_all, gauge)
    edge_cand = np.setdiff1d(edge_all, gauge)
    rng = np.random.default_rng(0)
    probe = np.zeros(model.get_state().size)
    probe[interior_cand] = rng.standard_normal(interior_cand.size)
    probe[edge_cand] = rng.standard_normal(edge_cand.size)
    if exact:
        col_prod = np.asarray(model.exact_hessian_vector_product(probe, True))
        row_prod = np.asarray(model.exact_hessian_vector_product_transpose(probe, True))
        active = (np.abs(col_prod) > 0.0) & (np.abs(row_prod) > 0.0)
    else:
        col_prod = np.asarray(model.hessian_vector_product(probe, 1.0e-7))
        active = np.abs(col_prod) > 0.0
    return interior_cand[active[interior_cand]], edge_cand[active[edge_cand]]


@dataclass(kw_only=True)
class FreeBoundaryProblem:
    """Target aspect ratio, mean iota and optional quasisymmetry on a free-boundary
    equilibrium governed by VMEC++'s discrete force equations."""

    vmec_input: vmecpp.VmecInput
    field: Any
    scales: np.ndarray
    controls0: np.ndarray | None = None
    aspect: float = 6.0
    mean_iota: float = 0.42
    surfaces: tuple[float, ...] = ()
    helicity_m: int = 1
    helicity_n: int = 0
    ntheta: int = 32
    nphi: int = 32
    tether: float = 0.0
    anchor: np.ndarray | None = None
    workers: int = 1
    exact_products: bool = bool(_vmecpp.VMECPP_ENABLE_ENZYME)
    force_step: float = 1.0e-6
    control_step: float = 1.0e-4
    linearizations: int = field(default=0, init=False)
    assemblies: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not jax.config.read("jax_enable_x64"):
            message = "FreeBoundaryProblem needs jax_enable_x64"
            raise ValueError(message)
        if self.vmec_input.lasym:
            message = "FreeBoundaryProblem requires a stellarator-symmetric input"
            raise ValueError(message)
        self.scales = np.asarray(self.scales, dtype=float)
        self.mpol = int(self.vmec_input.mpol)
        self.ntor = int(self.vmec_input.ntor)
        self.ns = int(np.asarray(self.vmec_input.ns_array)[-1])
        self.nfp = int(self.vmec_input.nfp)
        freeb_input = self.vmec_input.model_copy(
            update={
                "lfreeb": True,
                "always_fix_m1_gauge": True,
                "ns_array": np.array([self.ns]),
                "ftol_array": np.asarray(self.vmec_input.ftol_array)[-1:],
                "niter_array": np.asarray(self.vmec_input.niter_array)[-1:],
            }
        )
        self.template = freeb_input._to_cpp_vmecindata()
        if self.controls0 is None:
            self.controls0 = np.asarray(self.vmec_input.extcur, dtype=float).copy()
        else:
            self.controls0 = np.asarray(self.controls0, dtype=float).copy()
        if self.anchor is not None:
            self.anchor = np.asarray(self.anchor, dtype=float)

        probe = self.field.create_model(self.template, self.ns, self.controls0)
        probe.activate_free_boundary()
        probe.evaluate(2, 2, False, True)
        if probe.restart_reason == _iteration.RestartReason.BAD_JACOBIAN:
            probe.reinitialize()
            probe.activate_free_boundary()
            probe.evaluate(2, 2, False, True)
        self.state_size = int(probe.get_state().size)
        self.interior, self.boundary = _active_interior_and_boundary(
            probe, exact=self.exact_products
        )
        self._assembly_plan = autodiff._build_assembly_plan(
            probe, self.interior, transposed=False
        )
        self._eye_boundary = np.zeros(
            (self.state_size, self.boundary.size), dtype=np.float64, order="F"
        )
        self._eye_boundary[self.boundary, np.arange(self.boundary.size)] = 1.0

        # Plasma boundary forces depend only on surfaces ns-3, ns-2, ns-1.
        modes_per_surface = self.mpol * (self.ntor + 1)
        n_spans = 6 if probe.lthreed else 3
        self._edge_mask = np.zeros(self.state_size, dtype=bool)
        for span in range(n_spans):
            base = span * self.ns * modes_per_surface
            for j in range(max(0, self.ns - 3), self.ns):
                self._edge_mask[
                    base + j * modes_per_surface : base + (j + 1) * modes_per_surface
                ] = True

        self._needs_interior_vac_coupling = bool(
            self.vmec_input.ncurr == 0 or float(self.vmec_input.curtor) != 0.0
        )

        self._models = [probe]
        for _ in range(max(1, self.workers) - 1):
            extra = self.field.create_model(self.template, self.ns, self.controls0)
            extra.activate_free_boundary()
            self._models.append(extra)
        self._applied_controls: np.ndarray | None = self.controls0.copy()

        self._residuals_fn = jax.jit(self._flat_residuals)
        self._jvp_batch = jax.jit(
            lambda flat, dirs: jax.vmap(jax.linearize(self._flat_residuals, flat)[1])(
                dirs
            )
        )

    def _geometry(self, flat: jax.Array) -> geometry.Geometry:
        ns = self.ns
        coeffs = flat[2 * ns :].reshape(12, ns, self.mpol, self.ntor + 1)
        return geometry.Geometry(flat[:ns], flat[ns : 2 * ns], *coeffs, nfp=self.nfp)

    def _flat_residuals(self, flat: jax.Array) -> jax.Array:
        solved = self._geometry(flat)
        misses = jnp.stack(
            [
                _aspect_from_geometry(solved) - self.aspect,
                _mean_iota(solved) - self.mean_iota,
            ]
        )
        if not self.surfaces:
            return misses
        qs = _qs.quasisymmetry_residuals(
            solved,
            self.surfaces,
            helicity_m=self.helicity_m,
            helicity_n=self.helicity_n,
            ntheta=self.ntheta,
            nphi=self.nphi,
        )
        return jnp.concatenate([misses, qs])

    def parts(self, residuals: np.ndarray) -> dict[str, float]:
        """Aspect ratio, mean iota and optional quasisymmetry total from
        ``residuals``."""
        out = {
            "aspect": float(residuals[0]) + self.aspect,
            "mean_iota": float(residuals[1]) + self.mean_iota,
        }
        if self.surfaces:
            qs = np.asarray(residuals[2:], dtype=float)
            out["quasisymmetry"] = float(qs @ qs)
        return out

    def _flat_geometry(self, model) -> np.ndarray:
        return autodiff._cpp_geometry_flat(
            model.get_geometry(), self.ns, self.mpol, self.ntor
        )

    def _geometry_directions(
        self, model, state: np.ndarray, tangents: np.ndarray
    ) -> np.ndarray:
        """Geometry tangents for each column of ``tangents``."""
        if self.exact_products or self.vmec_input.ncurr == 0:
            zero_toroidal = np.zeros(self.ns, dtype=float)
            rows = []
            for col in range(tangents.shape[1]):
                coeff_dot, flux_dot = model.geometry_state_jvp(
                    np.ascontiguousarray(tangents[:, col])
                )
                rows.append(
                    np.concatenate(
                        [
                            zero_toroidal,
                            np.asarray(flux_dot, dtype=float),
                            np.asarray(coeff_dot, dtype=float),
                        ]
                    )
                )
            return np.stack(rows, axis=0)
        # Non-Enzyme ncurr=1 fallback: central difference of the geometry state.
        rows = []
        for col in range(tangents.shape[1]):
            direction = tangents[:, col]
            scale = max(float(np.abs(direction).max()), 1.0e-3)
            step = 1.0e-7 / scale
            sides = []
            for sign in (1.0, -1.0):
                model.set_state(np.ascontiguousarray(state + sign * step * direction))
                model.evaluate(2, 2, False, True)
                sides.append(self._flat_geometry(model))
            rows.append((sides[0] - sides[1]) / (2.0 * step))
        model.set_state(state)
        model.evaluate(2, 2, False, True)
        return np.stack(rows, axis=0)

    def _set_controls(self, controls: np.ndarray) -> None:
        controls = np.asarray(controls, dtype=float)
        if self._applied_controls is not None and np.array_equal(
            controls, self._applied_controls
        ):
            return
        for model in self._models:
            self.field.apply_to_model(model, controls)
        self._applied_controls = controls.copy()

    def initial_state(self, controls: np.ndarray, ftol: float = 1.0e-10) -> np.ndarray:
        """Run VMEC++'s free-boundary iteration to ``ftol`` to enter Newton's basin."""
        coarse = self.template.copy()
        coarse.ftol_array = np.array([float(ftol)])
        coarse.niter_array = np.array([20000])
        model = self.field.create_model(coarse, self.ns, controls)
        model.solve()
        model.activate_free_boundary()
        return np.array(model.get_state(), dtype=float)

    def force(self, state: np.ndarray, controls: np.ndarray) -> np.ndarray:
        """VMEC++'s discrete free-boundary force vector at ``state`` and
        ``controls``."""
        self._set_controls(controls)
        model = self._models[0]
        model.set_state(np.ascontiguousarray(state, dtype=float))
        model.evaluate(2, 2, False, True)
        if model.restart_reason == _iteration.RestartReason.BAD_JACOBIAN:
            message = "bad Jacobian during free-boundary force evaluation"
            raise ValueError(message)
        return np.array(model.get_forces(), dtype=float)

    def _control_jacobian(self, state: np.ndarray, controls: np.ndarray) -> np.ndarray:
        """Derivative of the discrete boundary force with respect to controls in units
        of ``scales``."""
        state = np.ascontiguousarray(state, dtype=float)
        controls = np.asarray(controls, dtype=float)
        count = controls.size
        step = self.control_step
        perturbed = []
        for idx in range(count):
            for sign in (1.0, -1.0):
                moved = controls.copy()
                moved[idx] += sign * step * self.scales[idx]
                perturbed.append(moved)

        n_models = len(self._models)
        columns = []
        for start in range(0, len(perturbed), n_models):
            chunk = perturbed[start : start + n_models]
            batch_models = self._models[: len(chunk)]
            for model, ctrl in zip(batch_models, chunk, strict=True):
                self.field.apply_to_model(model, ctrl)
            forces = np.asarray(
                _vmecpp.vacuum_forces_for_models(batch_models, state, True),
                dtype=float,
            )
            columns.append(forces[self.boundary, :])
        self._applied_controls = None
        all_cols = np.concatenate(columns, axis=1)
        return (all_cols[:, 0::2] - all_cols[:, 1::2]) / (2.0 * step)

    def linearize(self, state: np.ndarray, controls: np.ndarray) -> dict[str, Any]:
        """Exact linearization of VMEC++'s discrete free-boundary force equations and
        the objective at ``state`` and ``controls``."""
        state = np.ascontiguousarray(state, dtype=float)
        controls = np.asarray(controls, dtype=float)
        self._set_controls(controls)
        _vmecpp.evaluate_on_models(self._models, state, False)
        model0 = self._models[0]
        if model0.restart_reason == _iteration.RestartReason.BAD_JACOBIAN:
            message = "bad Jacobian at free-boundary state"
            raise ValueError(message)
        force = np.array(model0.get_forces(), dtype=float)
        f_int = force[self.interior]
        f_bdy = force[self.boundary]

        # Exact interior block-tridiagonal Jacobian H_II and interior-boundary coupling.
        matrix = autodiff._assemble_block_tridiagonal(
            model0,
            self.interior,
            transposed=False,
            extra_models=self._models[1:],
            exact=self.exact_products,
            plan=self._assembly_plan,
        )
        matrix.factorize()
        self.assemblies += 1

        h_b = np.asarray(
            _vmecpp.force_products_on_models(
                self._models,
                self._eye_boundary,
                self.exact_products,
                autodiff._DIFFERENCE_STEP,
            ),
            dtype=float,
        )
        tangents = matrix.solve(-h_b[self.interior, :])

        v_full = np.zeros(
            (self.state_size, self.boundary.size), dtype=np.float64, order="F"
        )
        v_full[self.interior, :] = tangents
        v_full[self.boundary, np.arange(self.boundary.size)] = 1.0

        # Exact Schur complement S = dF_bdy / dx_bdy along dx_int = T dx_bdy.
        if self.exact_products:
            v_edge = v_full.copy()
            v_edge[~self._edge_mask, :] = 0.0
            s_plasma = np.asarray(
                _vmecpp.force_products_on_models(
                    self._models, v_edge, True, autodiff._DIFFERENCE_STEP
                ),
                dtype=float,
            )[self.boundary, :]
            h_vac = self.force_step
            states_pm = np.empty(
                (self.state_size, 2 * self.boundary.size), dtype=np.float64, order="F"
            )
            states_pm[:, 0::2] = state[:, None] + h_vac * v_full
            states_pm[:, 1::2] = state[:, None] - h_vac * v_full
            fv_pm = np.asarray(
                _vmecpp.vacuum_forces_on_models(self._models, states_pm, True),
                dtype=float,
            )
            s_vac = (fv_pm[self.boundary, 0::2] - fv_pm[self.boundary, 1::2]) / (
                2.0 * h_vac
            )
            schur = s_plasma + s_vac
        else:
            schur = np.asarray(
                _vmecpp.force_products_on_models(
                    self._models, v_full, False, autodiff._DIFFERENCE_STEP
                ),
                dtype=float,
            )[self.boundary, :]

        # Exact interior-to-boundary coupling H_BI * dn.
        def apply_h_bi(dn_vec: np.ndarray) -> np.ndarray:
            dn_full = np.zeros(self.state_size, dtype=float)
            dn_full[self.interior] = dn_vec
            if self.exact_products:
                dn_edge = dn_full.copy()
                dn_edge[~self._edge_mask] = 0.0
                model0.set_state(state)
                out = np.asarray(
                    model0.exact_hessian_vector_product(dn_edge, True), dtype=float
                )[self.boundary]
                dn_norm = float(np.linalg.norm(dn_full))
                if self._needs_interior_vac_coupling and dn_norm > 0.0:
                    eps = self.force_step / max(dn_norm, 1.0)
                    pair = np.asfortranarray(
                        np.column_stack([state + eps * dn_full, state - eps * dn_full])
                    )
                    fvd = np.asarray(
                        _vmecpp.vacuum_forces_on_models(
                            self._models[: min(2, len(self._models))], pair, True
                        ),
                        dtype=float,
                    )
                    out = out + (fvd[self.boundary, 0] - fvd[self.boundary, 1]) / (
                        2.0 * eps
                    )
                return out
            model0.set_state(state)
            return np.asarray(
                model0.hessian_vector_product(dn_full, autodiff._DIFFERENCE_STEP),
                dtype=float,
            )[self.boundary]

        def solve_coupled(force_vec: np.ndarray) -> np.ndarray:
            dn_loc = matrix.solve(-force_vec[self.interior])
            hbi = apply_h_bi(dn_loc)
            dx_bdy_loc = -np.linalg.solve(schur, force_vec[self.boundary] + hbi)
            dx_loc = np.zeros(self.state_size, dtype=float)
            dx_loc[self.interior] = dn_loc + tangents @ dx_bdy_loc
            dx_loc[self.boundary] = dx_bdy_loc
            return dx_loc

        restore_raw = solve_coupled(force)
        largest_bdy = max(float(np.abs(restore_raw[self.boundary]).max()), 1.0e-300)
        restore_scale = min(1.0, MAX_MOVE / largest_bdy)
        restore = restore_raw * restore_scale

        # Control sensitivity dx / dc (in units of scales).
        df_dc = self._control_jacobian(state, controls)
        dx_bdy_dc = -np.linalg.solve(schur, df_dc)
        sensitivity = np.zeros((self.state_size, controls.size), dtype=float)
        sensitivity[self.interior, :] = tangents @ dx_bdy_dc
        sensitivity[self.boundary, :] = dx_bdy_dc

        # Objective residuals and exact sensitivities via geometry_state_jvp + JAX.
        self._set_controls(controls)
        model0.set_state(state)
        model0.evaluate(2, 2, False, True)
        flat = self._flat_geometry(model0)
        residuals = np.asarray(self._residuals_fn(jnp.asarray(flat)), dtype=float)
        dirs_state = np.column_stack([restore, sensitivity])
        geom_dirs = self._geometry_directions(model0, state, dirs_state)
        jvp_out = np.asarray(
            self._jvp_batch(jnp.asarray(flat), jnp.asarray(geom_dirs)), dtype=float
        )
        balanced = residuals + jvp_out[0]
        reduced = jvp_out[1:].T
        if self.tether:
            held = self.tether * (controls - self.anchor) / self.scales
            balanced = np.concatenate([balanced, held])
            reduced = np.vstack([reduced, self.tether * np.eye(held.size)])

        self.linearizations += 1
        return {
            "state": state.copy(),
            "controls": controls.copy(),
            "residuals": residuals,
            "force": force,
            "force_int": f_int,
            "force_bdy": f_bdy,
            "force_norm": float(
                max(np.abs(f_int).max(initial=0.0), np.abs(f_bdy).max(initial=0.0))
            ),
            "schur": schur,
            "tangents": tangents,
            "restore": restore,
            "restore_raw": restore_raw,
            "restorable": largest_bdy <= MAX_MOVE,
            "sensitivity": sensitivity,
            "balanced": balanced,
            "reduced": reduced,
            "merit": float(balanced @ balanced),
        }

    def boundary_coefficients(
        self, state: np.ndarray, controls: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The ``(rbc, zbs)`` boundary arrays of ``state`` in VMECInput layout."""
        self._set_controls(controls)
        model = self._models[0]
        model.set_state(np.ascontiguousarray(state, dtype=float))
        model.evaluate(2, 2, False, True)
        flat = self._flat_geometry(model)
        coeffs = flat[2 * self.ns :].reshape(12, self.ns, self.mpol, self.ntor + 1)
        r_cc = coeffs[0, -1]
        r_ss = coeffs[1, -1]
        z_sc = coeffs[4, -1]
        z_cs = coeffs[5, -1]
        rbc = np.zeros((self.mpol, 2 * self.ntor + 1), dtype=float)
        zbs = np.zeros((self.mpol, 2 * self.ntor + 1), dtype=float)
        rbc[:, self.ntor] = r_cc[:, 0]
        zbs[:, self.ntor] = z_sc[:, 0]
        for n in range(1, self.ntor + 1):
            rbc[0, self.ntor + n] = r_cc[0, n]
            zbs[0, self.ntor + n] = -z_cs[0, n]
            rbc[1:, self.ntor + n] = 0.5 * (r_cc[1:, n] + r_ss[1:, n])
            rbc[1:, self.ntor - n] = 0.5 * (r_cc[1:, n] - r_ss[1:, n])
            zbs[1:, self.ntor + n] = 0.5 * (z_sc[1:, n] - z_cs[1:, n])
            zbs[1:, self.ntor - n] = 0.5 * (z_sc[1:, n] + z_cs[1:, n])
        rbc[0, : self.ntor] = 0.0
        zbs[0, : self.ntor + 1] = 0.0
        return rbc, zbs


def converge(
    problem: FreeBoundaryProblem,
    state: np.ndarray | None,
    controls: np.ndarray,
    tolerance: float = 1.0e-10,
    max_steps: int = 20,
) -> dict[str, Any]:
    """Coupled Newton on VMEC++'s discrete free-boundary force equations until every
    interior and boundary force component is below ``tolerance``."""
    controls = np.asarray(controls, dtype=float)
    if state is None:
        state = problem.initial_state(controls)
    point = problem.linearize(state, controls)
    for _ in range(max_steps):
        if point["force_norm"] < tolerance:
            return point
        dx = point["restore_raw"]
        dx_norm = float(np.linalg.norm(dx))
        f_norm = float(
            np.hypot(
                np.linalg.norm(point["force_int"]),
                np.linalg.norm(point["force_bdy"]),
            )
        )
        max_bdy = float(np.abs(dx[problem.boundary]).max())
        alpha = min(1.0, 2.0 * MAX_MOVE / max(max_bdy, 1.0e-300))
        for _ in range(10):
            trial_state = point["state"] + alpha * dx
            try:
                trial = problem.linearize(trial_state, controls)
            except (ValueError, RuntimeError):
                alpha *= 0.5
                continue
            trial_f_norm = float(
                np.hypot(
                    np.linalg.norm(trial["force_int"]),
                    np.linalg.norm(trial["force_bdy"]),
                )
            )
            trial_dx_norm = float(np.linalg.norm(trial["restore_raw"]))
            if (
                trial["force_norm"] < tolerance
                or trial_dx_norm < dx_norm
                or trial_f_norm < f_norm
            ):
                point = trial
                break
            alpha *= 0.5
        else:
            message = "the discrete free-boundary force does not fall along Newton"
            raise RuntimeError(message)
    if point["force_norm"] >= tolerance:
        message = "Newton on the discrete free-boundary force did not converge"
        raise RuntimeError(message)
    return point


def stepped(
    problem: FreeBoundaryProblem,
    point: dict[str, Any],
    move: np.ndarray,
    *,
    nested: bool,
) -> dict[str, Any]:
    """Advance controls by ``move`` in units of ``scales`` and carry the full VMEC state
    along its restoring move and exact control sensitivity."""
    next_state = point["state"] + point["restore"] + point["sensitivity"] @ move
    next_controls = point["controls"] + problem.scales * move
    if nested:
        return converge(problem, next_state, next_controls)
    return problem.linearize(next_state, next_controls)


def optimize(
    problem: FreeBoundaryProblem,
    point: dict[str, Any],
    *,
    nested: bool,
    max_steps: int = 30,
    tolerance: float = 1.0e-12,
    log=None,
) -> dict[str, Any]:
    """Levenberg-Marquardt on the external-field controls, in units of ``scales``, from
    a converged discrete free-boundary equilibrium."""
    damping, radius = 1.0e-3, MAX_MOVE
    restored = True
    slow = 0
    for step in range(1, max_steps + 1):
        if point["merit"] < tolerance:
            break
        accepted = None
        for _ in range(8):
            normal = point["reduced"].T @ point["reduced"]
            weight = np.maximum(np.diag(normal), 1.0e-4 * np.diag(normal).max())
            move = -np.linalg.solve(
                normal + damping * np.diag(weight),
                point["reduced"].T @ point["balanced"],
            )
            bdy_move = float(
                np.abs((point["sensitivity"] @ move)[problem.boundary]).max()
            )
            largest = max(float(np.abs(move).max()), 1.0e-300)
            move = move * min(1.0, radius / max(bdy_move, 1.0e-300), 1.0 / largest)
            after = point["balanced"] + point["reduced"] @ move
            predicted = point["merit"] - float(after @ after)
            if predicted < 1.0e-6 * point["merit"]:
                break
            gain = 0.0
            try:
                trial = stepped(problem, point, move, nested=nested)
                if trial["restorable"]:
                    gain = (point["merit"] - trial["merit"]) / predicted
            except (ValueError, RuntimeError):
                pass
            if gain > 1.0e-3:
                accepted = trial
                if gain > 0.5:
                    damping = max(damping / 3.0, 1.0e-9)
                    radius = min(2.0 * radius, MAX_MOVE)
                elif gain < 0.25:
                    damping *= 2.0
                break
            if not restored:
                restored = True
                try:
                    point = stepped(problem, point, np.zeros(move.size), nested=False)
                    continue
                except (ValueError, RuntimeError):
                    pass
            damping *= 4.0
            radius *= 0.5
        if accepted is None:
            break
        restored = nested
        drop = (point["merit"] - accepted["merit"]) / max(point["merit"], 1.0e-300)
        point = accepted
        if log is not None:
            named = "".join(
                f" {name} {value:.5g}"
                for name, value in problem.parts(point["residuals"]).items()
            )
            log(
                f"step {step:2d} merit {point['merit']:.4e}{named} force"
                f" {point['force_norm']:.1e} linearizations {problem.linearizations}"
            )
        slow = slow + 1 if drop < 1.0e-2 else 0
        if slow == 3:
            break
    return point


def summary(problem: FreeBoundaryProblem, point: dict[str, Any]) -> str:
    """The controls, aspect ratio and mean iota of ``point``."""
    parts = problem.parts(point["residuals"])
    return (
        f"currents {np.round(point['controls'], 2).tolist()}, aspect"
        f" {parts['aspect']:.6f}, mean iota {parts['mean_iota']:.6f}"
    )


def check(problem: FreeBoundaryProblem, vmec_input, controls) -> None:
    """Print the aspect ratio and mean iota of VMEC++'s own free-boundary run at
    ``controls``."""
    magnetic_field, currents = problem.field.for_run(controls)
    wout = vmecpp.run(
        vmec_input.model_copy(update={"extcur": currents, "always_fix_m1_gauge": True}),
        magnetic_field,
        verbose=False,
        max_threads=1,
    ).wout
    print(
        f"  VMEC++'s free-boundary run: force residual"
        f" {max(wout.fsqr, wout.fsqz, wout.fsql):.1e}, aspect {wout.aspect:.6f}, mean"
        f" iota {np.mean(np.asarray(wout.iotas)[1:]):.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns", type=int, default=15)
    parser.add_argument("--aspect", type=float, default=5.5)
    parser.add_argument("--iota", type=float, default=1.15)
    args = parser.parse_args()
    vmec_input, response = cth_like(args.ns)
    currents = np.asarray(vmec_input.extcur, dtype=float)
    problem = FreeBoundaryProblem(
        vmec_input=vmec_input,
        field=CoilCurrents(response),
        scales=np.abs(currents),
        controls0=currents,
        aspect=args.aspect,
        mean_iota=args.iota,
        workers=os.cpu_count() or 1,
    )
    start = converge(problem, None, currents)
    print(f"start: {summary(problem, start)}")
    check(problem, vmec_input, currents)
    for name, nested in (("nested", True), ("joint", False)):
        problem.linearizations = 0
        assemblies = problem.assemblies
        begin = time.perf_counter()
        result = optimize(problem, start, nested=nested, log=print)
        seconds = time.perf_counter() - begin
        used = problem.linearizations
        assemblies = problem.assemblies - assemblies
        final = converge(problem, result["state"], result["controls"])
        print(
            f"{name}: {used} linearizations, {assemblies} force Jacobians,"
            f" {seconds:.1f} s, on its converged free boundary"
            f" {summary(problem, final)}"
        )
        check(problem, vmec_input, final["controls"])


if __name__ == "__main__":
    main()
