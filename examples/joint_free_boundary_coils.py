# SPDX-FileCopyrightText: 2026-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Coil shapes and currents of a quasi-axisymmetric stellarator for quasisymmetry on its
free boundary: the coils, the boundary and the interior VMEC state move together under
VMEC++'s discrete free-boundary force equations.

The coils are those of Giuliani et al. (J. Plasma Phys. 88, 2022) that ship with
SIMSOPT. They are moved at random and optimized from there, and VMEC++'s own
free-boundary run in the Biot-Savart field of the coils checks each result. With
``--nested`` every step converges the free boundary instead.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from simsopt import configs
from simsopt.field import BiotSavart, Current, coils_via_symmetries
from simsopt.geo import QfmSurface, SurfaceRZFourier, ToroidalFlux, Volume
from simsopt.mhd import Vmec
from simsopt.mhd.vmec_diagnostics import QuasisymmetryRatioResidual

import vmecpp
from vmecpp.cpp import _vmecpp  # type: ignore[import]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_free_boundary import (  # type: ignore
    FreeBoundaryProblem,
    converge,
    optimize,
)

TUBE = 0.12  # radius of the tube around the axis that the surface starts from, in m


class CoilShapes:
    """The Biot-Savart field of coils made from base curves by the symmetries of a
    stellarator.

    The controls are the currents of the base curves, followed by the Fourier
    coefficients of each curve up to ``order``.
    """

    def __init__(self, curves, currents, nfp: int, order: int) -> None:
        self.curves = curves
        self.currents = [Current(float(value)) for value in currents]
        self.coils = coils_via_symmetries(curves, self.currents, nfp, True)
        self.biot_savart = BiotSavart(self.coils)
        self.free = [
            np.array(
                [
                    index
                    for index, name in enumerate(curve.local_dof_names)
                    if int(name[name.index("(") + 1 : -1]) <= order
                ]
            )
            for curve in curves
        ]
        self.lock = threading.Lock()
        self.applied = self.controls()

    def controls(self) -> np.ndarray:
        """The controls of the coils as they are."""
        return np.concatenate(
            [
                [float(current.get_value()) for current in self.currents],
                *[
                    curve.x[free]
                    for curve, free in zip(self.curves, self.free, strict=True)
                ],
            ]
        )

    def scales(self, controls, fraction: float, length: float) -> np.ndarray:
        """A fraction of each current of the controls and a length for every
        coefficient."""
        count = len(self.currents)
        return np.concatenate(
            [
                fraction * np.abs(controls[:count]),
                np.full(controls.size - count, length),
            ]
        )

    def _apply(self, controls: np.ndarray) -> None:
        if np.array_equal(controls, self.applied):
            return
        count = len(self.currents)
        for current, value in zip(self.currents, controls[:count], strict=True):
            current.x = np.array([value])
        offset = count
        for curve, free in zip(self.curves, self.free, strict=True):
            coefficients = curve.x.copy()
            coefficients[free] = controls[offset : offset + free.size]
            curve.x = coefficients
            offset += free.size
        self.applied = np.array(controls, dtype=float)

    def __call__(self, controls):
        """The magnetic field callable and dummy current array for ``vmecpp.run``."""
        controls = np.array(controls, dtype=float)

        def field(r, phi, z):
            r, phi, z = (np.asarray(value, dtype=float) for value in (r, phi, z))
            cosine, sine = np.cos(phi), np.sin(phi)
            points = np.stack([r * cosine, r * sine, z], axis=-1).reshape(-1, 3)
            with self.lock:
                self._apply(controls)
                self.biot_savart.set_points(np.ascontiguousarray(points))
                b = np.array(self.biot_savart.B()).reshape(*r.shape, 3)
            return (
                b[..., 0] * cosine + b[..., 1] * sine,
                -b[..., 0] * sine + b[..., 1] * cosine,
                b[..., 2],
            )

        return field, np.ones(1)

    def create_model(self, indata, ns: int, controls: np.ndarray):
        field_fn, _ = self(controls)
        return _vmecpp.VmecModel.create(indata, ns, field_fn)

    def apply_to_model(self, model, controls: np.ndarray) -> None:
        field_fn, _ = self(controls)
        model.set_magnetic_field(field_fn)

    def for_run(self, controls: np.ndarray):
        return self(controls)


def giuliani(mpol: int, ntor: int, ns: int, order: int):
    """The field of the coils of Giuliani et al.

    and a free-boundary vacuum input initialized from a flux surface of that field.
    """
    curves, currents, axis, nfp = configs.get_data("giuliani")[:4]
    field = CoilShapes(
        curves, [current.get_value() for current in currents], nfp, order
    )
    surface = SurfaceRZFourier(
        mpol=3,
        ntor=3,
        stellsym=True,
        nfp=nfp,
        quadpoints_phi=np.linspace(0.0, 1.0 / nfp, 11, endpoint=False),
        quadpoints_theta=np.linspace(0.0, 1.0, 11, endpoint=False),
    )
    surface.fit_to_curve(axis, TUBE, flip_theta=True)
    volume = Volume(surface)
    QfmSurface(
        field.biot_savart, surface, volume, volume.J()
    ).minimize_qfm_penalty_constraints_LBFGS(
        tol=1.0e-12, maxiter=100, constraint_weight=1.0e-3
    )
    vmec_input = vmecpp.VmecInput()
    vmec_input.lasym = False
    vmec_input.nfp = nfp
    vmec_input.mpol, vmec_input.ntor = mpol, ntor
    vmec_input.ntheta, vmec_input.nzeta = 0, 8 * ntor
    vmec_input.ns_array = np.array([ns])
    vmec_input.ftol_array = np.array([1.0e-12])
    vmec_input.niter_array = np.array([20000])
    vmec_input.phiedge = ToroidalFlux(surface, BiotSavart(field.coils)).J()
    vmec_input.gamma = 0.0
    vmec_input.pmass_type = "power_series"
    vmec_input.am = np.zeros(1)
    vmec_input.pres_scale = 0.0
    vmec_input.ncurr = 1
    vmec_input.pcurr_type = "power_series"
    vmec_input.ac = np.zeros(1)
    vmec_input.curtor = 0.0
    vmec_input.lfreeb = True
    vmec_input.mgrid_file = "NONE"
    vmec_input.extcur = np.ones(1)
    vmec_input.nvacskip = 6
    vmec_input.always_fix_m1_gauge = True
    vmec_input.rbc = vmecpp.VmecInput.resize_2d_coeff(surface.rc, mpol, ntor)
    vmec_input.zbs = vmecpp.VmecInput.resize_2d_coeff(surface.zs, mpol, ntor)
    vmec_input.raxis_c = np.zeros(ntor + 1)
    vmec_input.zaxis_s = np.zeros(ntor + 1)
    vmec_input.raxis_c[0] = surface.get_rc(0, 0)
    vmec_input.return_outputs_even_if_not_converged = True
    return vmec_input, field


def moved_to(problem, point, controls, stages: int) -> dict:
    """The converged free boundary at other controls, reached in stages from a converged
    point with its sensitivity as the predictor."""
    first = point["controls"]
    for stage in range(1, stages + 1):
        target = first + (controls - first) * stage / stages
        move = (target - point["controls"]) / problem.scales
        next_state = point["state"] + point["sensitivity"] @ move
        point = converge(problem, next_state, target)
    return point


def summary(problem, point) -> str:
    """The quasisymmetry error, aspect ratio and mean iota of ``point``."""
    parts = problem.parts(point["residuals"])
    return (
        f"QS {parts['quasisymmetry']:.4e}, aspect {parts['aspect']:.6f}, mean iota"
        f" {parts['mean_iota']:.6f}"
    )


def check(problem, point) -> str:
    """Quasisymmetry error by SIMSOPT, aspect ratio and mean iota of VMEC++'s own free-
    boundary run in the field of ``point['controls']``."""
    magnetic_field, currents = problem.field.for_run(point["controls"])
    wout = vmecpp.run(
        problem.vmec_input.model_copy(
            update={
                "lfreeb": True,
                "always_fix_m1_gauge": True,
                "extcur": currents,
            }
        ),
        magnetic_field,
        verbose=False,
        max_threads=1,
    ).wout
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "wout_check.nc"
        wout.save(path)
        quasisymmetry = QuasisymmetryRatioResidual(
            Vmec(str(path)),
            np.asarray(problem.surfaces),
            helicity_m=problem.helicity_m,
            helicity_n=problem.helicity_n,
        ).total()
    return (
        f"  VMEC++'s free-boundary run: force residual"
        f" {max(wout.fsqr, wout.fsqz, wout.fsql):.1e}, QS {quasisymmetry:.4e}, aspect"
        f" {wout.aspect:.6f}, mean iota {np.mean(np.asarray(wout.iotas)[1:]):.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns", type=int, default=15)
    parser.add_argument("--mpol", type=int, default=5, help="mpol and ntor")
    parser.add_argument(
        "--order", type=int, default=1, help="highest free harmonic of each coil"
    )
    parser.add_argument(
        "--shift", type=float, default=3.0, help="largest move of a coefficient, in mm"
    )
    parser.add_argument(
        "--percent", type=float, default=1.0, help="largest move of a current, in %%"
    )
    parser.add_argument(
        "--stages", type=int, default=1, help="stages in which the coils are moved"
    )
    parser.add_argument(
        "--tether", type=float, default=1.0e-3, help="weight of the moves of the coils"
    )
    parser.add_argument(
        "--nested", action="store_true", help="run the nested baseline instead"
    )
    args = parser.parse_args()
    vmec_input, field = giuliani(args.mpol, args.mpol, args.ns, args.order)
    wout = vmecpp.run(
        vmec_input.model_copy(update={"lfreeb": False}), max_threads=1, verbose=False
    ).wout
    design = field.controls()
    problem = FreeBoundaryProblem(
        vmec_input=vmec_input,
        field=field,
        scales=field.scales(design, 0.05, 5.0e-3),
        controls0=design,
        aspect=float(wout.aspect),
        mean_iota=float(np.mean(np.asarray(wout.iotas)[1:])),
        ntheta=24,
        nphi=24,
        surfaces=tuple(np.arange(1, 11) / 10.0),
        workers=os.cpu_count() or 1,
    )
    own = converge(problem, None, design)
    print(f"coils as they are: {summary(problem, own)}", flush=True)
    print(check(problem, own), flush=True)

    generator = np.random.default_rng(0)
    count = len(field.currents)
    moved = design.copy()
    moved[:count] *= 1.0 + 0.01 * args.percent * generator.uniform(-1.0, 1.0, count)
    moved[count:] += (
        1.0e-3 * args.shift * generator.uniform(-1.0, 1.0, moved.size - count)
    )
    start = moved_to(problem, own, moved, args.stages)
    print(
        f"coils moved by up to {args.shift} mm and {args.percent}%:"
        f" {summary(problem, start)}",
        flush=True,
    )
    print(check(problem, start), flush=True)

    problem.anchor, problem.tether = moved, args.tether
    start = problem.linearize(start["state"], moved)
    problem.linearizations = 0
    begin = time.perf_counter()
    result = optimize(problem, start, nested=args.nested, log=print)
    seconds = time.perf_counter() - begin
    used = problem.linearizations
    final = converge(problem, result["state"], result["controls"])
    change = np.abs(final["controls"] - moved)
    print(
        f"{'nested' if args.nested else 'joint'}: {used} linearizations,"
        f" {seconds:.1f} s, coils {change[count:].max() * 1e3:.2f} mm and"
        f" {(change[:count] / np.abs(moved[:count])).max() * 100:.2f}% from the"
        f" moved ones, on its converged free boundary {summary(problem, final)}",
        flush=True,
    )
    print(check(problem, final), flush=True)


if __name__ == "__main__":
    main()
