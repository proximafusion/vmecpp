# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Quasi-axisymmetry from a rotating ellipse by SIMSOPT, nested VMEC and vmecpp.joint.

The aspect ratio and the mean iota are held as constraints in nested and joint and as
quadratic targets in SIMSOPT's LeastSquaresProblem. A cold converged run read by SIMSOPT
checks each final boundary.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np
import scipy.optimize
from simsopt._core.util import ObjectiveFailure, finite_difference_steps
from simsopt.mhd import Vmec
from simsopt.mhd.vmec_diagnostics import QuasisymmetryRatioResidual
from simsopt.objectives import LeastSquaresProblem

import vmecpp
from vmecpp.joint import (
    NESTED_TOLERANCE,
    STAGE_DROP,
    QuasisymmetryProblem,
    converged_input,
    optimize,
)
from vmecpp.simsopt_compat import Vmec as SimsoptVmec

jax.config.update("jax_enable_x64", True)

CTH_LIKE = Path(__file__).parent / "data" / "cth_like_fixed_bdy.json"

SIMSOPT_STAGE_EVALUATIONS = 25
"""Largest number of base evaluations of one SIMSOPT stage."""

_SIMSOPT_ABS_STEP = 1.0e-7
"""Absolute finite-difference step for SIMSOPT boundary modes."""

_SIMSOPT_REL_STEP = 1.0e-5
"""Relative finite-difference step for SIMSOPT boundary modes."""

_SIMSOPT_FAILURE_RESIDUAL = 1.0e6
"""Residual returned to SciPy when a trial equilibrium fails to converge."""

_WORKER_STATE: list[Any] = []


class _CountingVmec(SimsoptVmec):
    """SIMSOPT VMEC++ wrapper that counts force evaluations and VMEC runs."""

    def __init__(self, filename: str, **kwargs: Any) -> None:
        super().__init__(filename, **kwargs)
        self.force_evaluations = 0
        self.solves = 0
        self.failed_solves = 0

    def run(
        self,
        restart_from: vmecpp.VmecOutput | None = None,
        max_threads: int | None = 1,
    ) -> None:
        if not self.need_to_run_code:
            return
        try:
            super().run(restart_from=restart_from, max_threads=max_threads)
            self.solves += 1
            if self.wout is not None:
                self.force_evaluations += int(self.wout.itfsq)
        except ObjectiveFailure:
            self.failed_solves += 1
            raise


def _configure_simsopt_stage(
    vmec_obj: _CountingVmec,
    rbc: np.ndarray,
    zbs: np.ndarray,
    max_mode: int,
) -> None:
    mpol, ncols = rbc.shape
    for m in range(mpol):
        for n in range(ncols):
            vmec_obj.boundary.rc[m, n] = rbc[m, n]
            vmec_obj.boundary.zs[m, n] = zbs[m, n]
    vmec_obj.boundary.local_full_x = vmec_obj.boundary.get_dofs()
    surface = vmec_obj.boundary
    surface.fix_all()
    surface.fixed_range(
        mmin=0, mmax=max_mode, nmin=-max_mode, nmax=max_mode, fixed=False
    )
    surface.fix("rc(0,0)")


def _make_simsopt_problem(
    input_path: str,
    surfaces: tuple[float, ...],
    helicity_m: int,
    helicity_n: int,
    ntheta: int,
    nphi: int,
    aspect: float,
    mean_iota: float,
) -> tuple[_CountingVmec, QuasisymmetryRatioResidual, LeastSquaresProblem]:
    vmec_obj = _CountingVmec(input_path, verbose=False, ntheta=ntheta, nphi=nphi)
    qs = QuasisymmetryRatioResidual(
        vmec_obj,
        np.asarray(surfaces),
        helicity_m=helicity_m,
        helicity_n=helicity_n,
        ntheta=ntheta,
        nphi=nphi,
    )
    tuples: Any = [
        (qs.residuals, 0.0, 1.0),
        (vmec_obj.aspect, aspect, 1.0),
        (vmec_obj.mean_iota, mean_iota, 1.0),
    ]
    least_squares_problem = LeastSquaresProblem.from_tuples(tuples)
    return vmec_obj, qs, least_squares_problem


def _init_simsopt_worker(
    input_path: str,
    surfaces: tuple[float, ...],
    helicity_m: int,
    helicity_n: int,
    ntheta: int,
    nphi: int,
    aspect: float,
    mean_iota: float,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    vmec_obj, _, least_squares_problem = _make_simsopt_problem(
        input_path,
        surfaces,
        helicity_m,
        helicity_n,
        ntheta,
        nphi,
        aspect,
        mean_iota,
    )
    _WORKER_STATE[:] = [vmec_obj, least_squares_problem, None]


def _eval_simsopt_worker(
    payload: tuple[int, int, np.ndarray, np.ndarray, np.ndarray, int],
) -> tuple[np.ndarray, int, int, int]:
    stage_index, max_mode, rbc, zbs, x, size = payload
    vmec_obj, least_squares_problem, current_stage = _WORKER_STATE
    if current_stage != stage_index:
        _configure_simsopt_stage(vmec_obj, rbc, zbs, max_mode)
        _WORKER_STATE[2] = stage_index
    before_evals = vmec_obj.force_evaluations
    before_solves = vmec_obj.solves
    before_failed = vmec_obj.failed_solves
    try:
        residuals = np.asarray(least_squares_problem.residuals(x), dtype=float)
    except Exception:
        residuals = np.full(size, _SIMSOPT_FAILURE_RESIDUAL)
    return (
        residuals,
        vmec_obj.force_evaluations - before_evals,
        vmec_obj.solves - before_solves,
        vmec_obj.failed_solves - before_failed,
    )


def rotating_ellipse(mpol: int, ntor: int, ns: int, nfp: int = 2) -> vmecpp.VmecInput:
    """A vacuum-like input with no pressure or current inside a rotating ellipse."""
    vmec_input = vmecpp.VmecInput.from_file(CTH_LIKE)
    vmec_input.nfp, vmec_input.mpol, vmec_input.ntor = nfp, mpol, ntor
    vmec_input.ntheta, vmec_input.nzeta = 0, 0
    rbc, zbs = np.zeros((mpol, 2 * ntor + 1)), np.zeros((mpol, 2 * ntor + 1))
    rbc[0, ntor] = 1.0
    rbc[1, ntor], zbs[1, ntor] = 0.16, 0.16
    rbc[1, ntor + 1], zbs[1, ntor + 1] = 0.05, -0.05
    vmec_input.rbc, vmec_input.zbs = rbc, zbs
    vmec_input.raxis_c = np.eye(1, ntor + 1)[0]
    vmec_input.zaxis_s = np.zeros(ntor + 1)
    vmec_input.ncurr, vmec_input.curtor = 1, 0.0
    vmec_input.pres_scale, vmec_input.phiedge = 0.0, 0.08
    vmec_input.pmass_type = "power_series"
    vmec_input.am, vmec_input.ac, vmec_input.ai = (np.zeros(3) for _ in range(3))
    vmec_input.ns_array = np.asarray([ns])
    vmec_input.ftol_array = np.asarray([1.0e-11])
    vmec_input.niter_array = np.asarray([30000])
    vmec_input.always_fix_m1_gauge = True
    vmec_input.return_outputs_even_if_not_converged = True
    return vmec_input


def in_processes(run_fn, cases, processes: int) -> None:
    """Print the lines that ``run_fn`` returns for each case in order.

    Up to ``processes`` cases run concurrently in separate processes.
    """
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(processes, mp_context=context) as pool:
        for lines in [pool.submit(run_fn, *case) for case in cases]:
            print("\n".join(lines.result()), flush=True)


def check(problem: QuasisymmetryProblem, boundary: np.ndarray) -> str:
    """The QS error, aspect ratio, mean iota and constraint misses of a cold run."""
    wout = vmecpp.run(
        converged_input(problem, boundary, pin_gauge=True),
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
    mean_iota = float(np.mean(np.asarray(wout.iotas)[1:]))
    force_residual = max(float(wout.fsqr), float(wout.fsqz), float(wout.fsql))
    return (
        f"  converged run on {wout.ns} surfaces: force residual"
        f" {force_residual:.1e}, QS {quasisymmetry:.3e},"
        f" aspect {wout.aspect:.6f} ({wout.aspect - problem.aspect:+.1e}),"
        f" mean iota {mean_iota:.6f} ({mean_iota - problem.mean_iota:+.1e})"
    )


def _run_simsopt_stage(
    main_vmec: _CountingVmec,
    main_problem: LeastSquaresProblem,
    pool: ProcessPoolExecutor | None,
    stage_index: int,
    max_mode: int,
    max_nfev: int,
) -> tuple[Any, float, int, int, int]:
    main_vmec.set_indata()
    assert main_vmec.indata is not None
    rbc = np.array(main_vmec.indata.rbc, copy=True)
    zbs = np.array(main_vmec.indata.zbs, copy=True)
    _configure_simsopt_stage(main_vmec, rbc, zbs, max_mode)
    x0 = np.copy(main_problem.x)
    t_eval = time.perf_counter()
    f0 = np.asarray(main_problem.residuals(x0), dtype=float)
    solve_seconds = time.perf_counter() - t_eval
    if not np.all(np.isfinite(f0)):
        message = "residuals are not finite at the stage start"
        raise ValueError(message)
    size = f0.size
    last_x = [np.copy(x0)]
    last_f = [f0]
    worker_evals = 0
    worker_solves = 0
    worker_failed = 0

    def fun(x: np.ndarray) -> np.ndarray:
        nonlocal solve_seconds
        t_call = time.perf_counter()
        try:
            residuals = np.asarray(main_problem.residuals(x), dtype=float)
        except Exception:
            residuals = np.full(size, _SIMSOPT_FAILURE_RESIDUAL)
        solve_seconds += time.perf_counter() - t_call
        last_x[0] = np.copy(x)
        last_f[0] = residuals
        return residuals

    def jac(x: np.ndarray) -> np.ndarray:
        nonlocal solve_seconds, worker_evals, worker_solves, worker_failed
        base = last_f[0] if np.array_equal(x, last_x[0]) else fun(x)
        steps = cast(Any, finite_difference_steps)(
            x, abs_step=_SIMSOPT_ABS_STEP, rel_step=_SIMSOPT_REL_STEP
        )
        payloads = []
        for j in range(x.size):
            perturbed = np.copy(x)
            perturbed[j] += steps[j]
            payloads.append((stage_index, max_mode, rbc, zbs, perturbed, size))
        t_jac = time.perf_counter()
        if pool is not None:
            columns = list(pool.map(_eval_simsopt_worker, payloads))
        else:
            columns = [_eval_simsopt_worker(item) for item in payloads]
        solve_seconds += time.perf_counter() - t_jac
        jacobian = np.empty((size, x.size), dtype=float)
        for j, (fp, evals, solves, failed) in enumerate(columns):
            jacobian[:, j] = (fp - base) / steps[j]
            worker_evals += evals
            worker_solves += solves
            worker_failed += failed
        return jacobian

    result = scipy.optimize.least_squares(
        fun,
        x0,
        jac=cast(Any, jac),
        bounds=main_problem.bounds,
        ftol=STAGE_DROP,
        xtol=1.0e-5,
        gtol=1.0e-8,
        max_nfev=max_nfev,
    )
    main_problem.x = result.x
    return result, solve_seconds, worker_evals, worker_solves, worker_failed


def run_simsopt(
    problem: QuasisymmetryProblem,
    stages: tuple[int, ...],
    workers: int,
    max_nfev: int = SIMSOPT_STAGE_EVALUATIONS,
) -> tuple[np.ndarray | None, list[str]]:
    """Run SIMSOPT's finite-difference LeastSquaresProblem across mode stages."""
    lines: list[str] = []
    vmec_input = problem.vmec_input.model_copy(
        update={"ftol_array": np.asarray([NESTED_TOLERANCE])}
    )
    start = time.perf_counter()
    solve_seconds = 0.0
    worker_evals = 0
    worker_solves = 0
    worker_failed = 0
    total_steps = 0

    with tempfile.TemporaryDirectory() as folder:
        input_path = Path(folder) / "input.rotating_ellipse.json"
        vmec_input.save(input_path)
        init_args = (
            str(input_path),
            problem.surfaces,
            problem.helicity_m,
            problem.helicity_n,
            problem.ntheta,
            problem.nphi,
            problem.aspect,
            problem.mean_iota,
        )
        main_vmec, main_qs, main_problem = _make_simsopt_problem(*init_args)
        pool: ProcessPoolExecutor | None = None
        if workers > 1:
            context = multiprocessing.get_context("spawn")
            pool = ProcessPoolExecutor(
                workers,
                mp_context=context,
                initializer=_init_simsopt_worker,
                initargs=init_args,
            )
        else:
            _init_simsopt_worker(*init_args)
        try:
            for stage_index, max_mode in enumerate(stages):
                try:
                    result, stage_s, s_evals, s_solves, s_failed = _run_simsopt_stage(
                        main_vmec,
                        main_problem,
                        pool,
                        stage_index,
                        max_mode,
                        max_nfev,
                    )
                except ValueError as exc:
                    elapsed = time.perf_counter() - start
                    force_evaluations = main_vmec.force_evaluations + worker_evals
                    lines.append(
                        f"simsopt: failed at modes {max_mode} after {elapsed:.1f} s"
                        f" ({force_evaluations} force evaluations): {exc}"
                    )
                    return None, lines
                solve_seconds += stage_s
                worker_evals += s_evals
                worker_solves += s_solves
                worker_failed += s_failed
                total_steps += int(result.njev)
                lines.append(
                    f"modes {max_mode} stopped: nfev {result.nfev},"
                    f" njev {result.njev}, objective {2.0 * result.cost:.4e}"
                )
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        elapsed = time.perf_counter() - start
        force_evaluations = main_vmec.force_evaluations + worker_evals
        solves = main_vmec.solves + worker_solves
        failed = main_vmec.failed_solves + worker_failed
        main_vmec.set_indata()
        assert main_vmec.indata is not None
        boundary = np.stack(
            [np.asarray(main_vmec.indata.rbc), np.asarray(main_vmec.indata.zbs)]
        )
        aspect = main_vmec.aspect()
        mean_iota = main_vmec.mean_iota()
        qs_total = main_qs.total()
        lines.append(
            f"simsopt: {total_steps} steps, {force_evaluations} force evaluations,"
            f" {elapsed:.1f} s, of which {solves} solves ({failed} failed)"
            f" {solve_seconds:.1f} s"
        )
        lines.append(
            f"  targets: QS {qs_total:.4e}, aspect {aspect:.8f},"
            f" mean iota {mean_iota:.8f}"
        )
        return boundary, lines


def run(name: str, workers: int, args: argparse.Namespace) -> list[str]:
    """The log of the run of one method, its costs and its check."""
    vmec_input = rotating_ellipse(args.mpol, args.mpol, args.ns, args.nfp)
    vmec_input.pres_scale = args.pressure
    vmec_input.am = np.asarray([1.0, -1.0, 0.0])
    problem = QuasisymmetryProblem(
        vmec_input,
        helicity_n=args.helicity_n,
        aspect=args.aspect,
        mean_iota=args.iota,
        max_mode=max(args.stages),
        workers=workers,
        targets=args.targets,
    )
    if name == "simsopt":
        boundary, lines = run_simsopt(problem, tuple(args.stages), workers)
    else:
        lines = []
        result = optimize(
            problem,
            tuple(args.stages),
            nested=name == "nested",
            constraint_tolerance=args.constraint_tolerance,
            log=lines.append,
        )
        costs = problem.costs
        lines.append(
            f"{name}: {len(result.steps)} steps, {costs.force_evaluations} force"
            f" evaluations, {result.steps[-1].seconds:.1f} s, of which solves"
            f" {costs.solve_seconds:.1f} s and {costs.assemblies} assemblies"
            f" {costs.assembly_seconds:.1f} s"
        )
        if not args.targets:
            aspect, mean_iota = result.evaluation.constraints
            lines.append(
                f"  constraints: aspect {aspect:.8f}, mean iota {mean_iota:.8f},"
                f" {sum(stage.shift_updates for stage in result.stages)} shift updates"
            )
        boundary = result.boundary
    if boundary is not None:
        lines.append(check(problem, boundary))
        if args.save is not None:
            np.save(f"{args.save}_{name}.npy", boundary)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns", type=int, default=25)
    parser.add_argument("--mpol", type=int, default=5)
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--nfp", type=int, default=2)
    parser.add_argument("--helicity-n", type=int, default=0)
    parser.add_argument("--aspect", type=float, default=6.0)
    parser.add_argument("--iota", type=float, default=0.42)
    parser.add_argument("--pressure", type=float, default=0.0, help="on axis")
    parser.add_argument(
        "--constraint-tolerance",
        type=float,
        default=1.0e-6,
        help="relative shift move at which the constraints hold",
    )
    parser.add_argument(
        "--targets",
        action="store_true",
        help="the aspect ratio and the mean iota as residuals of unit weight",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("simsopt", "nested", "joint"),
        default=["simsopt", "nested", "joint"],
        help="methods to compare on the problem",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=2,
        help="concurrent method runs sharing the processors; 1 gives each all of them",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="prefix of the files that hold the final boundary of each method",
    )
    args = parser.parse_args()
    workers = max(1, (os.cpu_count() or 1) // args.processes)
    cases = [(method, workers, args) for method in args.methods]
    in_processes(run, cases, args.processes)


if __name__ == "__main__":
    main()
