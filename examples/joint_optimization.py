# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Quasi-axisymmetry from a rotating ellipse by SIMSOPT, nested VMEC and
vmecpp.joint."""

from __future__ import annotations

import argparse
import contextlib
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
_SIMSOPT_ABS_STEP = 1.0e-7
_SIMSOPT_REL_STEP = 1.0e-5
_SIMSOPT_FAILURE_RESIDUAL = 1.0e6
_WORKER: list[Any] = []


class _CountingVmec(SimsoptVmec):
    """SIMSOPT VMEC++ wrapper that counts force evaluations and VMEC runs."""

    def __init__(self, filename: str, **kwargs: Any) -> None:
        super().__init__(filename, **kwargs)
        self.counts = np.zeros(3, dtype=int)

    def run(
        self,
        restart_from: vmecpp.VmecOutput | None = None,
        max_threads: int | None = 1,
    ) -> None:
        if not self.need_to_run_code:
            return
        try:
            super().run(restart_from=restart_from, max_threads=max_threads)
            self.counts[1] += 1
            if self.wout is not None:
                self.counts[0] += int(self.wout.itfsq)
        except ObjectiveFailure:
            self.counts[2] += 1
            raise


class _SimsoptEvaluator:
    """Stage-aware evaluator of SIMSOPT's LeastSquaresProblem."""

    def __init__(self, input_path: str, kwargs: dict[str, Any]) -> None:
        self.vmec = _CountingVmec(
            input_path, verbose=False, ntheta=kwargs["ntheta"], nphi=kwargs["nphi"]
        )
        self.qs = QuasisymmetryRatioResidual(self.vmec, **kwargs["qs"])
        tuples: Any = [
            (self.qs.residuals, 0.0, 1.0),
            (self.vmec.aspect, kwargs["aspect"], 1.0),
            (self.vmec.mean_iota, kwargs["mean_iota"], 1.0),
        ]
        self.problem = LeastSquaresProblem.from_tuples(tuples)
        self.stage_index: int | None = None

    def set_stage(self, rbc: np.ndarray, zbs: np.ndarray, max_mode: int) -> None:
        mpol, ncols = rbc.shape
        self.vmec.boundary.rc[:mpol, :ncols] = rbc
        self.vmec.boundary.zs[:mpol, :ncols] = zbs
        self.vmec.boundary.local_full_x = self.vmec.boundary.get_dofs()
        self.vmec.boundary.fix_all()
        self.vmec.boundary.fixed_range(
            mmin=0, mmax=max_mode, nmin=-max_mode, nmax=max_mode, fixed=False
        )
        self.vmec.boundary.fix("rc(0,0)")

    def evaluate_delta(
        self, payload: tuple[int, int, np.ndarray, np.ndarray, np.ndarray, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        stage_index, max_mode, rbc, zbs, x, size = payload
        if self.stage_index != stage_index:
            self.set_stage(rbc, zbs, max_mode)
            self.stage_index = stage_index
        before = self.vmec.counts.copy()
        try:
            residuals = np.asarray(self.problem.residuals(x), dtype=float)
        except Exception:
            residuals = np.full(size, _SIMSOPT_FAILURE_RESIDUAL)
        return residuals, self.vmec.counts - before


def _init_worker(input_path: str, kwargs: dict[str, Any]) -> None:
    _WORKER[:] = [_SimsoptEvaluator(input_path, kwargs)]


def _init_process(input_path: str, kwargs: dict[str, Any]) -> None:
    """``_init_worker`` in a process of the pool, with BLAS on one thread."""
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    threadpool_limits(1, "blas")
    _init_worker(input_path, kwargs)


def _call_worker(payload: Any) -> tuple[np.ndarray, np.ndarray]:
    return _WORKER[0].evaluate_delta(payload)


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
    """Print the lines that ``run_fn`` returns for each case in order."""
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(processes, mp_context=ctx) as pool:
        for lines in [pool.submit(run_fn, *case) for case in cases]:
            print("\n".join(lines.result()), flush=True)


def check(problem: QuasisymmetryProblem, boundary: np.ndarray) -> str:
    """Cold converged verification run read by SIMSOPT."""
    indata = converged_input(problem, boundary, pin_gauge=True)
    wout = vmecpp.run(indata, verbose=False, max_threads=1).wout
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "wout_check.nc"
        wout.save(path)
        qs = QuasisymmetryRatioResidual(
            Vmec(str(path)),
            np.asarray(problem.surfaces),
            helicity_m=problem.helicity_m,
            helicity_n=problem.helicity_n,
        ).total()
    mean_iota = float(np.mean(np.asarray(wout.iotas)[1:]))
    fsq = max(float(wout.fsqr), float(wout.fsqz), float(wout.fsql))
    return (
        f"  converged run on {wout.ns} surfaces: force residual {fsq:.1e},"
        f" QS {qs:.3e}, aspect {wout.aspect:.6f} ({wout.aspect - problem.aspect:+.1e}),"
        f" mean iota {mean_iota:.6f} ({mean_iota - problem.mean_iota:+.1e})"
    )


def _run_simsopt_stage(
    main_eval: _SimsoptEvaluator,
    map_fn: Any,
    stage_index: int,
    max_mode: int,
    max_nfev: int,
) -> tuple[Any, float, np.ndarray]:
    main_eval.vmec.set_indata()
    assert main_eval.vmec.indata is not None
    rbc = np.array(main_eval.vmec.indata.rbc, copy=True)
    zbs = np.array(main_eval.vmec.indata.zbs, copy=True)
    main_eval.set_stage(rbc, zbs, max_mode)
    x0 = np.copy(main_eval.problem.x)
    t0 = time.perf_counter()
    f0 = np.asarray(main_eval.problem.residuals(x0), dtype=float)
    solve_seconds = time.perf_counter() - t0
    if not np.all(np.isfinite(f0)):
        message = "residuals are not finite at the stage start"
        raise ValueError(message)
    size = f0.size
    last_x, last_f = [np.copy(x0)], [f0]
    counts = np.zeros(3, dtype=int)

    def fun(x: np.ndarray) -> np.ndarray:
        nonlocal solve_seconds
        t_call = time.perf_counter()
        try:
            residuals = np.asarray(main_eval.problem.residuals(x), dtype=float)
        except Exception:
            residuals = np.full(size, _SIMSOPT_FAILURE_RESIDUAL)
        solve_seconds += time.perf_counter() - t_call
        last_x[0], last_f[0] = np.copy(x), residuals
        return residuals

    def jac(x: np.ndarray) -> np.ndarray:
        nonlocal solve_seconds
        base = last_f[0] if np.array_equal(x, last_x[0]) else fun(x)
        steps = cast(Any, finite_difference_steps)(
            x, abs_step=_SIMSOPT_ABS_STEP, rel_step=_SIMSOPT_REL_STEP
        )
        unit = np.eye(x.size) * steps[:, None]
        payloads = [
            (stage_index, max_mode, rbc, zbs, x + unit[j], size) for j in range(x.size)
        ]
        t_jac = time.perf_counter()
        cols = list(map_fn(_call_worker, payloads))
        solve_seconds += time.perf_counter() - t_jac
        counts[:] += sum((c for _, c in cols), np.zeros(3, dtype=int))
        return np.column_stack(
            [(fp - base) / steps[j] for j, (fp, _) in enumerate(cols)]
        )

    res = scipy.optimize.least_squares(
        fun,
        x0,
        jac=cast(Any, jac),
        bounds=main_eval.problem.bounds,
        ftol=STAGE_DROP,
        xtol=1.0e-5,
        gtol=1.0e-8,
        max_nfev=max_nfev,
    )
    main_eval.problem.x = res.x
    return res, solve_seconds, counts


def run_simsopt(
    problem: QuasisymmetryProblem,
    stages: tuple[int, ...],
    workers: int,
    max_nfev: int = SIMSOPT_STAGE_EVALUATIONS,
) -> tuple[np.ndarray | None, list[str]]:
    """Run SIMSOPT's finite-difference LeastSquaresProblem across mode stages."""
    lines: list[str] = []
    indata = problem.vmec_input.model_copy(
        update={"ftol_array": np.asarray([NESTED_TOLERANCE])}
    )
    kwargs: dict[str, Any] = {
        "ntheta": problem.ntheta,
        "nphi": problem.nphi,
        "aspect": problem.aspect,
        "mean_iota": problem.mean_iota,
        "qs": {
            "surfaces": np.asarray(problem.surfaces),
            "helicity_m": problem.helicity_m,
            "helicity_n": problem.helicity_n,
            "ntheta": problem.ntheta,
            "nphi": problem.nphi,
        },
    }
    start = time.perf_counter()
    solve_seconds = 0.0
    counts = np.zeros(3, dtype=int)
    total_steps = 0

    with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
        input_path = str(Path(folder) / "input.rotating_ellipse.json")
        indata.save(input_path)
        main_eval = _SimsoptEvaluator(input_path, kwargs)
        if workers > 1:
            ctx = multiprocessing.get_context("spawn")
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    workers,
                    mp_context=ctx,
                    initializer=_init_process,
                    initargs=(input_path, kwargs),
                )
            )
            map_fn: Any = pool.map
        else:
            _init_worker(input_path, kwargs)
            map_fn = map

        for stage_index, max_mode in enumerate(stages):
            try:
                res, stage_s, stage_c = _run_simsopt_stage(
                    main_eval, map_fn, stage_index, max_mode, max_nfev
                )
            except ValueError as exc:
                elapsed = time.perf_counter() - start
                evals = int(main_eval.vmec.counts[0] + counts[0])
                lines.append(
                    f"simsopt: failed at modes {max_mode} after {elapsed:.1f} s"
                    f" ({evals} force evaluations): {exc}"
                )
                return None, lines
            solve_seconds += stage_s
            counts += stage_c
            total_steps += int(res.njev)
            lines.append(
                f"modes {max_mode} stopped: nfev {res.nfev}, njev {res.njev},"
                f" objective {2.0 * res.cost:.4e}"
            )

        elapsed = time.perf_counter() - start
        evals, solves, failed = (main_eval.vmec.counts + counts).tolist()
        main_eval.vmec.set_indata()
        assert main_eval.vmec.indata is not None
        boundary = np.stack(
            [
                np.asarray(main_eval.vmec.indata.rbc),
                np.asarray(main_eval.vmec.indata.zbs),
            ]
        )
        lines.append(
            f"simsopt: {total_steps} steps, {evals} force evaluations, {elapsed:.1f} s,"
            f" of which {solves} solves ({failed} failed) {solve_seconds:.1f} s"
        )
        lines.append(
            f"  targets: QS {main_eval.qs.total():.4e}, aspect {main_eval.vmec.aspect():.8f},"
            f" mean iota {main_eval.vmec.mean_iota():.8f}"
        )
        return boundary, lines


def run(name: str, workers: int, args: argparse.Namespace) -> list[str]:
    """Run one method on the rotating-ellipse problem and verify the final boundary."""
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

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
        # BLAS on one thread leaves the processors to the workers
        with threadpool_limits(1, "blas"):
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
            shifts = sum(stage.shift_updates for stage in result.stages)
            lines.append(
                f"  constraints: aspect {aspect:.8f}, mean iota {mean_iota:.8f},"
                f" {shifts} shift updates"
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
    parser.add_argument("--constraint-tolerance", type=float, default=1.0e-6)
    parser.add_argument("--targets", action="store_true")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("simsopt", "nested", "joint"),
        default=["simsopt", "nested", "joint"],
    )
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--save", default=None)
    args = parser.parse_args()
    workers = max(1, (os.cpu_count() or 1) // args.processes)
    in_processes(run, [(m, workers, args) for m in args.methods], args.processes)


if __name__ == "__main__":
    main()
