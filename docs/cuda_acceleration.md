# CUDA Acceleration

## Overview

VMEC++ can execute the equilibrium iteration body on an NVIDIA GPU. The CUDA
path is a device-resident port of `IdealMhdModel::update` and the surrounding
time-stepping loop: the spectral state, real-space geometry, MHD and spectral
constraint forces, and radial preconditioners live in persistent device buffers
across iterations, and the per-iteration kernel chain (forward toroidal
transform, Jacobian and metric elements, MHD forces, inverse transform,
preconditioning, residuals, and Garabedian time step) executes on the GPU with
scalar residual transfers per iteration.

## Building

The CUDA path is controlled by the `VMECPP_USE_CUDA` CMake option, default off:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DVMECPP_USE_CUDA=ON
cmake --build build
```

Requirements are the CUDA toolkit (`nvcc` 12.6 or newer for C++20 compilation
against Abseil, plus cuFFT) and an NVIDIA GPU of compute capability 7.0 or
newer. `CMAKE_CUDA_ARCHITECTURES` defaults to `70;80;89`. With the option off,
the build contains no CUDA reference and requires no CUDA toolkit. With it on,
the CUDA implementation replaces the CPU iteration body at compile time, and
`vmecpp.run`, `vmecpp.run_batch`, and `vmec_standalone` use it for every
supported input. `VMECPP_HWCAPS_DISPATCH` defaults off under the CUDA build.

## Scope and Workspace Lifecycle

The CUDA build supports fixed-boundary and free-boundary,
stellarator-symmetric (`lasym = false`) configurations, both axisymmetric
(`ntor = 0`, one toroidal plane) and three-dimensional (`ntor >= 1`), on a
single radial rank (`num_threads` is set to 1). Non-stellarator-symmetric
(`lasym`) and `lforbal` inputs are rejected with `absl::UnimplementedError`.
The Python iteration API (`VmecModel`, `vmecpp.iterate`, `solve_equilibrium`,
`solve_multigrid`, `vmecpp.autodiff`) evaluates the forward model step by step
through host buffers and is unavailable in the CUDA build (`VmecModel.create`
raises). `vmecpp.has_cuda()` reports whether the installed module was built
with `VMECPP_USE_CUDA=ON`.

Each host thread owns an independent `thread_local` CUDA workspace bound to
whatever device is active on that thread (`cudaGetDevice`, or device 0 by
default; `CUDA_VISIBLE_DEVICES` selects visible devices). The workspace creates
one non-blocking CUDA stream per thread, pre-sizes radial buffers to the
largest `ns` in `ns_array` so multigrid stage transitions reuse existing device
allocations, and frees all device memory, cuFFT plans, pinned host staging, and
its stream when the thread exits or when `ReleaseCudaThreadWorkspace()` is
called. Concurrent `vmecpp.run` calls on separate threads execute without
shared mutable state.

## Correctness Contract

The CUDA path implements the CPU iteration algorithm: the `m = 1` Z force is
zeroed under the same gate (`always_fix_m1_gauge`, `fsqz < 1e-6` on the
previous iteration, or `iter2 < 2`), restarts rewind to the same backup state
(the state of the latest force evaluation under `backup_evaluated_state`), and
the convergence test, final-state evaluation, and multigrid transitions follow
the CPU solver. It reproduces the CPU iteration counts and restart schedules
across `examples/cuda_cross_validation.py`: axisymmetric and three-dimensional
boundaries, prescribed current and prescribed iota, power-series and spline
pressure, vacuum, `lbsubs`, `nfp` from 1 to 5, odd `nzeta`, missing axis
guesses, bad initial Jacobians, W7-X with mid-run restarts, 1101 radial
surfaces, large poloidal grids, and free-boundary runs across vacuum cadences
and multigrid transitions.

The toroidal transforms execute in cuFFT, whose floating-point summation order
differs from the CPU FFTs: first-iteration force residuals agree to `4e-13`
relative or better in three dimensions (`1e-11` on `cma`) and `2e-15` in two
dimensions. Across converged outputs, every `wout` field agrees with the CPU
build within ten times the spread between CPU runs on one and eight OpenMP
threads (or `1e-11` relative where that spread is smaller), apart from the
radial force-balance diagnostic `equif` (`3e-9` relative). Device reductions
accumulate in a fixed partition order, so repeated GPU runs on the same input
are bitwise identical.

## Validation

`examples/cuda_cross_validation.py` compares the CUDA build against the CPU
build of the same commit across every `wout` field, 1-thread vs 8-thread CPU
spread, hot restarts in all four CPU/GPU combinations, and leading residual
traces.

`pytest tests/` runs the test suite on a CUDA build: supported inputs solve on
the GPU against the CPU reference tolerances, while tests that exercise
`lasym`, `lforbal`, or `VmecModel` are skipped with the build's refusal reason
(`tests/conftest.py`). `tests/test_cuda_gpu.py` covers fixed- and free-boundary regressions, batched
broadcast and distinct multi-equilibrium execution, `iteration_callback` state
inspection and current prescription, hot restarts, geometry mode caps,
multi-threaded execution, and workspace memory reclamation; W7-X single and
batched cases run under `pytest -m slow`. The `.github/workflows/cuda_build.yaml`
workflow compiles the CUDA path and links the Python extension on pull requests
and merge groups.

## Batched Multi-Equilibrium Execution

`vmecpp.run_batch` (backed by `_vmecpp.run_batched_gpu` and
`vmecpp::RunBatchedGpu`) solves `N` equilibria of a shared shape (`mpol`,
`ntor`, `nfp`, `lasym = false`, and `ns_array[0]`) in a single device-resident
iteration loop. Every device kernel and batched cuFFT plan indexes configuration
slots along an outer batch dimension, amortizing kernel-launch overhead and
saturating GPU streaming multiprocessors across configurations.

In distinct mode (`distinct=True`, the default of `vmecpp.run_batch`), a
pre-initialization pass runs each configuration's first iteration with single-run
magnetic-axis recovery, stages each configuration's initial spectra, radial
profiles (`phipF`, `phipH`, `currH`, `iotaH`, `massH`), and `lamscale` to the
device, and drives each configuration with its own Garabedian damping ring,
time step, preconditioner cadence, and restart backup (`d_active_per_cfg`
freezes configurations in place as soon as they meet `ftolv`). Multigrid stage
transitions upscale every configuration's decomposed spectra on the device, and
free-boundary batches assign an independent NESTOR solver and `HandoverStorage`
to each configuration slot across a shared external coil field. Per-configuration
`OutputQuantities` are derived directly in C++ via `ComputeOutputQuantities`,
and `RunBatchedGpu` releases its multi-configuration device workspace before
returning so batch allocations do not persist after the call. In broadcast mode
(`distinct=False`), configuration zero's input is replicated across all `N`
slots and a single-element output list is returned.

## Free-Boundary Execution

The NESTOR vacuum solver executes on the host. Once the vacuum pressure term is
active, per-iteration bridges transfer only the boundary data NESTOR consumes
and produces: the decomposed spectral state, the magnetic-axis and LCFS
geometry rows, the outermost `totalPressure` and `presH` values, and the outer
`bucoH`/`bvcoH` enclosed-current values flush from the device ahead of the host
NESTOR call, and the host-computed `rBSq` edge pressure stages back to the
device where `AssembleTotalForcesCuda` applies it to the LCFS row. The
`rCon0`/`zCon0` constraint turn-off decay and the free-boundary `lcfs_force`
diagnostic execute on the device.

## Restart and State Backup

The restart controller (`RestartReason` in `FlowControl`) rewinds the spectral
position state to a backup copy and reduces the time step when the Jacobian
changes sign or the force residual stops improving. Under the CUDA build this
protocol runs on device-resident buffers: the six spectral position components
are backed up at the start of every multigrid stage and refreshed at the host
backup cadence (`k_backup_pts_x`). Under `backup_evaluated_state` (the
default), `SnapshotEvaluatedPtsXCuda` records the state of the latest force
evaluation before each time step advances the position buffers, matching
`last_evaluated_x_` on the CPU; the free-boundary soft start at vacuum
activation and the spectral-width output read from this backup as well. A
restore copies the backup back into the position buffers and zeroes the
device velocity buffers. An early bad Jacobian triggers host magnetic-axis
recomputation and calls `InvalidatePtsXCuda()` so the retry stages clean state
from the recomputed axis.

## CUDA Graphs and Specialized Kernels

Between host synchronization boundaries and cuFFT launches, `IdealMhdModel::update`
captures three pure-kernel segments on the thread-local stream after two warmup
iterations per multigrid stage and replays them via `cudaGraphLaunch`:

- **Segment 2** (`computeMetricElements` through `hybridLambdaForce`): differential
  volume, contravariant and covariant magnetic field, kinetic and magnetic
  pressure reductions (staged to `CudaToroidalState`-owned page-locked memory),
  radial force balance, and hybrid lambda force. Bypassed on `iter2 == 1` and
  invalidated whenever `InvalidateStagedCurrHCuda()` updates prescribed current.
- **Segment 3** (`effectiveConstraintForce` through `assembleTotalForces`):
  spectral constraint force, forward/inverse de-aliasing, real-space MHD forces,
  and total force assembly (keyed on vacuum-edge activation state so free-boundary
  transitions re-capture automatically).
- **Segment 4** (`applyM1Preconditioner` through `applyLambdaPreconditioner`):
  `m = 1` diagonal preconditioning, `R`/`Z` tridiagonal assembly and solve, and
  `lambda` preconditioning (keyed on `jMax`).

All captured graphs are destroyed on new `Vmec::run` entry, multigrid `Reshape`,
and thread workspace release, and graph capture is bypassed whenever a debug
`VmecCheckpoint` is requested. When `nThetaReduced` divides the 32-lane warp size
with at least two toroidal planes per warp (`nThetaReduced` in `{2, 4, 8, 16}`),
`k_scatter_main_and_con_packed` and `k_dealias_inv_packed` pack multiple toroidal
planes per warp so all 32 lanes execute; when `ns_force_local` is even,
`k_compute_mhd_forces_pair` processes adjacent radial force surfaces per block,
sharing the intermediate half-grid slab in shared memory.
