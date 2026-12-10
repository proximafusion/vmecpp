# Boundary optimization under force balance

`vmecpp.joint` optimizes a fixed boundary and its VMEC state without converging VMEC between steps. Hessian products of the force Jacobian are exact in an Enzyme build (`vmecpp.has_exact_force_jacobian()`) and central differences of the force otherwise.

```python
import jax

from vmecpp.joint import QuasisymmetryProblem, optimize

jax.config.update("jax_enable_x64", True)

problem = QuasisymmetryProblem(vmec_input, aspect=6.0, mean_iota=0.42, max_mode=3)
result = optimize(problem, stages=(1, 2, 3))
result.evaluation.constraints, result.multipliers
```

`examples/joint_optimization.py` runs a problem by SIMSOPT's finite-difference `LeastSquaresProblem` (`simsopt`), by the implicit-derivative nested baseline (`nested`) and by `vmecpp.joint` (`joint`). A cold run read by SIMSOPT checks each final boundary, and `--methods` selects a subset of the methods.

| Problem | Options |
|---|---|
| Quasi-axisymmetry, `ns` 25 | none |
| Quasi-axisymmetry, `ns` 51 | `--ns 51 --mpol 7 --stages 1 2 3 4 5` |
| Quasi-helical symmetry | add `--nfp 4 --helicity-n 1 --aspect 8 --iota 1.2` |
| Finite pressure | add `--pressure 10000` |

## Method

Each Levenberg-Marquardt step solves

```
min |r + J_x dx + J_b db|^2 + damping |db|^2   subject to   F + H dx + F_b db = 0
```

for the state `x` and the boundary coefficients `b`, where `r` are the residuals, `F` is the force on the interior of the state and `H` is its Jacobian. Eliminating `dx`:

```
dx = dn + T db,   dn = -H^-1 F,   T = -H^-1 F_b
r_b = r + J_x dn,   J = J_x T + J_b
(J^T J + damping D) db = -J^T r_b
```

The boundary moves by `db` and the state by `dx`. `dn` is limited to 5% of the major radius `R`, in the step and in `r_b`. VMEC's descent then relaxes the state to the force tolerance, which takes no iterations when the step already meets it. A trial step on which VMEC raises is repeated without `dn`.

The merit is `|r_b|^2`. Within the limit its error is of second order in the distance from force balance. The error is estimated as `2 |r_b| |J_x dn| |dn| / R` for the whole of `dn`. A state is relaxed until this is below `error_fraction` times the larger of the predicted drop and 1% of the merit, between `NESTED_TOLERANCE` and `LOOSEST_TOLERANCE`. A trial step is refused if `|r|^2` rises by more than `abs(|r|^2 - |r_b|^2)` plus a quarter of the predicted drop, and has `H` assembled at its state at once if `|r|^2` lies below the merit by more than half the predicted drop. Otherwise its merit takes `dn` from GMRES on Hessian products at the trial state, preconditioned by the factors of the last point, until the preconditioned residual is 1% of `dn` or for at most 64 iterations, and `H` is assembled only if this merit falls. The merit on the trial state's own factors decides the step. A trial step refused on its merit tightens the force tolerance by a decade for the rest of the stage. The last stage starts from a state restored to force balance and relaxes every step to `NESTED_TOLERANCE`.

`nested=True` converges each step to `NESTED_TOLERANCE` with the merit `|r|^2`. A stage ends after three steps in a row with a drop below 1%. A step whose gain exceeds 0.5 at a damping above its value at the start of the stage does not count, and the damping then falls ten times faster.

## Test problem

Quasi-axisymmetry after Landreman and Paul (PRL 2022).

| Choice | Value |
|---|---|
| Field periods | 2 |
| Helicity | (1, 0) |
| Objective | SIMSOPT's `QuasisymmetryRatioResidual` on s = 0.1, 0.2, ..., 1.0 |
| Constraints | aspect ratio 6 and mean iota 0.42, each with its lower bound equal to its upper bound |
| Profiles | no pressure, no net current (`ncurr` 1, `curtor` 0) |
| Flux | `phiedge` 0.08 |
| Start | `rbc(0,0)` 1, `rbc(1,0)` = `zbs(1,0)` = 0.16, `rbc(1,1)` = -`zbs(1,1)` = 0.05 |
| Free modes | `rbc`, `zbs` with `m` from 0 to `max_mode` and `abs(n)` up to `max_mode`, except `m` = 0 with `n` <= 0 |
| Bounds of the coefficients | none |

The aspect ratio is VMEC's, from the boundary, and the mean iota is `(chi(1) - chi(0)) / (phi(1) - phi(0))`, the mean of `iotas` over the half grid. `lower` and `upper` replace the equalities with bounds, as `[aspect, mean_iota]` pairs, and `targets=True` takes both as residuals of unit weight against their targets, with no constraints (`--targets` in the example). The example passes a `constraint_tolerance` of 1e-6, at which the constraints end within about 1e-6 of their values.

## Other objectives

A subclass of `JointProblem` defines `residuals`, differentiable by JAX:

```python
import jax.numpy as jnp

from vmecpp.joint import JointProblem


class MeanIota(JointProblem):
    def residuals(self, solved, boundary):
        mean_iota = (solved.poloidal_flux[-1] - solved.poloidal_flux[0]) / (
            solved.toroidal_flux[-1] - solved.toroidal_flux[0]
        )
        return jnp.atleast_1d(mean_iota - 0.3)
```

## Constraints and bounds

A subclass that defines `constraints` keeps each of their values between `lower` and `upper`. `boundary_lower` and `boundary_upper` bound the boundary coefficients, as arrays of `rbc` and then `zbs` of shape `(2, mpol, 2 ntor + 1)`:

```python
class MeanIotaAbove(MeanIota):
    def constraints(self, solved, boundary):
        mean_iota = (solved.poloidal_flux[-1] - solved.poloidal_flux[0]) / (
            solved.toroidal_flux[-1] - solved.toroidal_flux[0]
        )
        return jnp.atleast_1d(mean_iota)


problem = MeanIotaAbove(vmec_input, lower=0.35, max_mode=3)
```

A constraint `c` joins the residuals as `weight (c + shift - z)`, with `z` the value within its bounds closest to `c + shift`, so it adds nothing while `c + shift` lies within them. Each step solves its least-squares problem for `db` within the bounds of the coefficients and for every `z` within the bounds of its constraint, by SciPy's bounded-variable least squares, so the linearized problem meets a bound before a step crosses it.

The shifts start at zero. Unless `weights` gives the weights, each stage starts every constraint at the weight for which it adds ten times the curvature of the residuals along its own gradient, `weight^2 a (J^T J + damping D)^-1 a^T = 10` with `a` the derivatives of the constraint, so neither the unit of a constraint nor that of the residuals matters. The stages before the last hold the constraints with their weights alone. When the last stage has stalled, each shift moves to `c + shift - z`, which is the multiplier update of the augmented Lagrangian, and the stage goes on until no shift would move by more than `constraint_tolerance`, 1e-4 by default, times the size of the bounds of its constraint. A constraint outside that tolerance takes ten times its weight at the same multiplier when the update before has not brought it to a quarter of its distance from its bounds, or when its weighted distance is smaller than the residuals, so that a step does not resolve it. The shifts move at most eight times, and not in a last stage that ends at its step limit. A stage counts as stalled by the drop of the merit relative to the merit without its shifts.

`Result.multipliers` holds `2 weight^2 shift` for each constraint, its Lagrange multiplier for `|r|^2` as of the last update: positive at an upper bound, negative at a lower one and zero between them.

## Result

`Result` holds the final boundary, its state at `NESTED_TOLERANCE` with the residuals, the values of the constraints and the force residual there, the accepted steps, one `Stage` per stage and the multipliers of the constraints.

| `Stage` field | Meaning |
|---|---|
| `stopped` | `"stalled"`: three steps below a drop of 1% that the damping did not limit. `"no_step"`: no trial step predicted a drop, or none held, also from the state relaxed to `NESTED_TOLERANCE`. `"max_steps"`: step limit. |
| `rejected_steps` | Trial steps refused for their merit or force residual |
| `failed_solves` | Trial steps on which VMEC raised |
| `tightened` | Further relaxations for the accuracy of a merit |
| `shift_updates` | Updates of the shifts of the constraints |

Residuals that are not finite at the first state raise a `ValueError`.

## Free boundary

`examples/joint_free_boundary.py` takes controls of the external field, such as coil currents, as the unknowns and pressure balance as a second constraint. The boundary moves along its normal in shape modes, and the jump `g` in total pressure across it vanishes in each mode:

```
min |r + J_x dx + J_b db|^2   subject to   F + H dx + F_b db = 0,   g + g_x dx + g_b db + g_c dc = 0
```

for the state `x`, the shape modes `b` and the controls `c` in units of their scales. The plasma side of `g` is the total pressure on the two outermost half-grid surfaces, extrapolated to the boundary as in `examples/free_boundary_root.py`, from `vmecpp.autodiff_wout`. The vacuum side is `bsqvaci` of one free-boundary iteration of VMEC++ restarted from the state, with `return_vacuum_field`. Every linearization has the state at the root of the force inside its boundary, by Newton steps from the state moved along its tangents, so `dn` is zero. Eliminating `dx` as above and `db` through the jump:

```
G = g_x T + g_b,   db = dr + S dc,   dr = -G^-1 g,   S = -G^-1 g_c
r_b = r + J dr,   (J S)^T (J S) dc = -(J S)^T r_b
```

`dr` restores pressure balance and `S` is the sensitivity of the shape to the controls. `G` takes its plasma side from JAX and its vacuum side from central differences along the state tangents, which carry the magnetic axis and with it the field of a net toroidal current. `dr` and the move along `S` are each limited to 5 mm per shape mode, and a control moves by at most its scale in one step. A trial step that leaves more than 5 mm to restore is refused, and the first refusal at a point takes `dr` alone. With `nested=True`, Newton on `g` converges the free boundary after every step. `field` maps the controls to what `vmecpp.run` takes as its magnetic field: `CoilCurrents` is a response table with its currents as the controls, and `CoilShapes` of `examples/joint_free_boundary_coils.py` is the Biot-Savart field of SIMSOPT coils with their currents and the Fourier coefficients of their curves up to an order as the controls. `tether` weights the distance of each control from `anchor`, in units of its scale, as further residuals.

```python
import numpy as np

from joint_free_boundary import (
    CoilCurrents,
    FreeBoundaryProblem,
    converge,
    optimize,
    shape_modes,
)

problem = FreeBoundaryProblem(
    fixed_boundary_input,
    aspect=5.5,
    mean_iota=1.15,
    field=CoilCurrents(response),
    scales=np.abs(currents),
    modes=shape_modes(4, 4),
)
start = converge(problem, np.zeros(len(problem.modes)), currents, None)
result = optimize(problem, start, nested=False)
```

The example runs the CTH-like case of the tests, with pressure and a net toroidal current, from the currents of its input to those of a target aspect ratio and mean iota by both methods, and prints the aspect ratio and mean iota of VMEC++'s own free-boundary run at the currents found. `surfaces` adds the quasisymmetry residuals of `QuasisymmetryProblem`. `examples/joint_free_boundary_coils.py` takes the quasi-axisymmetric coils of Giuliani et al. that ship with SIMSOPT, starts from a flux surface of their field that minimizes the quadratic flux, moves the coils at random and optimizes their currents and the coefficients of their curves up to order 1 for quasisymmetry with a tether to the moved coils, by both methods, and prints VMEC++'s own free-boundary run in the field of the coils found.

## Limitations

- One `H` takes `3 * 6 * mpol * (ntor + 1)` Hessian products, about 1000 force evaluations at `ns` 51, `mpol` 7, or 2000 with differenced products. `workers`, 1 by default, runs them and the state tangents on that many models, one per thread of the C++ core. The example runs each method with the BLAS of NumPy and SciPy on one thread, by `threadpool_limits(1, "blas")` of `threadpoolctl`. Without it, runs on 20 workers of an i9-12900H take three to five times as long, most of the difference in the assembly of `H`.
- Slow modes next to the axis persist in VMEC's descent after the force tolerance is met. At `NESTED_TOLERANCE`, `|r|^2` of the nested baseline can differ from a cold run by 10%.
- `dn` converges from states along a run. Far from force balance, such as the rotating ellipse with pressure, it does not, and VMEC's descent starts the run.
- Where `H` is nearly singular, as at a start beyond an equilibrium limit, `dn` lies far outside its limit and the merit stays close to `|r|^2` until a step moves the boundary away.
- The final merit depends on the path. Quasi-axisymmetry at `ns` 25 with `targets=True` ends near 6.4e-6 or 8.4e-6 by either method.
- `always_fix_m1_gauge` is on. Quasisymmetry from a free-gauge run depends on where the iteration froze the gauge, and differs by more than a factor of ten at low error.
- Quasisymmetry residuals are not finite on a surface where the Jacobian changes sign. The rotating ellipse reaches this on its boundary between beta 0.66% and 1.1%.
- Differenced products use a relative step of 3e-9, where truncation and roundoff balance along the soft modes. Against exact products at `ns` 51, the state tangents agree to 4e-6 and the residual derivatives to 1.5e-4.
- Stellarator symmetry only. `vmecpp.joint.optimize` takes a fixed boundary, and the free boundary is that of the examples. A multigrid input runs on the last entry of `ns_array`.
- One linearization of the free boundary takes two to three force Jacobians for the root of the force from a state moved along its tangents, and two free-boundary iterations per shape mode and per control for the vacuum side.
- The jump needs the state at the root of the force. On the CTH-like case a state that VMEC's descent leaves at a force tolerance of 1e-8 has a jump off by 1e-4.
- The shape modes need `m` below `mpol` and `abs(n)` up to `ntor`. With all of them on the coils of Giuliani et al. at `mpol` and `ntor` 6, the smallest singular value of `G` is 1.3e-2 against 69, and Newton on the jump reaches boundaries 2 mm apart from two starting surfaces.
- The root of the jump and the boundary of VMEC++'s free-boundary iteration differ by the radial discretization. On the CTH-like case at `ns` 15 the aspect ratios differ by 1e-4 and the mean iota by 4e-4.
- Newton on the jump is slow where `G` is nearly singular. On QUASR 19609 of the test data, with mean iota -0.098, the singular values of `G` span 53 to 3.3e-3, against 183 to 0.17 on the CTH-like case, the softest directions are axisymmetric shape modes, and Newton takes 82 linearizations from the QUASR boundary at `ns` 25.
- A constraint holds on the modes and surfaces of its problem and in the state of the run. A cold run converges the slow modes next to the axis that the run leaves, which moves the mean iota of the test problem at `ns` 17 by up to 6e-6.
- A step takes the constraints through their first derivatives, so its steps along a curved bound are short.
- `multipliers` is `2 weight^2 shift` as of the last update of the shifts. Where a stage has stiffened a weight, the merit is stiff along that constraint and the estimate loses accuracy: a mean-iota bound of 0.45 against a target of 0.42 ends with a multiplier 2.6 times the one that balances the gradient of the residuals at a constraint tolerance of 1e-6, by the joint method, and within 8% of it at 1e-4, while the boundary meets the conditions of a constrained minimum at both.
