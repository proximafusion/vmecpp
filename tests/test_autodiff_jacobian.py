"""Jacobians through the implicit derivatives: one factorization of the transposed
interior system serves every tangent and cotangent at a solved state."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vmecpp
from vmecpp import autodiff
from vmecpp.cpp import _vmecpp  # type: ignore

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    not _vmecpp.VMECPP_ENABLE_ENZYME,
    reason="needs an Enzyme-enabled build for the exact residual transpose",
)


@pytest.fixture(scope="module")
def indata() -> vmecpp.VmecInput:
    """Solovev with one toroidal boundary mode: three-dimensional, ncurr = 0."""
    source = vmecpp.VmecInput.from_file("examples/data/solovev.json")
    mpol = source.mpol
    rbc = np.zeros((mpol, 3))
    zbs = np.zeros((mpol, 3))
    rbc[:, 1] = np.asarray(source.rbc)[:, 0]
    zbs[:, 1] = np.asarray(source.zbs)[:, 0]
    rbc[1, 2] = 0.01
    zbs[1, 2] = 0.01
    return source.model_copy(
        update={
            "ntor": 1,
            "rbc": rbc,
            "zbs": zbs,
            "raxis_c": np.asarray([4.0, 0.0]),
            "zaxis_s": np.asarray([0.0, 0.0]),
            "ns_array": np.asarray([5]),
            "ftol_array": np.asarray([1.0e-15]),
            "niter_array": np.asarray([4000]),
        }
    )


@pytest.fixture(scope="module")
def boundary(indata: vmecpp.VmecInput) -> jax.Array:
    return jnp.asarray(
        np.stack([np.asarray(indata.rbc), np.asarray(indata.zbs)]), dtype=jnp.float64
    )


@pytest.fixture
def solver(indata: vmecpp.VmecInput) -> autodiff.DifferentiableVmec:
    """A new solver for each test, whose cached forward solves no other test shares."""
    return autodiff.make_solver(indata)


@pytest.fixture
def outputs(
    solver: autodiff.DifferentiableVmec,
) -> Callable[[jax.Array], jax.Array]:
    """Scalars of the solved geometry on two interior surfaces and three spans."""

    def outputs(boundary):
        geometry = solver(boundary)
        return jnp.stack(
            [
                geometry.r_cc[2, 0, 0],
                geometry.r_cc[3, 1, 1],
                geometry.r_ss[2, 2, 1],
                geometry.z_sc[2, 1, 0],
                geometry.z_sc[3, 2, 1],
                geometry.lambda_sc[3, 1, 0],
            ]
        )

    return outputs


def test_jacobian_rows_equal_the_single_cotangent_gradients(outputs, boundary) -> None:
    jacobian = np.asarray(jax.jacrev(outputs)(boundary))
    rows = np.stack(
        [
            np.asarray(jax.grad(lambda b, k=k: outputs(b)[k])(boundary))
            for k in range(jacobian.shape[0])
        ]
    )

    assert np.abs(rows).max() > 0.0
    np.testing.assert_allclose(
        jacobian, rows, rtol=1.0e-12, atol=1.0e-14 * np.abs(rows).max()
    )


def test_profile_jacobian_rows_equal_the_single_cotangent_gradients(
    indata, solver, boundary
) -> None:
    def profile_outputs(profiles):
        geometry = solver(boundary, profiles)
        return jnp.stack(
            [
                geometry.r_cc[2, 0, 0],
                geometry.z_sc[3, 1, 1],
                geometry.lambda_sc[2, 1, 0],
                geometry.poloidal_flux[-1],
            ]
        )

    profiles = {
        "am": jnp.asarray(indata.am, dtype=jnp.float64),
        "ai": jnp.asarray(indata.ai, dtype=jnp.float64),
    }
    jacobian = jax.jacrev(profile_outputs)(profiles)
    for name, columns in jacobian.items():
        rows = np.stack(
            [
                np.asarray(
                    jax.grad(lambda p, k=k: profile_outputs(p)[k])(profiles)[name]
                )
                for k in range(columns.shape[0])
            ]
        )
        assert np.abs(rows).max() > 0.0, name
        np.testing.assert_allclose(
            np.asarray(columns), rows, rtol=1.0e-12, atol=1.0e-14 * np.abs(rows).max()
        )


def test_one_solve_and_one_factorization_serve_further_vjps(
    monkeypatch, outputs, boundary
) -> None:
    """A Jacobian, then a gradient of another objective at the same parameters."""
    calls = {"solve": 0, "assembly": 0}
    solve_model = autodiff._solve_model
    assemble = autodiff._assemble_block_tridiagonal

    def counted_solve(*args, **kwargs):
        calls["solve"] += 1
        return solve_model(*args, **kwargs)

    def counted_assembly(*args, **kwargs):
        calls["assembly"] += 1
        return assemble(*args, **kwargs)

    monkeypatch.setattr(autodiff, "_solve_model", counted_solve)
    monkeypatch.setattr(autodiff, "_assemble_block_tridiagonal", counted_assembly)

    jax.jacrev(outputs)(boundary)
    assert calls == {"solve": 1, "assembly": 1}
    jax.value_and_grad(lambda b: jnp.sum(outputs(b) ** 2))(boundary)
    assert calls == {"solve": 1, "assembly": 1}


def test_one_factorization_is_held_at_a_time(monkeypatch, outputs, boundary) -> None:
    """VJPs at two parameter points build their factorizations one after the other, and
    a solve at other parameters releases the one held."""
    factorize = autodiff._factorize

    def held() -> int:
        return sum(
            "factorization" in solve for solve in autodiff._FORWARD_SOLVES.values()
        )

    def checked_factorize(model):
        assert held() == 0
        return factorize(model)

    monkeypatch.setattr(autodiff, "_factorize", checked_factorize)
    points = jnp.stack([boundary, boundary.at[0, 1, 2].add(1.0e-3)])
    jax.vmap(jax.grad(lambda b: outputs(b)[0]))(points)
    assert held() == 1
    outputs(boundary.at[0, 1, 2].add(2.0e-3))
    assert held() == 0


def test_gradients_at_two_parameter_points_under_vmap(outputs, boundary) -> None:
    points = jnp.stack([boundary, boundary.at[0, 1, 2].add(1.0e-3)])

    def first(b):
        return outputs(b)[0]

    batched = np.asarray(jax.vmap(jax.grad(first))(points))
    for k in range(points.shape[0]):
        np.testing.assert_allclose(
            batched[k], np.asarray(jax.grad(first)(points[k])), rtol=1.0e-12, atol=0.0
        )


def test_forward_jacobian_equals_the_reverse_jacobian(outputs, boundary) -> None:
    forward = np.asarray(jax.jacfwd(outputs)(boundary))
    reverse = np.asarray(jax.jacrev(outputs)(boundary))

    assert np.abs(reverse).max() > 0.0
    np.testing.assert_allclose(
        forward, reverse, rtol=1.0e-10, atol=1.0e-12 * np.abs(reverse).max()
    )


def test_forward_jacobian_under_jit_and_linearize(outputs, boundary) -> None:
    eager = np.asarray(jax.jacfwd(outputs)(boundary))
    jitted = np.asarray(jax.jit(jax.jacfwd(outputs))(boundary))
    _, linear = jax.linearize(outputs, boundary)
    basis = jnp.eye(boundary.size).reshape(-1, *boundary.shape)
    linearized = np.moveaxis(np.asarray(jax.vmap(linear)(basis)), 0, -1)

    np.testing.assert_allclose(jitted, eager, rtol=1.0e-12, atol=0.0)
    np.testing.assert_allclose(
        linearized.reshape(eager.shape), eager, rtol=1.0e-12, atol=0.0
    )


def test_one_solve_and_one_factorization_serve_tangents_and_cotangents(
    monkeypatch, outputs, boundary
) -> None:
    calls = {"solve": 0, "assembly": 0, "tangent batches": 0}
    solve_model = autodiff._solve_model
    assemble = autodiff._assemble_block_tridiagonal
    implicit_jvps = autodiff._implicit_jvps

    def counted(name, function):
        def wrapped(*args, **kwargs):
            calls[name] += 1
            return function(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(autodiff, "_solve_model", counted("solve", solve_model))
    monkeypatch.setattr(
        autodiff, "_assemble_block_tridiagonal", counted("assembly", assemble)
    )
    monkeypatch.setattr(
        autodiff, "_implicit_jvps", counted("tangent batches", implicit_jvps)
    )

    jax.jacfwd(outputs)(boundary)
    assert calls == {"solve": 1, "assembly": 1, "tangent batches": 1}
    jax.jacrev(outputs)(boundary)
    assert calls == {"solve": 1, "assembly": 1, "tangent batches": 1}


def test_forward_profile_jacobian_equals_the_reverse_jacobian(
    indata, solver, boundary
) -> None:
    def profile_outputs(profiles):
        geometry = solver(boundary, profiles)
        return jnp.stack(
            [
                geometry.r_cc[2, 0, 0],
                geometry.z_sc[3, 1, 1],
                geometry.lambda_sc[2, 1, 0],
                geometry.poloidal_flux[-1],
            ]
        )

    profiles = {
        "am": jnp.asarray(indata.am, dtype=jnp.float64),
        "ai": jnp.asarray(indata.ai, dtype=jnp.float64),
        "phiedge": jnp.asarray(indata.phiedge, dtype=jnp.float64),
    }
    forward = jax.jacfwd(profile_outputs)(profiles)
    reverse = jax.jacrev(profile_outputs)(profiles)
    for name in profiles:
        scale = np.abs(np.asarray(reverse[name])).max()
        assert scale > 0.0, name
        np.testing.assert_allclose(
            np.asarray(forward[name]),
            np.asarray(reverse[name]),
            rtol=1.0e-10,
            atol=1.0e-12 * scale,
        )


def test_boundary_tangent_is_the_transpose_of_the_boundary_cotangent(indata) -> None:
    """``_boundary_to_state_jvp`` against the gauge pull-back and the boundary VJP,
    including the theta flip."""
    ns = int(np.asarray(indata.ns_array)[-1])
    rng = np.random.default_rng(3)
    flips = []
    for flipped in (indata, indata.model_copy(update={"zbs": -np.asarray(indata.zbs)})):
        model = _vmecpp.VmecModel.create(flipped._to_cpp_vmecindata(), ns)
        flips.append(model.have_to_flip_theta)
        gauge = autodiff._gauge_entries(model)
        boundary_dot = rng.standard_normal((2, model.mpol, 2 * model.ntor + 1))
        state_bar = rng.standard_normal(np.asarray(model.get_state()).size)
        forward = autodiff._boundary_to_state_jvp(model, boundary_dot, gauge)
        reverse = autodiff._boundary_from_state_vjp(
            model, autodiff._pull_gauge_back_to_boundary(model, state_bar, gauge)
        )
        assert gauge.size > 0
        np.testing.assert_allclose(
            forward @ state_bar, np.sum(boundary_dot * reverse), rtol=1.0e-13
        )
    assert flips == [False, True]


def test_geometry_tangent_is_the_transpose_of_the_geometry_cotangent(indata) -> None:
    ns = int(np.asarray(indata.ns_array)[-1])
    model = autodiff._solve_model(indata._to_cpp_vmecindata(), _boundary_of(indata))
    rng = np.random.default_rng(4)
    state_dot = rng.standard_normal(np.asarray(model.get_state()).size)
    coefficient_size = 12 * ns * model.mpol * (model.ntor + 1)
    coefficient_bar = rng.standard_normal(coefficient_size)
    coefficient_dot, poloidal_flux_dot = model.geometry_state_jvp(state_dot)
    state_bar = np.asarray(model.geometry_state_vjp(coefficient_bar))

    assert np.abs(poloidal_flux_dot).max() == 0.0
    np.testing.assert_allclose(
        np.asarray(coefficient_dot) @ coefficient_bar, state_dot @ state_bar, rtol=1e-13
    )


def _boundary_of(indata: vmecpp.VmecInput) -> np.ndarray:
    return np.stack([np.asarray(indata.rbc), np.asarray(indata.zbs)])
