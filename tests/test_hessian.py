# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
# <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""VmecModel.hessian_vector_product gives the augmented functional's curvature.

The Hessian-vector product is a central directional derivative of the analytic
force (the gradient of VMEC's augmented functional), computed inside VMEC++:
H v = (F(x + eps v) - F(x - eps v)) / (2 eps). It must be linear in v and agree
with an independent finite difference of the force, and it restores the state.
The exact product of an Enzyme build repeats to the last bit. Its product of a
sparse direction matches the full transform.
"""

from pathlib import Path

import numpy as np
import pytest

import vmecpp
from vmecpp.cpp import _vmecpp  # type: ignore

pytestmark = pytest.mark.skipif(
    vmecpp.has_cuda(), reason="the iteration API drives the host iteration"
)

SOLOVEV = Path(__file__).resolve().parents[1] / "examples" / "data" / "solovev.json"
CTH_LIKE = SOLOVEV.with_name("cth_like_fixed_bdy.json")


def _model(ns: int = 11):
    return _vmecpp.VmecModel.create(_vmecpp.VmecINDATA.from_file(str(SOLOVEV)), ns)


def _raw_force(model, x):
    model.set_state(np.ascontiguousarray(x))
    model.evaluate(2, 2, False)
    return np.asarray(model.get_forces(), float)


def test_hvp_matches_finite_difference():
    m = _model()
    m.evaluate(2, 2, False)
    x = np.asarray(m.get_state(), float)
    rng = np.random.default_rng(0)
    v = rng.standard_normal(x.size)
    v /= np.linalg.norm(v)

    hv = np.asarray(m.hessian_vector_product(np.ascontiguousarray(v)), float)

    eps = 1e-6
    fd = (_raw_force(m, x + eps * v) - _raw_force(m, x - eps * v)) / (2 * eps)
    assert np.linalg.norm(hv - fd) < 1e-5 * np.linalg.norm(fd)


def test_hvp_is_linear():
    m = _model()
    m.evaluate(2, 2, False)
    rng = np.random.default_rng(1)
    v = rng.standard_normal(np.asarray(m.get_state()).size)
    hv = np.asarray(m.hessian_vector_product(np.ascontiguousarray(v)), float)
    hv2 = np.asarray(m.hessian_vector_product(np.ascontiguousarray(2.0 * v)), float)
    assert np.linalg.norm(hv2 - 2.0 * hv) < 1e-9 * np.linalg.norm(hv)


def test_hvp_restores_state():
    m = _model()
    m.evaluate(2, 2, False)
    x0 = np.asarray(m.get_state(), float).copy()
    rng = np.random.default_rng(2)
    v = rng.standard_normal(x0.size)
    m.hessian_vector_product(np.ascontiguousarray(v))
    assert np.allclose(np.asarray(m.get_state(), float), x0)


@pytest.mark.skipif(
    not _vmecpp.VMECPP_ENABLE_ENZYME,
    reason="the exact product needs an Enzyme-enabled build",
)
def test_a_repeated_exact_hvp_is_bitwise_equal():
    """An exact product repeated after a product of another direction at another state
    is the same to the last bit."""
    m = _vmecpp.VmecModel.create(_vmecpp.VmecINDATA.from_file(str(CTH_LIKE)), 11)
    m.evaluate(2, 2, True)
    x = np.asarray(m.get_state(), float).copy()
    rng = np.random.default_rng(3)
    first, second = rng.standard_normal(x.size), rng.standard_normal(x.size)

    def product(state, direction):
        m.set_state(np.ascontiguousarray(state))
        m.evaluate(2, 2, True)
        return np.asarray(
            m.exact_hessian_vector_product(np.ascontiguousarray(direction)), float
        ).copy()

    before = product(x, first)
    product(x * (1.0 + 1.0e-6 * rng.standard_normal(x.size)), second)
    np.testing.assert_allclose(product(x, first), before, rtol=0.0, atol=0.0)


@pytest.mark.skipif(
    not _vmecpp.VMECPP_ENABLE_ENZYME,
    reason="the exact product needs an Enzyme-enabled build",
)
def test_an_exact_hvp_of_a_sparse_direction_matches_the_full_transform():
    """The sparse product of two modes on every third surface against a difference of
    dense products."""
    m = _vmecpp.VmecModel.create(_vmecpp.VmecINDATA.from_file(str(CTH_LIKE)), 11)
    m.evaluate(2, 2, True)
    size = np.asarray(m.get_state()).size
    sparse = np.zeros(size).reshape(-1, m.ns, m.mpol, m.ntor + 1)
    sparse[0, 1::3, 1, 1] = 1.0
    sparse[4, 2::3, 2, 0] = 0.5
    sparse = sparse.ravel()
    dense = np.random.default_rng(4).standard_normal(size)

    def product(direction):
        return np.asarray(
            m.exact_hessian_vector_product(np.ascontiguousarray(direction)), float
        ).copy()

    combined = product(sparse + dense)
    np.testing.assert_allclose(
        product(sparse),
        combined - product(dense),
        rtol=0.0,
        atol=1.0e-12 * np.abs(combined).max(),
    )
