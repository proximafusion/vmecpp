# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Radial current left in an equilibrium by a truncated lambda."""

from __future__ import annotations

import typing

import numpy as np

if typing.TYPE_CHECKING:
    from vmecpp import VmecWOut

_MAX_SURFACES = 20


def radial_current_drift(wout: VmecWOut) -> float:
    r"""Radial guiding-center drift caused by the radial current, relative to the grad-B
    drift.

    lambda solves

    .. math:: \mu_0 \sqrt{g} J^s =
              \partial_\theta B_\zeta - \partial_\zeta B_\theta = 0

    only for its own Fourier modes, while the product of the metric and the field also
    has higher ones. ``bsubumnc`` and ``bsubvmnc`` do not show them because they are
    low-pass filtered, so the field is computed here from R, Z, lambda and iota. Returns
    the ratio of the root mean squares over the volume of the radial drifts,

    .. math:: \frac{\partial_\theta B_\zeta - \partial_\zeta B_\theta}{\sqrt{g} B}
              \quad\text{and}\quad
              \frac{B_\theta \partial_\zeta B - B_\zeta \partial_\theta B}
              {\sqrt{g} B^2} .
    """
    nfp = int(wout.nfp)
    s_full = np.linspace(0.0, 1.0, int(wout.ns))
    s_half = s_full[1:] - 0.5 * s_full[1]
    # The two innermost half-grid surfaces depend on the extrapolation to the axis.
    if len(s_full) < 4:
        return 0.0
    surfaces = np.unique(
        np.linspace(3, len(s_full) - 1, _MAX_SURFACES).round().astype(int)
    )

    xm, xn = np.asarray(wout.xm), np.asarray(wout.xn)
    # Four times the largest mode number resolves the products of three factors.
    n_theta = 4 * int(xm.max()) + 8
    n_zeta = 4 * int(np.abs(xn).max()) // nfp + 8
    theta = 2.0 * np.pi * np.arange(n_theta) / n_theta
    zeta = 2.0 * np.pi * np.arange(n_zeta) / (n_zeta * nfp)
    angle = (
        xm[:, None, None] * theta[None, :, None] - xn[:, None, None] * zeta[None, None]
    )
    cos, sin = np.cos(angle), np.sin(angle)
    k_theta = np.fft.fftfreq(n_theta, 1.0 / n_theta)[:, None]
    k_zeta = nfp * np.fft.fftfreq(n_zeta, 1.0 / n_zeta)[None, :]

    def d_theta(f):
        return np.fft.ifft2(1j * k_theta * np.fft.fft2(f)).real

    def d_zeta(f):
        return np.fft.ifft2(1j * k_zeta * np.fft.fft2(f)).real

    def series(cosine, sine):
        """Value, theta derivative and zeta derivative of a Fourier series."""
        value = np.tensordot(cosine, cos, 1) + np.tensordot(sine, sin, 1)
        by_theta, by_zeta = (
            np.tensordot(sine * k, cos, 1) - np.tensordot(cosine * k, sin, 1)
            for k in (xm, -xn)
        )
        return value, by_theta, by_zeta

    zero = np.zeros((len(xm), len(s_full)))

    def table(name):
        values = getattr(wout, name, None)
        return zero if values is None else np.asarray(values)

    # Odd-m amplitudes of R and Z vary as sqrt(s) near the axis.
    odd = xm.astype(int) % 2

    def half(name, j):
        """Amplitudes on the half grid and their derivatives with respect to s."""
        outer, inner = (
            table(name)[:, i] / np.sqrt(s_full[i]) ** odd for i in (j, j - 1)
        )
        mean, slope = 0.5 * (outer + inner), (outer - inner) / s_full[1]
        root = np.sqrt(s_half[j - 1]) ** odd
        return mean * root, (slope + 0.5 * odd * mean / s_half[j - 1]) * root

    current = grad_b = 0.0
    for j in surfaces:
        (rc, rc_s), (rs, rs_s) = half("rmnc", j), half("rmns", j)
        (zc, zc_s), (zs, zs_s) = half("zmnc", j), half("zmns", j)
        r, r_t, r_z = series(rc, rs)
        _, z_t, z_z = series(zc, zs)
        r_s, z_s = series(rc_s, rs_s)[0], series(zc_s, zs_s)[0]
        _, lam_t, lam_z = series(table("lmnc")[:, j], table("lmns")[:, j])
        jacobian = r * (r_t * z_s - r_s * z_t)
        phip = float(np.asarray(wout.phips)[j])
        chip = phip * float(np.asarray(wout.iotas)[j])
        b_sup_t, b_sup_z = (
            (chip - phip * lam_z) / jacobian,
            phip * (1 + lam_t) / jacobian,
        )
        g_tz = r_t * r_z + z_t * z_z
        b_t = (r_t**2 + z_t**2) * b_sup_t + g_tz * b_sup_z
        b_z = g_tz * b_sup_t + (r**2 + r_z**2 + z_z**2) * b_sup_z
        b_squared = b_sup_t * b_t + b_sup_z * b_z
        log_b = 0.5 * np.log(b_squared)
        # (drift / (sqrt(g) B))^2 times the volume element sqrt(g)
        weight = 1.0 / (b_squared * np.abs(jacobian))
        current += np.mean(weight * (d_theta(b_z) - d_zeta(b_t)) ** 2)
        grad_b += np.mean(weight * (b_t * d_zeta(log_b) - b_z * d_theta(log_b)) ** 2)
    return float(np.sqrt(current / grad_b))
