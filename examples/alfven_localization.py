# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Shear-Alfven states along a field line, and which of them localize."""

import argparse
import functools
import itertools
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal

import vmecpp

POINTS_PER_PERIOD = 48  # grid points along the line per field period
BIN = 0.05  # width of the table's bins of omega R / v_A


def line_coefficients(wout, js, zeta, slope=None, alpha=0.0):
    """P = |grad s|^2 / B^2 and B^zeta on half-grid surface js along theta* = alpha +
    slope zeta."""
    slope = float(wout.iotas[js]) if slope is None else slope
    xm, xn = np.asarray(wout.xm, dtype=float), np.asarray(wout.xn, dtype=float)
    xm_nyq = np.asarray(wout.xm_nyq, dtype=float)
    xn_nyq = np.asarray(wout.xn_nyq, dtype=float)
    lmns = np.asarray(wout.lmns)[:, js]
    rmnc = 0.5 * (np.asarray(wout.rmnc)[:, js] + np.asarray(wout.rmnc)[:, js - 1])
    zmns = 0.5 * (np.asarray(wout.zmns)[:, js] + np.asarray(wout.zmns)[:, js - 1])
    bmnc = np.asarray(wout.bmnc)[:, js]
    bsupvmnc = np.asarray(wout.bsupvmnc)[:, js]
    gmnc = np.asarray(wout.gmnc)[:, js]
    p, b_zeta = np.empty_like(zeta), np.empty_like(zeta)
    for start in range(0, len(zeta), 16384):
        z = zeta[start : start + 16384]
        star = alpha + slope * z
        theta = star.copy()
        for _ in range(8):
            phase = np.outer(xm, theta) - np.outer(xn, z)
            residual = theta + lmns @ np.sin(phase) - star
            theta -= residual / (1.0 + (lmns * xm) @ np.cos(phase))
        phase = np.outer(xm, theta) - np.outer(xn, z)
        cos, sin = np.cos(phase), np.sin(phase)
        r = rmnc @ cos
        r_t, r_v = -(rmnc * xm) @ sin, (rmnc * xn) @ sin
        z_t, z_v = (zmns * xm) @ cos, -(zmns * xn) @ cos
        cos = np.cos(np.outer(xm_nyq, theta) - np.outer(xn_nyq, z))
        b, jacobian = bmnc @ cos, gmnc @ cos
        metric = (r_t**2 + z_t**2) * (r_v**2 + z_v**2 + r**2)
        metric -= (r_t * r_v + z_t * z_v) ** 2
        p[start : start + 16384] = metric / jacobian**2 / b**2
        b_zeta[start : start + 16384] = bsupvmnc @ cos
    return p, b_zeta


def operator(p, b_zeta, h):
    """The symmetric tridiagonal form with natural ends of (P u_tau)_tau + W^2 P u = 0.

    Here d tau = d zeta / B^zeta and W^2 = omega^2 mu0 rho.
    """
    dtau = h / np.abs(b_zeta)
    conductance = (p[:-1] + p[1:]) / (dtau[:-1] + dtau[1:])
    weight = p * dtau
    weight[1:-1] = p[1:-1] * 0.25 * (dtau[:-2] + 2.0 * dtau[1:-1] + dtau[2:])
    diagonal = np.r_[conductance, 0.0] + np.r_[0.0, conductance]
    return diagonal / weight, -conductance / np.sqrt(weight[:-1] * weight[1:])


def states(diagonal, off_diagonal, low, high):
    """W and the extent in grid points of the states with W in low..high not pinned to a
    line end."""
    values, vectors = eigh_tridiagonal(
        diagonal,
        off_diagonal,
        select="v",
        select_range=(low**2, high**2),
        lapack_driver="stebz",
    )
    n = len(diagonal)
    density = vectors**2
    extent = 1.0 / np.sum(density**2, axis=0)
    centroid = np.sum(density * np.arange(n)[:, None], axis=0) / n
    margin = 3.0 * extent / n
    pinned = (extent < n / 6.0) & ((centroid < margin) | (centroid > 1.0 - margin))
    return np.sqrt(np.maximum(values[~pinned], 0.0)), extent[~pinned]


def table(
    wout,
    js,
    periods,
    omega_max,
    slope=None,
    alpha=0.0,
    points=POINTS_PER_PERIOD,
    starmap=itertools.starmap,
):
    """The states per bin of omega R / v_A and their median extent in field periods on
    lines of the given periods and half of them, the states of each bin found through
    ``starmap``."""
    h = 2.0 * np.pi / int(wout.nfp) / points
    zeta = h * (0.5 + np.arange(points * periods))
    p, b_zeta = line_coefficients(wout, js, zeta, slope, alpha)
    half = len(p) // 2
    lines = operator(p, b_zeta, h), operator(p[:half], b_zeta[:half], h)
    unit = abs(float(wout.b0)) / float(wout.Rmajor_p)
    lows = np.arange(0.0, omega_max, BIN)
    bins = [(low * unit, (low + BIN) * unit) for low in lows]
    found = list(starmap(states, [(*line, *b) for line in lines for b in bins]))
    on_line, on_half = found[: len(bins)], found[len(bins) :]
    rows = []
    for low, long_states, half_states in zip(lows, on_line, on_half, strict=True):
        extent, extent_half = long_states[1] / points, half_states[1] / points
        if len(extent) >= 4 and len(extent_half) >= 2:
            rows.append((low, len(extent), np.median(extent), np.median(extent_half)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        default=Path(__file__).parent / "data" / "w7x.json",
    )
    parser.add_argument("--surfaces", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--periods", type=int, default=1500)
    parser.add_argument("--omega-max", type=float, default=3.2)
    parser.add_argument("--slope", type=float, help="in place of the transform")
    parser.add_argument("--alpha", type=float, default=0.0, help="field-line label")
    parser.add_argument("--points", type=int, default=POINTS_PER_PERIOD)
    args = parser.parse_args()

    wout = vmecpp.run(vmecpp.VmecInput.from_file(args.input_file), verbose=False).wout
    line = (args.periods, args.omega_max, args.slope, args.alpha, args.points)
    surfaces = [round(s * (int(wout.ns) - 1)) for s in args.surfaces]
    with (
        multiprocessing.get_context("spawn").Pool() as pool,
        ThreadPoolExecutor(len(surfaces)) as threads,
    ):
        # the bins differ in their number of states, so each is a task of its own
        starmap = functools.partial(pool.starmap, chunksize=1)
        # the surfaces share the processes, each from a thread of its own
        tables = [threads.submit(table, wout, js, *line, starmap) for js in surfaces]
        for s, js, rows in zip(args.surfaces, surfaces, tables, strict=True):
            print(f"s = {s}, iota = {float(wout.iotas[js]):.4f}")
            print(
                "  omega R / v_A, states, extent in periods on the line and on half of it"
            )
            for low, count, extent, extent_half in rows.result():
                print(
                    f"  {low:4.2f}-{low + BIN:4.2f}  {count:4d}  {extent:7.1f}  {extent_half:7.1f}"
                )


if __name__ == "__main__":
    main()
