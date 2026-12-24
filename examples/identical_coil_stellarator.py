# SPDX-FileCopyrightText: 2026-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Solve a quasi-isodynamic stellarator of 24 identical coils with VMEC++ and compare it
with W7-X."""

import dataclasses

import numpy as np
from scipy.ndimage import label
from scipy.optimize import fminbound, root_scalar
from simsopt.field import BiotSavart, Coil, Current, coils_via_symmetries
from simsopt.geo import CurveXYZFourier

import vmecpp

NFP = 3
# Every coil is one 3D shape placed by rigid rotations and translations. At the angle t
# around the loop the conductor lies at u(t) axis + v(t) (normal x axis) + w(t) normal
# in m from the centre. U_COS, U_SIN, V_COS, V_SIN, W_COS and W_SIN hold the Fourier
# coefficients of u, v and w for m = 1..8.
U_COS = (
    1.194275680,
    -0.108919787,
    -0.005433850,
    0.010850759,
    -0.040503359,
    0.005309125,
    0.004141541,
    0.015869767,
)
U_SIN = (
    -0.050446214,
    0.026363088,
    0.001791455,
    -0.035746975,
    -0.014129475,
    0.008812852,
    0.006268595,
    0.014730819,
)
V_COS = (
    0.473113878,
    0.216682244,
    -0.002451378,
    0.022738471,
    -0.062827180,
    -0.025171517,
    -0.027658259,
    0.005195746,
)
V_SIN = (
    1.373923244,
    0.131360459,
    0.014296659,
    -0.033069028,
    -0.072401458,
    -0.026231863,
    -0.012901875,
    0.003045181,
)
W_COS = (
    -0.792151432,
    -0.234289964,
    -0.140597484,
    0.081809991,
    0.020452788,
    0.053602595,
    0.005822861,
    0.006657685,
)
W_SIN = (
    -0.266109975,
    0.298853331,
    -0.013589184,
    0.030171958,
    -0.051680005,
    0.004111692,
    -0.010201729,
    0.014546924,
)
CURRENT = 1.0e6  # mean magnitude of the coil currents in A
# Currents of the 4 coils in the first half of a field period over the mean.
RATIOS = np.array([1.003412386, 1.003499054, 1.003798528, 0.989290032])
# Centres in m of the 4 coils in the first half of a field period.
CENTRES = np.array(
    [
        [4.861085852285, 0.419016600422, 0.413118042603],
        [4.421792822541, 1.538199684277, 0.621680743591],
        [3.597112005239, 2.194861663426, 0.831088788706],
        [2.456847058550, 2.898632753001, 0.083169752329],
    ]
)
# Unit normals of the same coils.
NORMALS = np.array(
    [
        [-0.347270265245, 0.546682962111, 0.761932478514],
        [-0.824420526822, 0.384183267964, 0.415612814493],
        [-0.985155523612, 0.171622596568, 0.003778709207],
        [-0.956822461209, -0.083432848025, -0.278441623320],
    ]
)
# Unit vectors in the planes of the same coils along which t = 0.
AXES = np.array(
    [
        [0.588821720859, 0.759478800832, -0.276551861558],
        [0.386006859120, 0.918705688731, -0.083537789091],
        [0.170701624657, 0.977066343453, 0.127288317728],
        [-0.168318944916, 0.940008658825, 0.296736337707],
    ]
)
PRESSURES = (8000.0, 16000.0, 24000.0)  # p_0 in Pa of the profile p_0 (1 - s)
STEPS = 96  # RK4 steps of a trace in a field period
LEVELS = 1000  # levels of B in the sum of the effective ripple


@dataclasses.dataclass(frozen=True)
class Interior:
    """The tracing of a flux surface and the resolution of the VMEC++ run of its
    interior."""

    nfp: int
    axis: tuple[float, float]  # bracket of R of the magnetic axis at \phi = 0, Z = 0
    planes: int  # planes per field period at which the surface is traced
    offset: float  # start of the traced surface outboard of the axis, in m
    mpol: int
    ntor: int

    @property
    def period(self):
        """Toroidal angle of a field period."""
        return 2.0 * np.pi / self.nfp


DESIGN = Interior(
    nfp=NFP, axis=(4.83, 4.95), planes=48, offset=0.153097, mpol=14, ntor=20
)
# W7-X in the standard configuration. Its boundary lies inside the 5/5 islands.
W7X = Interior(nfp=5, axis=(5.90, 6.00), planes=48, offset=0.22, mpol=12, ntor=12)


def coil(centre, normal, axis, current=CURRENT):
    """The coil of the common 3D shape placed by ``centre``, ``normal`` and ``axis``."""
    second = np.cross(normal, axis)
    t = 2.0 * np.pi * np.arange(64) / 64
    orders = np.arange(1, len(U_COS) + 1)
    cos_mt = np.cos(np.outer(t, orders))
    sin_mt = np.sin(np.outer(t, orders))
    u = cos_mt @ np.array(U_COS) + sin_mt @ np.array(U_SIN)
    v = cos_mt @ np.array(V_COS) + sin_mt @ np.array(V_SIN)
    w = cos_mt @ np.array(W_COS) + sin_mt @ np.array(W_SIN)
    points = centre + u[:, None] * axis + v[:, None] * second + w[:, None] * normal
    order = len(U_COS)
    harmonics = np.fft.rfft(points, axis=0) / len(t)
    curve = CurveXYZFourier(64, order)
    # c_0 and then s_j, c_j of \sin(2 \pi j t) and \cos(2 \pi j t) in each coordinate
    curve.x = np.concatenate(
        [
            [harmonics[0, k].real]
            + [
                val
                for j in range(1, order + 1)
                for val in (-2.0 * harmonics[j, k].imag, 2.0 * harmonics[j, k].real)
            ]
            for k in range(3)
        ]
    )
    return Coil(curve, Current(current))


def coils():
    """The 24 identical coils of the design."""
    # Stellarator symmetry is the half turn about the x-axis. It carries each coil of
    # the first half period into the second with its current reversed.
    flip = np.array([1.0, -1.0, -1.0])
    centres = np.concatenate([CENTRES, flip * CENTRES])
    normals = np.concatenate([NORMALS, flip * NORMALS])
    axes = np.concatenate([AXES, flip * AXES])
    currents = np.concatenate([CURRENT * RATIOS, -CURRENT * RATIOS])
    out = []
    for k in range(NFP):
        cos, sin = np.cos(2.0 * np.pi * k / NFP), np.sin(2.0 * np.pi * k / NFP)
        turn = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
        out += [
            coil(turn @ c, turn @ n, turn @ a, curr)
            for c, n, a, curr in zip(centres, normals, axes, currents, strict=True)
        ]
    return out


def w7x_coils():
    """The 50 coils of W7-X in the standard configuration."""
    try:  # SIMSOPT 1.11 and later
        from simsopt.configs import get_data  # noqa: PLC0415

        curves, currents = get_data("w7x")[:2]
    except ImportError:
        from simsopt.configs import get_w7x_data  # noqa: PLC0415

        curves, currents, _ = get_w7x_data()
    return coils_via_symmetries(curves, currents, 5, True)


class FieldLines:
    """Field lines of a field traced by RK4 in the toroidal angle."""

    def __init__(self, field, period):
        self.field, self.period = field, period

    def b(self, r, phi, z):
        """Cylindrical components of B at the points (r, phi, z)."""
        cos, sin = np.cos(phi), np.sin(phi)
        self.field.set_points(np.ascontiguousarray(np.stack([r * cos, r * sin, z], -1)))
        b = np.asarray(self.field.B())
        return b[:, 0] * cos + b[:, 1] * sin, -b[:, 0] * sin + b[:, 1] * cos, b[:, 2]

    def trace(self, r0, z0, planes, periods):
        """R and Z of the line through (r0, 0, z0) at planes planes a period for periods
        periods."""
        r, z, phi = np.atleast_1d(float(r0)), np.atleast_1d(float(z0)), 0.0
        out = [(r[0], z[0])]
        steps = STEPS // planes  # RK4 steps between two planes
        h = self.period / STEPS

        def slope(r, phi, z):
            b_r, b_phi, b_z = self.b(r, np.full_like(r, phi), z)
            return r * b_r / b_phi, r * b_z / b_phi

        for _ in range(periods * planes):
            for _ in range(steps):
                k1 = slope(r, phi, z)
                k2 = slope(r + 0.5 * h * k1[0], phi + 0.5 * h, z + 0.5 * h * k1[1])
                k3 = slope(r + 0.5 * h * k2[0], phi + 0.5 * h, z + 0.5 * h * k2[1])
                k4 = slope(r + h * k3[0], phi + h, z + h * k3[1])
                r = r + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                z = z + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                phi += h
            out.append((r[0], z[0]))
        out = np.asarray(out)
        return out[:, 0], out[:, 1]


def magnetic_axis(interior, lines):
    """R of the magnetic axis at \\phi = 0, Z = 0, its crossings of the planes of a
    period, and the rotational transform on it."""
    # Stellarator symmetry puts the axis at Z = 0 in the middle of the period.
    r_axis = root_scalar(
        lambda r: lines.trace(r, 0.0, 2, 1)[1][1],
        bracket=interior.axis,
        method="brentq",
        xtol=1e-12,
    ).root
    r, z = lines.trace(r_axis, 0.0, interior.planes, 1)
    axis = np.stack([r[: interior.planes], z[: interior.planes]], -1)
    # The lines next to the axis turn about it by 2 \pi \iota / nfp in a period: the
    # trace of the map of a period, linearized about the axis, is twice the cosine.
    d = 1.0e-4
    ends = [
        [x[-1] for x in lines.trace(r_axis + dr, dz, 1, 1)]
        for dr, dz in ((d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d))
    ]
    trace = (ends[0][0] - ends[1][0] + ends[2][1] - ends[3][1]) / (2.0 * d)
    return r_axis, axis, np.arccos(0.5 * trace) / interior.period


def flux_surface(interior, lines, r_axis, periods=120, harmonics=10):
    """R and Z of the surface traced from offset outboard of the axis on a uniform grid
    of its straight-field-line angle, its rotational transform and its misfit."""
    planes = interior.planes
    r, z = lines.trace(r_axis + interior.offset, 0.0, planes, periods)
    plane = np.arange(len(r)) % planes
    phi = np.arange(len(r)) * interior.period / planes

    def fit(iota, harmonics):
        theta = iota * phi
        coef = np.empty((2, planes, 2 * harmonics - 1))
        worst = squares = 0.0
        for k in range(planes):
            sel = plane == k
            basis = np.column_stack(
                [np.ones(sel.sum())]
                + [
                    f(m * theta[sel])
                    for m in range(1, harmonics)
                    for f in (np.cos, np.sin)
                ]
            )
            for i, target in enumerate((r[sel], z[sel])):
                coef[i, k], *_ = np.linalg.lstsq(basis, target, rcond=None)
                miss = basis @ coef[i, k] - target
                worst = max(worst, np.abs(miss).max())
                squares += miss @ miss
        return coef, worst, squares

    # The angle about the axis in the planes a period apart gives a first estimate. A
    # scan around it and two bounded searches refine it, the last with every harmonic.
    first = plane == 0
    r0, z0 = r[first], z[first]
    angle = np.unwrap(np.arctan2(z0, r0 - r_axis))
    iota0 = (angle[-1] - angle[0]) / phi[first][-1]
    box = np.unwrap(
        np.arctan2(
            (z0 - 0.5 * (z0.max() + z0.min())) / np.ptp(z0),
            (r0 - 0.5 * (r0.max() + r0.min())) / np.ptp(r0),
        )
    )
    iota_box = (box[-1] - box[0]) / phi[first][-1]
    if abs(iota0 - iota_box) >= 0.02 and fit(iota_box, 4)[1] < fit(iota0, 4)[1]:
        iota0 = iota_box
    if fit(iota0, 4)[1] > 0.015:
        p0 = phi[first]
        nfft = 1 << max(11, (len(r0) * 16 - 1).bit_length())
        win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(len(r0)) / max(len(r0) - 1, 1))
        u = (
            (r0 - r0.mean()) / max(float(r0.std()), 1.0e-12)
            + 1j * (z0 - z0.mean()) / max(float(z0.std()), 1.0e-12)
        ) * win
        sp = np.abs(np.fft.fft(u, nfft))
        ff = np.fft.fftfreq(nfft)
        sp[np.abs(ff) <= 0.005] = 0.0
        pks = np.flatnonzero((sp > np.roll(sp, 1)) & (sp >= np.roll(sp, -1)))
        pks = pks[np.abs(ff[pks]) > 0.005]
        cands = [
            float(ff[p] * 2.0 * np.pi / interior.period)
            for p in pks[np.argsort(sp[pks])[::-1][:6]]
        ]

        def err0(x):
            th = x * p0
            bas = np.column_stack(
                [np.ones_like(th)]
                + [f(m * th) for m in range(1, 4) for f in (np.cos, np.sin)]
            )
            return max(
                np.abs(bas @ np.linalg.lstsq(bas, tgt, rcond=None)[0] - tgt).max()
                for tgt in (r0, z0)
            )

        if cands:
            iota_w = abs(min(cands, key=err0))
            if fit(iota_w, 4)[1] < fit(iota0, 4)[1]:
                th = 2.0 * np.pi * np.arange(64) / 64
                bas = np.column_stack(
                    [np.ones_like(th)]
                    + [f(m * th) for m in range(1, 4) for f in (np.cos, np.sin)]
                )
                b0 = np.column_stack(
                    [np.ones_like(p0)]
                    + [
                        f(m * iota_w * p0)
                        for m in range(1, 4)
                        for f in (np.cos, np.sin)
                    ]
                )
                rr = bas @ np.linalg.lstsq(b0, r0, rcond=None)[0]
                zz = bas @ np.linalg.lstsq(b0, z0, rcond=None)[0]
                area = float(np.sum(rr * np.roll(zz, -1) - np.roll(rr, -1) * zz))
                iota0 = iota_w if area >= 0.0 else -iota_w
    scan = iota0 + np.linspace(-0.02, 0.02, 41)
    best = int(np.argmin([fit(x, 4)[1] for x in scan]))
    step = scan[1] - scan[0]
    iota = fminbound(
        lambda x: fit(x, 4)[1], scan[best] - step, scan[best] + step, xtol=1e-10, disp=0
    )
    iota = fminbound(
        lambda x: fit(x, harmonics)[2], iota - step, iota + step, xtol=1e-10, disp=0
    )
    coef, worst, _ = fit(iota, harmonics)
    theta = 2.0 * np.pi * np.arange(96) / 96
    basis = np.column_stack(
        [np.ones_like(theta)]
        + [f(m * theta) for m in range(1, harmonics) for f in (np.cos, np.sin)]
    )
    return coef[0] @ basis.T, coef[1] @ basis.T, iota, worst


def toroidal_flux(lines, rb, zb, axis, planes):
    """The toroidal flux through the cross-section of the surface in each plane."""
    flux = np.empty(len(planes))
    for k, phi in enumerate(planes):
        p1 = np.stack([rb[k], zb[k]], -1)
        p2 = np.roll(p1, -1, axis=0)
        d1, d2 = p1 - axis[k], p2 - axis[k]
        area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        area *= np.sign(area.sum())
        # B_\phi at the edge midpoints of each triangle of the fan from the axis
        mid = np.concatenate([axis[k] + 0.5 * d1, axis[k] + 0.5 * d2, 0.5 * (p1 + p2)])
        b_phi = lines.b(mid[:, 0], np.full(len(mid), phi), mid[:, 1])[1]
        flux[k] = np.sum(area * b_phi.reshape(3, -1).mean(axis=0))
    return flux


def fourier(values, zeta, theta, mpol, ntor, parity):
    """Coefficients [m, ntor + n] of values[plane, theta] in \\cos (parity 0) or
    \\sin (parity 1) of m \\theta - n \\zeta."""
    out = np.zeros((mpol, 2 * ntor + 1))
    basis = np.cos if parity == 0 else np.sin
    for m in range(mpol):
        for n in range(-ntor, ntor + 1):
            if m == 0 and n <= 0 and not (n == 0 and parity == 0):
                continue
            weight = (1.0 if (m == 0 and n == 0) else 2.0) / values.size
            out[m, ntor + n] = weight * np.sum(
                values * basis(m * theta[None, :] - n * zeta[:, None])
            )
    return out


def vmec_input(interior, rb, zb, axis, flux, planes):
    """The fixed-boundary input of the interior of the traced surface."""
    mpol, ntor = interior.mpol, interior.ntor
    zeta = planes * interior.nfp
    theta = 2.0 * np.pi * np.arange(rb.shape[1]) / rb.shape[1]
    return vmecpp.VmecInput(
        nfp=interior.nfp,
        lasym=False,
        mpol=mpol,
        ntor=ntor,
        nzeta=2 * ntor + 8,
        ns_array=np.array([13, 25, 51]),
        ftol_array=np.array([1e-10, 1e-12, 1e-12]),
        niter_array=np.array([30000, 60000, 100000]),
        phiedge=float(abs(flux.mean())),
        ncurr=1,
        pcurr_type="power_series",
        ac=np.array([0.0]),
        curtor=0.0,
        pmass_type="power_series",
        am=np.array([1.0, -1.0]),
        pres_scale=0.0,
        gamma=0.0,
        rbc=fourier(rb, zeta, theta, mpol, ntor, 0),
        zbs=fourier(zb, zeta, theta, mpol, ntor, 1),
        # The axis is R = \sum raxis_c \cos(n \zeta), Z = -\sum zaxis_s \sin(n \zeta).
        raxis_c=fourier(axis[:, :1], zeta, np.zeros(1), 1, ntor, 0)[0, ntor:],
        zaxis_s=fourier(axis[:, 1:], zeta, np.zeros(1), 1, ntor, 1)[0, ntor:],
    )


def interior(field, settings):
    """The traced magnetic axis and boundary, their rotational transform and the input
    of VMEC++ for the interior of the boundary."""
    lines = FieldLines(field, settings.period)
    r_axis, axis, iota_axis = magnetic_axis(settings, lines)
    planes = np.arange(settings.planes) * settings.period / settings.planes
    rb, zb, iota_surface, misfit = flux_surface(settings, lines, r_axis)
    flux = toroidal_flux(lines, rb, zb, axis, planes)
    return {
        "r_axis": r_axis,
        "axis": axis,
        "iota_axis": iota_axis,
        "planes": planes,
        "iota_surface": iota_surface,
        "misfit": misfit,
        "input": vmec_input(settings, rb, zb, axis, flux, planes),
    }


def axis_curve(wout, phi):
    """R and Z [phi, 2] of the magnetic axis of a wout at the toroidal angles phi."""
    angle = -np.asarray(wout.xn, dtype=float)[:, None] * np.asarray(phi)[None, :]
    return np.stack(
        [
            np.asarray(wout.rmnc)[:, 0] @ np.cos(angle),
            np.asarray(wout.zmns)[:, 0] @ np.sin(angle),
        ],
        -1,
    )


def effective_ripple(strength, size, drift, weight, major_radius, levels=LEVELS):
    """The effective ripple of a field line from B, |\\nabla \\psi|, the radial drift
    and ds / B at its samples."""
    # Nemov et al., Phys. Plasmas 6, 4622 (1999)
    # b = B / B_0 with B_0 the mean of B weighted by ds / B
    eta = strength * np.sum(weight) / np.sum(weight * strength)
    step_weight = 0.5 * (weight[:-1] + weight[1:])
    step_size = 0.5 * (weight[:-1] * size[:-1] + weight[1:] * size[1:])
    scale = (
        np.pi
        * major_radius**2
        / (8.0 * np.sqrt(2.0))
        * np.sum(step_weight)
        / np.sum(step_size) ** 2
    )
    change = -np.diff(eta)
    flat = np.abs(change) < 1.0e-14
    slope = 2.0 / 3.0 / np.where(flat, 1.0, change)
    # ds / B (4 / b - 1 / b') drift = first - second / b', the mean of each over a step
    first = 4.0 * weight * drift / eta
    first = 0.5 * (first[:-1] + first[1:])
    second = weight * drift
    second = 0.5 * (second[:-1] + second[1:])
    width = (eta.max() - eta.min()) / levels
    total = 0.0
    # a midpoint sum over the levels b'
    for level in eta.min() + width * (np.arange(levels) + 0.5):
        below = np.maximum(level - eta, 0.0)
        half = np.sqrt(below)
        # the mean of \sqrt{\max(b' - b, 0)} over each step
        root = np.where(flat, half[:-1], slope * np.diff(below * half))
        wet = root > 0.0
        starts = np.flatnonzero(wet[1:] & ~wet[:-1]) + 1
        stops = np.flatnonzero(~wet[1:] & wet[:-1]) + 1
        # Wells cut by an end of the line are left out.
        if wet[0]:
            stops = stops[1:]
        count = min(len(starts), len(stops))
        if count == 0:
            continue
        h = np.concatenate([[0.0], np.cumsum(root * (first - second / level))])
        i = np.concatenate([[0.0], np.cumsum(root * step_weight)])
        a, b = starts[:count], stops[:count]
        well_h, well_i = h[b] - h[a], (i[b] - i[a]) / np.sqrt(level)
        total += width * np.sum(well_h**2 / (level**2 * well_i))
    # the strongest B of the line as the reference field
    return float((scale * total * eta.max() ** 2) ** (2.0 / 3.0))


def wout_ripple(wout, js, periods=120, steps=192):
    """The effective ripple of the half-grid surface js of a wout along the field line
    from \\theta = 0, \\phi = 0."""
    period = 2.0 * np.pi / int(wout.nfp)
    m = np.asarray(wout.xm_nyq, dtype=float)
    n = np.asarray(wout.xn_nyq, dtype=float)
    b_theta_up = np.asarray(wout.bsupumnc)[:, js]
    b_phi_up = np.asarray(wout.bsupvmnc)[:, js]

    def slope(theta, phi):
        c = np.cos(m * theta - n * phi)
        return (b_theta_up @ c) / (b_phi_up @ c)

    count = periods * steps
    h = period / steps
    theta = np.zeros(count + 1)
    for k in range(count):
        phi = k * h
        k1 = slope(theta[k], phi)
        k2 = slope(theta[k] + 0.5 * h * k1, phi + 0.5 * h)
        k3 = slope(theta[k] + 0.5 * h * k2, phi + 0.5 * h)
        k4 = slope(theta[k] + h * k3, phi + h)
        theta[k + 1] = theta[k] + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    phi = h * np.arange(count + 1)
    angle = m[:, None] * theta[None] - n[:, None] * phi[None]
    cos, sin = np.cos(angle), np.sin(angle)
    bmnc = np.asarray(wout.bmnc)[:, js]
    strength = bmnc @ cos
    jacobian = np.asarray(wout.gmnc)[:, js] @ cos
    # (B \times \nabla B) \cdot \nabla s / B^2
    #     = (B_\theta \partial_\phi B - B_\phi \partial_\theta B) / (\sqrt{g} B^2)
    drift = (
        (np.asarray(wout.bsubumnc)[:, js] @ cos) * ((n * bmnc) @ sin)
        + (np.asarray(wout.bsubvmnc)[:, js] @ cos) * ((m * bmnc) @ sin)
    ) / (jacobian * strength**2)
    # |\nabla s| from R and Z on the full-grid surfaces around js
    m = np.asarray(wout.xm, dtype=float)
    n = np.asarray(wout.xn, dtype=float)
    angle = m[:, None] * theta[None] - n[:, None] * phi[None]
    cos_full, sin_full = np.cos(angle), np.sin(angle)
    rmnc = np.asarray(wout.rmnc)[:, js - 1 : js + 1].mean(axis=1)
    zmns = np.asarray(wout.zmns)[:, js - 1 : js + 1].mean(axis=1)
    r = rmnc @ cos_full
    r_theta, r_phi = -(m * rmnc) @ sin_full, (n * rmnc) @ sin_full
    z_theta, z_phi = (m * zmns) @ cos_full, -(n * zmns) @ cos_full
    size = np.sqrt(
        (r_theta**2 + z_theta**2) * (r_phi**2 + z_phi**2 + r**2)
        - (r_theta * r_phi + z_theta * z_phi) ** 2
    ) / np.abs(jacobian)
    weight = h / np.abs(b_phi_up @ cos)
    # R_0 = V / (2 \pi A) with A the mean area of the cross-sections
    return effective_ripple(strength, size, drift, weight, float(wout.Rmajor_p))


def closure(strength):
    """Share of the range of B[\\theta, \\phi] whose contours close poloidally."""
    b = np.asarray(strength, dtype=float)
    lo, hi = float(b.min()), float(b.max())
    span = hi - lo
    if span == 0.0:
        return 0.0
    valley, ridge = float(b.min(axis=1).max()), float(b.max(axis=1).min())
    if ridge <= valley:
        return 0.0
    n0, n1 = b.shape
    tiled = np.tile(b, (2, 3))

    def poloidal(mask):
        components, _ = label(mask)
        top = components[0, n1 : 2 * n1]
        return bool(np.any((top > 0) & (top == components[n0, n1 : 2 * n1])))

    eps = 1.0e-12 * span
    if not (poloidal(tiled <= ridge - eps) and poloidal(tiled >= valley + eps)):
        return 0.0
    if not poloidal(tiled <= valley + eps):
        a, c = valley, ridge
        for _ in range(44):
            mid = 0.5 * (a + c)
            if poloidal(tiled <= mid):
                c = mid
            else:
                a = mid
        valley = 0.5 * (a + c)
    if not poloidal(tiled >= ridge - eps):
        a, c = valley, ridge
        if not poloidal(tiled >= a + eps):
            return 0.0
        for _ in range(44):
            mid = 0.5 * (a + c)
            if poloidal(tiled >= mid):
                a = mid
            else:
                c = mid
        ridge = 0.5 * (a + c)
    return float(max(0.0, (ridge - valley) / span))


def wout_closure(wout, js, angles=128):
    """:func:`closure` of the half-grid surface js of a wout."""
    theta = 2.0 * np.pi * np.arange(angles) / angles
    phi = 2.0 * np.pi / int(wout.nfp) * np.arange(angles) / angles
    m = np.asarray(wout.xm_nyq, dtype=float)
    n = np.asarray(wout.xn_nyq, dtype=float)
    bmnc = np.asarray(wout.bmnc)[:, js]
    # \cos(m \theta - n \phi) = \cos m\theta \cos n\phi + \sin m\theta \sin n\phi
    poloidal, toroidal = m[None, :] * theta[:, None], n[None, :] * phi[:, None]
    strength = (np.cos(poloidal) * bmnc) @ np.cos(toroidal).T + (
        np.sin(poloidal) * bmnc
    ) @ np.sin(toroidal).T
    return closure(strength)


def measures(wout):
    """The values of s, the effective ripple and :func:`closure` on the half-grid
    surfaces of a wout nearest s = 0.5 and 0.75 and its outermost one."""
    ns = int(wout.ns)
    surfaces = (round(0.5 * (ns - 1) + 0.5), round(0.75 * (ns - 1) + 0.5), ns - 1)
    return (
        [(js - 0.5) / (ns - 1) for js in surfaces],
        [wout_ripple(wout, js) for js in surfaces],
        [wout_closure(wout, js) for js in surfaces],
    )


def describe(s, ripple, closed):
    """:func:`measures` as text."""
    return (
        "effective ripple "
        + ", ".join(f"{100 * value:.2f}%" for value in ripple)
        + ", contours of B closing poloidally over "
        + ", ".join(f"{value:.2f}" for value in closed)
        + " of its range, at s = "
        + ", ".join(f"{value:.2f}" for value in s)
    )


def main():
    every = coils()
    field = BiotSavart(every)
    k = interior(field, DESIGN)
    print(
        f"{len(every)} coils of semi-axes {U_COS[0]:.3f} m and {V_SIN[0]:.3f} m: "
        "magnetic axis through R = "
        f"{k['r_axis']:.5f} m on the midplane of phi = 0 with iota "
        f"{k['iota_axis']:.4f} on it, boundary traced from 15.3097 cm outboard "
        f"of it with iota {abs(k['iota_surface']):.4f}, fitted within "
        f"{k['misfit']:.1e} m"
    )
    last = None
    for p0 in (0.0, *PRESSURES):
        step = k["input"].model_copy(update={"pres_scale": p0})
        if last is not None:
            # A hot restart takes one multigrid step.
            step = step.model_copy(
                update={
                    "ns_array": step.ns_array[-1:],
                    "ftol_array": np.array([1.0e-10]),
                    "niter_array": step.niter_array[-1:],
                }
            )
        last = vmecpp.run(step, max_threads=4, verbose=False, restart_from=last)
        wout = last.wout
        shift = np.hypot(*(axis_curve(wout, k["planes"]) - k["axis"]).T).max()
        iota = np.asarray(wout.iotaf)
        print(
            f"p0 = {p0:5.0f} Pa, beta {wout.betatotal:.1e}: {wout.itfsq} iterations, "
            f"magnetic axis {shift:.1e} m from the traced one, iota "
            f"{abs(iota[0]):.4f} on the axis and {abs(iota[-1]):.4f} on the boundary, "
            + describe(*measures(wout))
        )
    w7x = interior(BiotSavart(w7x_coils()), W7X)
    wout = vmecpp.run(w7x["input"], max_threads=4, verbose=False).wout
    print(
        f"W7-X, boundary traced from 22 cm outboard of its axis: {wout.itfsq} "
        "iterations, " + describe(*measures(wout))
    )


if __name__ == "__main__":
    main()
