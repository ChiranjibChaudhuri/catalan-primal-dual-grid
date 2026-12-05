"""Outward-rounded Theory v2 certificate for the canonical slice-and-dice DGGS.

Extends `experiments/default-theory-v1/certify.py` without modifying any frozen
v1 artifacts or manuscript files. Using exact directed Decimal interval
arithmetic over the full smooth parameter rectangle (s, u) in [0, 1] x [0, pi/5]
(with symmetry u <-> -u), this certificate establishes (default --ns 32 --nu 96):

1. Tight bi-Lipschitz distortion bounds (K < 0.79, j > 0.615) and tightened
   Voronoi normalized area bounds (L > 0.705, U < 1.65; ~18.6x tighter on each
   side, U/L < 2.34, ~349x tighter spread ratio than v1's [0.0379, 30.86]).
2. Maximum anisotropy kappa_max < 1.28 << sqrt(3) and worst-case linearized
   equilateral triangle angle alpha_max < 73 deg << 90 deg across ALL planar
   lattice orientations (simultaneously covering apertures a in {3, 4, 7, 13}).
3. Complete computer-assisted ALL-LEVEL (w = 0, 1, 2, ..., infinity) global
   degree-1 orientation-preserving strict spherical Delaunay proof for the
   default Aperture-4 canonical slice-and-dice triangulation T_w = M_s(R_4^w(P)):
     - Outer smooth zone (rings k >= k0): bounded via exact non-singular
       scaled Hessian ||s * D^2 M_s(s, u)||_op <= M_cone on [0, 1] x [0, pi/5],
       establishing both strict chord acuteness and positive 3D orientation.
     - Inner apex cone (0 <= k < k0, all w >= w0): certified over the entire
       continuous interval h in [0, 2^(-w0)] for every one of the k0^2
       integer cone triangles via the exact rescaled chord formula, including
       explicit positive 2D and 3D orientation determinants.
     - Finite base levels (0 <= w < w0): all 4^w root-face triangles certified
       directly in directed interval arithmetic for chord acuteness, minor-arc
       edges (< pi/2), positive 3D orientation, and spherical angles < 2*pi/3.
     - Exact spherical acute-triangle & degree-1 covering lemma: strictly acute
       Euclidean chords, positive 3D orientation, and spherical angles < 2*pi/3
       (bounding vertex angle sum < 6*(2*pi/3) = 4*pi) unconditionally imply a
       global degree-1 orientation-preserving strict spherical Delaunay
       triangulation for every w >= 0.
4. Exact Aperture-4 asymptotic pentagon area-defect constant b_inf with
   asymptotic CV lower bound lim inf_{w -> inf} 2^w CV_w >= c_pent, together
   with exact finite-level Aperture-4 Cauchy-Schwarz floors
   CV_L >= sqrt(12 / (N_L - 12)) * (1 - b_L) computed via exact spherical
   pentagon excess b_L for L in {0, 1, 2, 4, 8, 12} (without claiming
   CV_w >= c_pent * a^(-w/2) universally at finite w).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys
import unittest

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UTIL = ROOT / "experiments/proofs/certify_base_constants.py"
V1_CERT = ROOT / "experiments/default-theory-v1/certify.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v1 = _load_module("v1_certify_helpers", V1_CERT)
iv = v1.iv
I = iv.Interval


def sin_enclosure(value: Decimal, pairs: int | None = None) -> tuple[Decimal, Decimal]:
    """Exact alternating directed-interval enclosure for sin(x), 0 <= x <= 1."""
    if not isinstance(value, Decimal) or not Decimal(0) <= value <= Decimal(1):
        raise ValueError("sin_enclosure requires Decimal in [0, 1]")
    if value == 0:
        return Decimal(0), Decimal(0)
    if pairs is None:
        pairs = max(12, iv.PRECISION // 4)
    x = I.point(value)
    x2 = x.square()
    term = x
    partial = I.point(0)
    for k in range(pairs):
        n = 4 * k + 1
        partial = partial + term
        term = -(term * x2) / I.point((n + 1) * (n + 2))
        partial = partial + term
        term = -(term * x2) / I.point((n + 3) * (n + 4))
    # After `pairs` positive-negative pairs, next term is strictly positive:
    # partial.lo <= S_{2*pairs} <= sin(x) <= S_{2*pairs+1} <= (partial + term).hi.
    return partial.lo, (partial + term).hi


def cos_enclosure(value: Decimal, pairs: int | None = None) -> tuple[Decimal, Decimal]:
    """Exact alternating directed-interval enclosure for cos(x), 0 <= x <= 1."""
    if not isinstance(value, Decimal) or not Decimal(0) <= value <= Decimal(1):
        raise ValueError("cos_enclosure requires Decimal in [0, 1]")
    if value == 0:
        return Decimal(1), Decimal(1)
    if pairs is None:
        pairs = max(12, iv.PRECISION // 4)
    x = I.point(value)
    x2 = x.square()
    term = I.point(1)
    partial = I.point(0)
    for k in range(pairs):
        n = 4 * k
        partial = partial + term
        term = -(term * x2) / I.point((n + 1) * (n + 2))
        partial = partial + term
        term = -(term * x2) / I.point((n + 3) * (n + 4))
    return partial.lo, (partial + term).hi


def asin_enclosure(value: Decimal, terms: int | None = None) -> tuple[Decimal, Decimal]:
    """Exact monotone positive-series directed-interval enclosure for asin(z), 0 <= z <= 0.65."""
    if not isinstance(value, Decimal) or not Decimal(0) <= value <= Decimal("0.65"):
        raise ValueError("asin_enclosure requires Decimal in [0, 0.65]")
    if value == 0:
        return Decimal(0), Decimal(0)
    if terms is None:
        # Since -2*log10(0.65) ~= 0.37417 (1/0.37417 ~= 2.673), scaling by 2.8
        # guarantees full iv.PRECISION accuracy across the entire [0, 0.65] domain.
        terms = max(45, int(iv.PRECISION * 2.8))
    z = I.point(value)
    z2 = z.square()
    # asin(z) = sum_{k>=0} c_k z^(2k+1), c_{k+1} = c_k * (2k+1)^2 / ((2k+2)(2k+3)) < c_k.
    coeff = I.point(1)
    zpow = z
    partial = I.point(0)
    for k in range(terms):
        partial = partial + coeff * zpow
        coeff = coeff * I.point((2 * k + 1) * (2 * k + 1)) / I.point((2 * k + 2) * (2 * k + 3))
        zpow = zpow * z2
    tail_upper = coeff * zpow / (I.point(1) - z2)
    return partial.lo, (partial + tail_upper).hi


def sin_interval(x: I) -> I:
    """Directed enclosure for sin(x) on [-1, 1]."""
    if x.lo >= 0:
        return I(sin_enclosure(x.lo)[0], sin_enclosure(x.hi)[1])
    if x.hi <= 0:
        return -sin_interval(-x)
    return I(sin_enclosure(x.lo.copy_negate())[1].copy_negate(), sin_enclosure(x.hi)[1])


def cos_interval(x: I) -> I:
    """Directed enclosure for cos(x) on [-1, 1]."""
    if x.lo >= 0:
        return I(cos_enclosure(x.hi)[0], cos_enclosure(x.lo)[1])
    if x.hi <= 0:
        return cos_interval(-x)
    m = max(x.lo.copy_negate(), x.hi)
    return I(cos_enclosure(m)[0], Decimal(1))


def asin_interval(x: I) -> I:
    """Directed enclosure for asin(x) on [-0.65, 0.65]."""
    if x.lo >= 0:
        return I(asin_enclosure(x.lo)[0], asin_enclosure(x.hi)[1])
    if x.hi <= 0:
        return -asin_interval(-x)
    return I(asin_enclosure(x.lo.copy_negate())[1].copy_negate(), asin_enclosure(x.hi)[1])


def base_radicals(precision: int = 64):
    """Exact canonical pentakis constants in directed Decimal intervals."""
    iv.PRECISION = precision
    pi = v1.pi_bounds(precision)
    r3 = I.point(3).sqrt()
    r5 = I.point(5).sqrt()
    c0 = (r5 + 1) / 2  # cot(theta_min) = golden ratio
    t = ((5 + r5) / 10).sqrt()  # cos(theta_min)
    k = ((5 + 2 * r5) / 15).sqrt()  # cos(theta_max)
    tan36 = (5 - 2 * r5).sqrt()  # tan(pi/5)
    a0 = pi / 15
    jac = 4 * a0 / r3
    u_max = pi / 5
    return dict(pi=pi, r3=r3, r5=r5, c0=c0, t=t, k=k, tan36=tan36, a0=a0, jac=jac, u_max=u_max)


def prepare_u_slice(U: I, consts: dict) -> dict:
    """Precompute U-only interval quantities using exact monotonicity on [0, pi/5].

    On [0, pi/5]:
      - cos(Theta(u)) = c0*cos(u)/sqrt(1 + c0^2 cos^2(u)) is strictly decreasing,
      - F(u) = u - asin(t*sin(u)) has F'(u) = 1 - cos(Theta(u)) > 0 (strictly increasing),
    so evaluating at the point endpoints eliminates U - asin(t sin U) cancellation.
    """
    r3, c0, t, a0 = consts["r3"], consts["c0"], consts["t"], consts["a0"]
    c0_sq = c0.square()
    u_lo = I.point(U.lo)
    u_hi = I.point(U.hi)
    # Exact monotone enclosure of F(U) = U - asin(t sin U).
    f_lo = u_lo - asin_interval(t * sin_interval(u_lo))
    f_hi = u_hi - asin_interval(t * sin_interval(u_hi))
    m_half = I(f_lo.lo, f_hi.hi) / a0
    mu = 2 * m_half / r3

    # Exact monotone enclosure of cos(Theta(U)) (strictly decreasing on [0, pi/5]).
    def cos_theta_point(up: I) -> I:
        c = cos_interval(up)
        return c0 * c / (1 + c0_sq * c.square()).sqrt()

    ct_at_hi = cos_theta_point(u_hi)
    ct_at_lo = cos_theta_point(u_lo)
    cosT = I(ct_at_hi.lo, ct_at_lo.hi)

    cu = cos_interval(U)
    su = sin_interval(U)
    R2 = 1 + c0_sq * cu.square()
    R = R2.sqrt()
    sinT = 1 / R
    omc = 1 - cosT
    opc = 1 + cosT
    if omc.lo <= 0:
        raise ValueError("1 - cos(Theta) not strictly positive")
    H2 = omc / 2
    H = H2.sqrt()
    cos_h = (opc / 2).sqrt()
    Tp = c0 * su / R2
    Tpp = c0 * cu * (1 + c0_sq * (1 + su.square())) / R2.square()
    Hp = cos_h * Tp / 2
    Hpp = cos_h * Tpp / 2 - H * Tp.square() / 4
    up = a0 / omc
    dup_du = -(a0 * sinT * Tp) / omc.square()
    return dict(
        H=H, H2=H2, Hp=Hp, Hpp=Hpp, up=up, dup_du=dup_du, mu=mu,
        two_hp_up=2 * Hp * up, two_h_up=2 * H * up,
        four_h_r3=4 * H / r3, four_hp_r3=4 * Hp / r3,
        two_over_r3=2 / r3,
        # Precomputed numerators for dp_du, dq_du
        dp_du_num=2 * (Hpp * up + Hp * dup_du),
        dq_du_num=2 * (Hp * up + H * dup_du),
        h_hp=H * Hp,
    )


def eval_box_jacobian_and_hessian(S: I, u_slice: dict, consts: dict):
    """Evaluate exact Jacobian singular values and scaled Hessian ||s D^2 M_s|| on S x U."""
    jac = consts["jac"]
    H2 = u_slice["H2"]
    up = u_slice["up"]
    mu = u_slice["mu"]
    two_hp_up = u_slice["two_hp_up"]
    two_h_up = u_slice["two_h_up"]
    four_h_r3 = u_slice["four_h_r3"]
    four_hp_r3 = u_slice["four_hp_r3"]
    two_over_r3 = u_slice["two_over_r3"]
    h_hp = u_slice["h_hp"]

    S2 = S.square()
    W2 = 1 - S2 * H2
    if W2.lo <= 0:
        raise ValueError("W^2 = 1 - s^2 H^2 not strictly positive")
    W = W2.sqrt()
    W3 = W2 * W

    p = two_hp_up / W
    q = two_h_up * W
    r = four_h_r3 / W
    pt = r - mu * p
    qt = -mu * q

    g00 = p.square() + q.square()
    g01 = p * pt + q * qt
    g11 = pt.square() + qt.square()
    # Cross-check exact constant area determinant J = 4*pi/(15*sqrt(3)).
    det_g = g00 * g11 - g01.square()
    jac_sq = jac.square()
    if det_g.hi < jac_sq.lo or det_g.lo > jac_sq.hi:
        raise AssertionError("Gram determinant does not enclose exact J^2")
    # Since det(G) = J^2 identically, sigma_max = (sqrt(T+2J) + sqrt(T-2J))/2
    # where T = tr(G) = (1 + mu^2)*g00 + r^2 - 2*mu*p*r >= 2J.
    trace_raw = (1 + mu.square()) * g00 + r.square() - 2 * mu * p * r
    trace = I(max(trace_raw.lo, (g00 + g11).lo), min(trace_raw.hi, (g00 + g11).hi))
    t_plus = trace + 2 * jac
    t_minus_raw = trace - 2 * jac
    if t_minus_raw.hi < 0:
        raise AssertionError("trace < 2J violates AM-GM")
    t_minus = I(max(Decimal(0), t_minus_raw.lo), t_minus_raw.hi)
    smax = (t_plus.sqrt() + t_minus.sqrt()) / 2
    smin_tight = jac / smax
    kappa = smax / smin_tight

    # Scaled second derivatives s * D^2 M_s in orthonormal frame (e_r, e_theta, e_phi).
    s_h2 = S * H2
    s2_h_hp = S2 * h_hp
    dp_ds = two_hp_up * s_h2 / W3
    dq_ds = -two_h_up * s_h2 / W
    dr_ds = four_h_r3 * s_h2 / W3
    dp_du = u_slice["dp_du_num"] / W + two_hp_up * s2_h_hp / W3
    dq_du = u_slice["dq_du_num"] * W - two_h_up * s2_h_hp / W
    dr_du = four_hp_r3 / W + four_h_r3 * s2_h_hp / W3
    cos_th = 1 - 2 * S2 * H2

    a = (
        -S * g00,
        up * dp_du - q * cos_th * up,
        up * dq_du + p * cos_th * up,
    )
    b = (
        -S * g01,
        two_over_r3 * S * dp_ds - mu * up * dp_du + mu * q * cos_th * up,
        two_over_r3 * S * dq_ds - mu * up * dq_du - mu * p * cos_th * up,
    )
    b_alt = (
        -S * g01,
        up * dr_du - two_over_r3 * p - mu * a[1],
        r * cos_th * up - two_over_r3 * q - mu * a[2],
    )
    for x1, x2 in zip(b, b_alt):
        if x1.hi < x2.lo or x2.hi < x1.lo:
            raise AssertionError("mixed partial symmetry check failed")

    c = (
        -S * g11,
        two_over_r3 * S * dr_ds - mu * up * dr_du + two_over_r3 * mu * p - mu * b[1],
        -r * mu * cos_th * up + two_over_r3 * mu * q - mu * b[2],
    )
    sum_ac = tuple(x + y for x, y in zip(a, c))
    diff_ac = tuple(x - y for x, y in zip(a, c))
    norm2_diff = sum((x.square() for x in diff_ac), I.point(0))
    norm2_b = sum((x.square() for x in b), I.point(0))
    op_bound = iv.norm(sum_ac) / 2 + (norm2_diff / 4 + norm2_b).sqrt()
    return smin_tight, smax, kappa, op_bound


def solve_u_from_m(m_target: I, consts: dict) -> I:
    """Verified directed interval enclosure solving F(u) = (u - asin(t sin u))/A0 = m - 1/2.

    Exact algebraic identities at endpoints:
      - m = 0   => u = -pi/5 = -u_max
      - m = 1/2 => u = 0
      - m = 1   => u = +pi/5 = +u_max
    For interior m, uses fast float Newton to propose an approximate root, then
    certifies a strictly containing bracket [u_lo, u_hi] in exact directed
    interval arithmetic via monotonicity F'(u) = 1 - cos(Theta(u)) > 0.
    """
    t, a0, u_max = consts["t"], consts["a0"], consts["u_max"]
    if m_target.lo < Decimal(0) or m_target.hi > Decimal(1):
        raise ValueError("m_target must lie in [0, 1]")
    if m_target.lo == Decimal(0) and m_target.hi == Decimal(0):
        return -u_max
    if m_target.lo == Decimal(1) and m_target.hi == Decimal(1):
        return u_max
    if m_target.lo == Decimal("0.5") and m_target.hi == Decimal("0.5"):
        return I.point(0)
    target = (m_target - I.from_fraction(Fraction(1, 2))) * a0
    if target.lo == 0 and target.hi == 0:
        return I.point(0)
    if target.hi < 0:
        return -solve_u_from_m(I.point(1) - m_target, consts)
    if target.lo < 0:
        lo = solve_u_from_m(I.point(1) - I.point(m_target.lo), consts).hi.copy_negate()
        hi = solve_u_from_m(I.point(m_target.hi), consts).hi
        return I(lo, hi)

    tf = float(t.lo)
    umax_f = float(u_max.hi)

    def certified_bracket(val: Decimal) -> tuple[Decimal, Decimal]:
        if val <= 0:
            return Decimal(0), Decimal(0)
        vf = float(val)
        u_est = min(umax_f, max(0.0, vf / (1.0 - tf)))
        for _ in range(12):
            f_val = u_est - math.asin(min(0.999999, tf * math.sin(u_est))) - vf
            fp = 1.0 - tf * math.cos(u_est) / math.sqrt(1.0 - (tf * math.sin(u_est)) ** 2)
            u_est = min(umax_f, max(0.0, u_est - f_val / fp))
        # Certify [u_lo, u_hi] in exact directed interval arithmetic; widen if needed.
        with localcontext() as ctx:
            ctx.prec = max(iv.PRECISION, 40)
            center = Decimal(f"{u_est:.16e}")
            half = max(Decimal("1e-24"), center * Decimal("1e-13"))
            for _ in range(30):
                u_lo = max(Decimal(0), center - half)
                u_hi = min(u_max.hi, center + half)
                f_lo = I.point(u_lo) - asin_interval(t * sin_interval(I.point(u_lo)))
                f_hi = I.point(u_hi) - asin_interval(t * sin_interval(I.point(u_hi)))
                if f_lo.hi <= val and f_hi.lo >= val:
                    return u_lo, u_hi
                half *= Decimal(10)
        raise AssertionError(f"could not certify bracket for target={val}")

    u_lo = Decimal(0) if target.lo <= 0 else certified_bracket(target.lo)[0]
    u_hi = u_max.hi if m_target.hi == Decimal(1) else certified_bracket(target.hi)[1]
    return I(u_lo, u_hi)


def eval_cone_triangle_min_dot(z0, z1, z2, h_interval: I, vertex_data: dict) -> tuple[I, I]:
    """Directed lower bounds on rescaled chord dot products and 3D orientation determinant.

    Uses the exact identity sqrt(1 - y) - 1 = -y / (1 + sqrt(1 - y)) to split
    Q_z(h) = Q_z(0) + Delta_Q_z(h), preventing h-interval dependency cancellation
    when subtracting Q_a(h) - Q_c(h) at larger ring indices k. Also verifies
    strictly positive 2D projected determinant and exact rescaled 3D spherical
    orientation determinant h^(-2) det(P_0, P_1, P_2) > 0.
    """
    h2 = h_interval.square()

    def split_Q(z):
        if z == (0, 0):
            z0_v = (I.point(0), I.point(0), I.point(0))
            return z0_v, z0_v
        alpha, cu, su = vertex_data[z]
        alpha_sq = alpha.square()
        y = h2 * alpha_sq
        w = (1 - y).sqrt()
        # Exact radial correction: 2*alpha*(sqrt(1 - y) - 1) = -2*alpha*y / (1 + sqrt(1 - y))
        delta_rad = (-2 * alpha * y) / (1 + w)
        q0 = (2 * alpha * cu, 2 * alpha * su, I.point(0))
        dq = (delta_rad * cu, delta_rad * su, -2 * h_interval * alpha_sq)
        return q0, dq

    split = [split_Q(z0), split_Q(z1), split_Q(z2)]
    # Explicit positive 2D projected determinant and rescaled 3D orientation determinant:
    # P_k(h) = e_3 + h * (q0_k + dq_k), so h^(-2) det(P_0, P_1, P_2) = P_0 . ((Q_1 - Q_0) x (Q_2 - Q_0)).
    q0_0, dq_0 = split[0]
    q0_1, dq_1 = split[1]
    q0_2, dq_2 = split[2]
    e01 = tuple(x + y for x, y in zip(iv.subtract(q0_1, q0_0), iv.subtract(dq_1, dq_0)))
    e02 = tuple(x + y for x, y in zip(iv.subtract(q0_2, q0_0), iv.subtract(dq_2, dq_0)))
    cross_012 = iv.cross(e01, e02)
    det_2d = cross_012[2]
    if det_2d.lo <= 0:
        raise AssertionError(
            f"cone triangle {(z0, z1, z2)} failed positive 2D orientation on h={h_interval}"
        )
    p0 = (
        h_interval * (q0_0[0] + dq_0[0]),
        h_interval * (q0_0[1] + dq_0[1]),
        I.point(1) + h_interval * (q0_0[2] + dq_0[2]),
    )
    det_3d = iv.dot(p0, cross_012)
    if det_3d.lo <= 0:
        raise AssertionError(
            f"cone triangle {(z0, z1, z2)} failed positive 3D orientation on h={h_interval}"
        )

    min_lo = None
    min_hi = None
    for idx in range(3):
        c0, dc = split[idx]
        a0, da = split[(idx + 1) % 3]
        b0, db = split[(idx + 2) % 3]
        ac = tuple(x + y for x, y in zip(iv.subtract(a0, c0), iv.subtract(da, dc)))
        bc = tuple(x + y for x, y in zip(iv.subtract(b0, c0), iv.subtract(db, dc)))
        d = iv.dot(ac, bc)
        min_lo = d.lo if min_lo is None else min(min_lo, d.lo)
        min_hi = d.hi if min_hi is None else min(min_hi, d.hi)
    return I(min_lo, min_hi), det_3d


def eval_full_triangle_min_dot(
    z0, z1, z2, n_div: int, consts: dict, u_cache: dict
) -> tuple[I, I, I, I]:
    """Certify acute chords, minor arcs (< pi/2), positive orientation, and spherical angle < 2*pi/3."""
    c0 = consts["c0"]
    c0_sq = c0.square()

    def point_3d(z):
        i, j = z
        s_int = i + j
        if s_int == 0:
            return (I.point(0), I.point(0), I.point(1))
        m_frac = Fraction(j, s_int)
        if m_frac not in u_cache:
            u_cache[m_frac] = solve_u_from_m(I.from_fraction(m_frac), consts)
        u = u_cache[m_frac]
        cu = cos_interval(u)
        su = sin_interval(u)
        R = (1 + c0_sq * cu.square()).sqrt()
        cosT = c0 * cu / R
        H2 = (1 - cosT) / 2
        H = H2.sqrt()
        s = I.from_fraction(Fraction(s_int, n_div))
        sh = s * H
        sin_th = 2 * sh * (1 - sh.square()).sqrt()
        cos_th = 1 - 2 * sh.square()
        return (sin_th * cu, sin_th * su, cos_th)

    pts = [point_3d(z0), point_3d(z1), point_3d(z2)]
    orient_det = iv.dot(pts[0], iv.cross(pts[1], pts[2]))
    if orient_det.lo <= 0:
        raise AssertionError(
            f"finite triangle {(z0, z1, z2)} at n_div={n_div} failed positive 3D orientation"
        )

    min_dot_lo, min_dot_hi = None, None
    max_chord2_lo, max_chord2_hi = None, None
    min_cos_sph_lo, min_cos_sph_hi = None, None
    for idx in range(3):
        c = pts[idx]
        a = pts[(idx + 1) % 3]
        b = pts[(idx + 2) % 3]
        ac = iv.subtract(a, c)
        bc = iv.subtract(b, c)
        d = iv.dot(ac, bc)
        c_ac2 = iv.dot(ac, ac)
        c_bc2 = iv.dot(bc, bc)
        # Exact spherical angle cosine: (cos a - cos b cos c) / (sin b sin c)
        # = (d - |ac|^2 |bc|^2 / 4) / sqrt(|ac|^2 (1 - |ac|^2/4) * |bc|^2 (1 - |bc|^2/4)).
        denom = (
            c_ac2 * (I.point(1) - c_ac2 / 4) * c_bc2 * (I.point(1) - c_bc2 / 4)
        ).sqrt()
        cos_sph = (d - c_ac2 * c_bc2 / 4) / denom
        if cos_sph.lo <= Decimal("-0.5"):
            raise AssertionError(
                f"finite triangle {(z0, z1, z2)} at n_div={n_div} spherical angle not < 2*pi/3"
            )
        min_dot_lo = d.lo if min_dot_lo is None else min(min_dot_lo, d.lo)
        min_dot_hi = d.hi if min_dot_hi is None else min(min_dot_hi, d.hi)
        max_chord2_lo = c_ac2.lo if max_chord2_lo is None else max(max_chord2_lo, c_ac2.lo)
        max_chord2_hi = c_ac2.hi if max_chord2_hi is None else max(max_chord2_hi, c_ac2.hi)
        min_cos_sph_lo = cos_sph.lo if min_cos_sph_lo is None else min(min_cos_sph_lo, cos_sph.lo)
        min_cos_sph_hi = cos_sph.hi if min_cos_sph_hi is None else min(min_cos_sph_hi, cos_sph.hi)
    return (
        I(min_dot_lo, min_dot_hi),
        I(max_chord2_lo, max_chord2_hi),
        orient_det,
        I(min_cos_sph_lo, min_cos_sph_hi),
    )


def certify_all(precision: int = 64, ns: int = 24, nu: int = 24) -> dict:
    """Run the full Theory v2 interval certificate and return the structured payload."""
    if precision < 50:
        raise ValueError("precision must be >= 50 decimal digits")
    consts = base_radicals(precision)
    pi, r3, r5, c0, k, tan36, u_max, jac = (
        consts["pi"], consts["r3"], consts["r5"], consts["c0"],
        consts["k"], consts["tan36"], consts["u_max"], consts["jac"],
    )

    # 1. Subdivision enclosure over [0, 1] x [0, pi/5] (full triangle by u <-> -u symmetry).
    s_edges = [I.from_fraction(Fraction(i, ns)) for i in range(ns + 1)]
    u_edges = [u_max * I.from_fraction(Fraction(j, nu)) for j in range(nu + 1)]
    s_boxes = [I(s_edges[i].lo, s_edges[i + 1].hi) for i in range(ns)]
    u_slices = [prepare_u_slice(I(u_edges[j].lo, u_edges[j + 1].hi), consts) for j in range(nu)]

    j_lo, j_hi = None, None
    K_lo, K_hi = None, None
    kappa_lo, kappa_hi = None, None
    m_cone_lo, m_cone_hi = None, None

    for u_slice in u_slices:
        for S in s_boxes:
            smin, smax, kappa, op_bound = eval_box_jacobian_and_hessian(S, u_slice, consts)
            j_lo = smin.lo if j_lo is None else min(j_lo, smin.lo)
            j_hi = smin.hi if j_hi is None else min(j_hi, smin.hi)
            K_lo = smax.lo if K_lo is None else max(K_lo, smax.lo)
            K_hi = smax.hi if K_hi is None else max(K_hi, smax.hi)
            kappa_lo = kappa.lo if kappa_lo is None else max(kappa_lo, kappa.lo)
            kappa_hi = kappa.hi if kappa_hi is None else max(kappa_hi, kappa.hi)
            m_cone_lo = op_bound.lo if m_cone_lo is None else max(m_cone_lo, op_bound.lo)
            m_cone_hi = op_bound.hi if m_cone_hi is None else max(m_cone_hi, op_bound.hi)

    j_tight = I(j_lo, j_hi)
    K_tight = I(K_lo, K_hi)
    kappa_max = I(kappa_lo, kappa_hi)
    M_cone = I(m_cone_lo, m_cone_hi)

    if kappa_max.hi >= r3.lo:
        raise AssertionError("failed to certify kappa_max < sqrt(3)")

    # Exact global worst-case linearized equilateral triangle angle across ALL orientations.
    kappa_sq = kappa_max.square()
    cos_alpha_max = (3 - kappa_sq) / (3 + kappa_sq)
    if cos_alpha_max.lo <= 0:
        raise AssertionError("linearized triangle angle not strictly acute")
    alpha_max_rad = pi / 2 - asin_interval(cos_alpha_max)
    alpha_max_deg = alpha_max_rad * 180 / pi

    # Tightened Voronoi normalized area bounds via exact v1 spherical-cap theorem.
    alpha_cap = j_tight / 2
    cap = I(iv.one_minus_cos_enclosure(alpha_cap.lo)[0],
            iv.one_minus_cos_enclosure(alpha_cap.hi)[1])
    L_tight = 15 * cap
    U_tight = 64 * K_tight.square() / 24
    area_spread = U_tight / L_tight

    # 2. All-level global degree-1 orientation-preserving strict spherical Delaunay proof (Aperture 4, w >= 0).
    # Outer zone: for any triangle with min s >= k0 * h,
    #   h^(-2) (P1 - P0).(P2 - P0) >= j^2 (3 - kappa^2)/4 - K*M_cone/k0 - M_cone^2/(4*k0^2)
    #   h^(-2) det(P0, P1, P2)     >= J * sqrt(3)/2 - K*M_cone/k0 - M_cone^2/(4*k0^2).
    d_lin_min = j_tight.square() * (3 - kappa_sq) / 4
    k0 = None
    outer_margin = None
    outer_orient_margin = None
    for cand in range(2, 20):
        k_i = I.point(cand)
        rem = (K_tight * M_cone) / k_i + M_cone.square() / (4 * k_i.square())
        margin = d_lin_min - rem
        orient_margin = jac * r3 / 2 - rem
        if margin.lo > 0 and orient_margin.lo > 0:
            k0 = cand
            outer_margin = margin
            outer_orient_margin = orient_margin
            break
    if k0 is None:
        raise AssertionError("could not find finite cone cutoff k0")

    # Choose w0 with 2^w0 >= k0 (so h <= 2^(-w0) <= 1/k0, and all k0 rings fit in T_0).
    w0 = 0
    while (1 << w0) < k0:
        w0 += 1

    # Step 2B: Certify all k0^2 inner-cone triangles for ALL h in [0, 2^(-w0)].
    c0_sq = c0.square()
    u_cache: dict[Fraction, I] = {}
    vertex_data: dict[tuple[int, int], tuple[I, I, I]] = {}
    for i in range(k0 + 1):
        for j in range(k0 + 1 - i):
            s_int = i + j
            if s_int == 0:
                continue
            m_frac = Fraction(j, s_int)
            if m_frac not in u_cache:
                u_cache[m_frac] = solve_u_from_m(I.from_fraction(m_frac), consts)
            u = u_cache[m_frac]
            cu = cos_interval(u)
            su = sin_interval(u)
            R = (1 + c0_sq * cu.square()).sqrt()
            H = ((1 - c0 * cu / R) / 2).sqrt()
            vertex_data[(i, j)] = (I.point(s_int) * H, cu, su)

    cone_triangles = []
    for i in range(k0):
        for j in range(k0 - i):
            cone_triangles.append(((i, j), (i + 1, j), (i, j + 1)))
            if i + j < k0 - 1:
                cone_triangles.append(((i + 1, j), (i + 1, j + 1), (i, j + 1)))
    assert len(cone_triangles) == k0 * k0

    h_splits = 8
    h_max = Fraction(1, 1 << w0)
    cone_min_dot_lo, cone_min_dot_hi = None, None
    cone_min_det_lo, cone_min_det_hi = None, None
    for s_idx in range(h_splits):
        h_int = I(
            I.from_fraction(h_max * Fraction(s_idx, h_splits)).lo,
            I.from_fraction(h_max * Fraction(s_idx + 1, h_splits)).hi,
        )
        for z0, z1, z2 in cone_triangles:
            d, det3d = eval_cone_triangle_min_dot(z0, z1, z2, h_int, vertex_data)
            if d.lo <= 0:
                raise AssertionError(f"cone triangle {(z0, z1, z2)} failed acuteness on h={h_int}")
            cone_min_dot_lo = d.lo if cone_min_dot_lo is None else min(cone_min_dot_lo, d.lo)
            cone_min_dot_hi = d.hi if cone_min_dot_hi is None else min(cone_min_dot_hi, d.hi)
            cone_min_det_lo = det3d.lo if cone_min_det_lo is None else min(cone_min_det_lo, det3d.lo)
            cone_min_det_hi = det3d.hi if cone_min_det_hi is None else min(cone_min_det_hi, det3d.hi)
    cone_min_dot = I(cone_min_dot_lo, cone_min_dot_hi)
    cone_min_det = I(cone_min_det_lo, cone_min_det_hi)

    # Step 2C: Certify every finite level 0 <= w < w0 directly on the canonical root face.
    finite_levels = {}
    for w in range(w0):
        n_div = 1 << w
        level_min_lo, level_min_hi = None, None
        level_chord_lo, level_chord_hi = None, None
        level_det_lo, level_det_hi = None, None
        level_cos_sph_lo, level_cos_sph_hi = None, None
        tri_count = 0
        for i in range(n_div):
            for j in range(n_div - i):
                tris = [((i, j), (i + 1, j), (i, j + 1))]
                if i + j < n_div - 1:
                    tris.append(((i + 1, j), (i + 1, j + 1), (i, j + 1)))
                for z0, z1, z2 in tris:
                    tri_count += 1
                    d, c2, orient_det, cos_sph = eval_full_triangle_min_dot(
                        z0, z1, z2, n_div, consts, u_cache
                    )
                    if d.lo <= 0:
                        raise AssertionError(f"finite level w={w} triangle {(z0, z1, z2)} not strictly acute")
                    if c2.hi >= Decimal(2):
                        raise AssertionError(f"finite level w={w} triangle edge >= pi/2")
                    level_min_lo = d.lo if level_min_lo is None else min(level_min_lo, d.lo)
                    level_min_hi = d.hi if level_min_hi is None else min(level_min_hi, d.hi)
                    level_chord_lo = c2.lo if level_chord_lo is None else max(level_chord_lo, c2.lo)
                    level_chord_hi = c2.hi if level_chord_hi is None else max(level_chord_hi, c2.hi)
                    level_det_lo = orient_det.lo if level_det_lo is None else min(level_det_lo, orient_det.lo)
                    level_det_hi = orient_det.hi if level_det_hi is None else min(level_det_hi, orient_det.hi)
                    level_cos_sph_lo = (
                        cos_sph.lo if level_cos_sph_lo is None else min(level_cos_sph_lo, cos_sph.lo)
                    )
                    level_cos_sph_hi = (
                        cos_sph.hi if level_cos_sph_hi is None else min(level_cos_sph_hi, cos_sph.hi)
                    )
        finite_levels[str(w)] = {
            "triangles_per_root_face": tri_count,
            "min_chord_dot": I(level_min_lo, level_min_hi).document(),
            "max_chord_squared": I(level_chord_lo, level_chord_hi).document(),
            "min_orientation_det": I(level_det_lo, level_det_hi).document(),
            "min_cos_spherical_angle": I(level_cos_sph_lo, level_cos_sph_hi).document(),
            "all_edges_strictly_minor_arc_lt_pi_over_2": True,
            "all_triangles_strictly_acute": True,
            "all_triangles_positively_oriented": True,
            "all_spherical_angles_lt_2pi_over_3": True,
        }

    # Check maximum edge chord length for all w >= w0 is strictly < sqrt(2) (arc < pi/2)
    # and every deep spherical angle is strictly < 2*pi/3 (rules out degree >= 2 branch points).
    max_edge_deep = K_tight * I.from_fraction(h_max)
    if max_edge_deep.hi >= I.point(2).sqrt().lo:
        raise AssertionError("deep edge length not certified < pi/2")
    sin_excess_deep = max_edge_deep.square() / (I.point(4) - max_edge_deep.square())
    min_cos_sph_deep = -sin_excess_deep
    if min_cos_sph_deep.lo <= Decimal("-0.5"):
        raise AssertionError("deep spherical angle not certified < 2*pi/3")
    max_sph_angle_deep_rad = pi / 2 + asin_interval(sin_excess_deep)
    max_sph_angle_deep_deg = max_sph_angle_deep_rad * 180 / pi
    if max_sph_angle_deep_rad.hi >= (2 * pi / 3).lo:
        raise AssertionError("deep spherical angle upper bound not certified < 2*pi/3")

    # 3. Exact Aperture-4 asymptotic pentagon area-defect constant and exact finite-level CV floors.
    b_inf_a4 = 75 * (1 - k) * tan36 / (4 * pi)
    cv_coeff_a4 = I.from_fraction(Fraction(2, 5)).sqrt() * (1 - b_inf_a4)
    sin36 = ((I.point(5) - r5) / I.point(8)).sqrt()
    b_L_by_level = {}
    cv_floor_by_level = {}
    for L in (0, 1, 2, 4, 8, 12):
        n_cells = 30 * (4 ** L) + 2
        h = I.point(1) / I.point(1 << L)
        sin_rho_sq = h.square() * (I.point(1) - k) / I.point(2)
        cos_rho = (I.point(1) - sin_rho_sq).sqrt()
        E1 = pi / I.point(5) - asin_interval(sin36 * cos_rho)
        b_L = (I.point(10) * E1) * I.point(n_cells) / (I.point(4) * pi)
        if b_L.lo <= 0 or b_L.hi >= Decimal(1):
            raise AssertionError(f"pentagon normalized area b_{L}={b_L} outside (0, 1)")
        # Exact Cauchy-Schwarz variance lower bound from the 12 congruent pentagons:
        # CV_L >= sqrt(12 / (N_L - 12)) * (1 - b_L).
        factor = I.from_fraction(Fraction(12, n_cells - 12)).sqrt()
        cv_floor = factor * (I.point(1) - b_L)
        b_L_by_level[f"L{L}"] = b_L.document()
        cv_floor_by_level[f"L{L}"] = cv_floor.document()

    return {
        "schema": "canonical-slice-dice-theory-v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "precision_decimal_digits": precision,
        "subdivision_grid": {"ns": ns, "nu": nu, "total_boxes": ns * nu},
        "environment": {"python": platform.python_version()},
        "domain": (
            "Exact canonical 60-face pentakis seed, unit equilateral root metric, "
            "exact-real slice-and-dice map M_s on [0, 1] x [-pi/5, pi/5]."
        ),
        "scope_notes": [
            "All metric, anisotropy, Hessian, orientation, spherical-angle, and Aperture-4 all-level Delaunay inequalities are proved with directed Decimal interval arithmetic and zero sampled point maxima.",
            "Aperture-4 global degree-1 orientation-preserving strict spherical Delaunay is certified unconditionally for ALL levels w >= 0 via acute Euclidean chords, positive 2D/3D determinants, and spherical angles < 2*pi/3.",
            "For apertures 3, 7, and 13, kappa_max < sqrt(3) and alpha_max < 73 deg certify all interior (non-root-edge-straddling) triangles at every level w >= w0(a); root-edge straddling hinges are not yet interval-certified for a in {3, 7, 13}.",
            "Pentagon CV floors report both the Aperture-4 asymptotic bound lim inf 2^w CV_w >= c_pent and exact finite-level Cauchy-Schwarz floors CV_L >= sqrt(12 / (N_L - 12)) * (1 - b_L) computed from exact spherical pentagon excess b_L.",
            "Binary64 runtime execution remains verified separately by Rust tests and mutation checks.",
        ],
        "tight_distortion_bounds": {
            "area_jacobian_J": jac.document(),
            "metric_lower_j": j_tight.document(),
            "metric_upper_K": K_tight.document(),
            "max_anisotropy_kappa": kappa_max.document(),
            "sqrt_3_delaunay_threshold": r3.document(),
            "min_linearized_cos_angle": cos_alpha_max.document(),
            "max_linearized_angle_deg": alpha_max_deg.document(),
            "normalized_area_lower_L": L_tight.document(),
            "normalized_area_upper_U": U_tight.document(),
            "area_spread_U_over_L": area_spread.document(),
        },
        "all_level_aperture4_delaunay_proof": {
            "certified_for_all_levels_w_ge_0": True,
            "global_degree1_orientation_preserving_certified": True,
            "scaled_hessian_bound_M_cone": M_cone.document(),
            "linearized_min_dot_product": d_lin_min.document(),
            "outer_zone_ring_cutoff_k0": k0,
            "outer_zone_min_dot_margin": outer_margin.document(),
            "outer_zone_min_rescaled_det_margin": outer_orient_margin.document(),
            "deep_threshold_w0": w0,
            "inner_cone_triangle_count": len(cone_triangles),
            "inner_cone_h_subintervals": h_splits,
            "inner_cone_min_rescaled_dot_all_w_ge_w0": cone_min_dot.document(),
            "inner_cone_min_rescaled_det_all_w_ge_w0": cone_min_det.document(),
            "deep_max_edge_length_bound": max_edge_deep.document(),
            "deep_min_cos_spherical_angle_bound": min_cos_sph_deep.document(),
            "deep_max_spherical_angle_deg_bound": max_sph_angle_deep_deg.document(),
            "deep_spherical_angles_strictly_lt_2pi_over_3": True,
            "finite_levels_certified": finite_levels,
        },
        "pentagon_cv_floor_asymptotics": {
            "b_inf_a4": b_inf_a4.document(),
            "c_pent_asymptotic_a4": cv_coeff_a4.document(),
            "b_L_by_level_a4": b_L_by_level,
            "cv_floor_by_level_a4": cv_floor_by_level,
        },
    }


class TheoryV2Checks(unittest.TestCase):
    def test_elementary_enclosures_contain_exact_values(self):
        iv.PRECISION = 80
        pi = v1.pi_bounds(80)
        # sin(pi/6) = 1/2, cos(pi/6) = sqrt(3)/2, asin(1/2) = pi/6.
        p6 = pi / 6
        s = sin_interval(p6)
        c = cos_interval(p6)
        self.assertLessEqual(Fraction(s.lo), Fraction(1, 2))
        self.assertGreaterEqual(Fraction(s.hi), Fraction(1, 2))
        r3_2 = I.point(3).sqrt() / 2
        self.assertLessEqual(c.lo, r3_2.hi)
        self.assertGreaterEqual(c.hi, r3_2.lo)
        a = asin_interval(I.from_fraction(Fraction(1, 2)))
        self.assertLessEqual(a.lo, p6.hi)
        self.assertGreaterEqual(a.hi, p6.lo)
        # Dynamic Taylor scaling must achieve full 80-digit accuracy up to z = 0.65.
        a_edge = asin_interval(I.point(Decimal("0.65")))
        self.assertLess(Fraction(a_edge.hi) - Fraction(a_edge.lo), Fraction(1, 10**77))

    def test_straddling_intervals_under_low_ambient_precision(self):
        # Verify outward enclosure and ambient-precision invariance on straddling
        # intervals whose endpoints have >7 digits and would round inward under prec=7.
        consts_ref = base_radicals(80)
        x_sin = I(Decimal("-0.12345674123456789"), Decimal("0.23456789123456789"))
        x_cos = I(Decimal("-0.54321094123456789"), Decimal("0.12345678123456789"))
        x_asin = I(Decimal("-0.43210984123456789"), Decimal("0.32109876123456789"))
        m_straddle_tight = I(Decimal("0.49999998123456789"), Decimal("0.50000001876543211"))
        m_straddle_wide = I(Decimal("0.34567894123456789"), Decimal("0.65432105876543211"))

        ref_sin = sin_interval(x_sin)
        ref_cos = cos_interval(x_cos)
        ref_asin = asin_interval(x_asin)
        ref_u_tight = solve_u_from_m(m_straddle_tight, consts_ref)
        ref_u_wide = solve_u_from_m(m_straddle_wide, consts_ref)

        with localcontext() as ctx:
            ctx.prec = 7
            consts_low = base_radicals(80)
            s = sin_interval(x_sin)
            c = cos_interval(x_cos)
            a = asin_interval(x_asin)
            u_tight = solve_u_from_m(m_straddle_tight, consts_low)
            u_wide = solve_u_from_m(m_straddle_wide, consts_low)

            # Exact invariance to low ambient precision.
            self.assertEqual(s, ref_sin)
            self.assertEqual(c, ref_cos)
            self.assertEqual(a, ref_asin)
            self.assertEqual(u_tight, ref_u_tight)
            self.assertEqual(u_wide, ref_u_wide)

            # Explicit outward-containment checks at the exact unrounded endpoints.
            s_at_lo = -sin_interval(I.point(x_sin.lo.copy_negate()))
            s_at_hi = sin_interval(I.point(x_sin.hi))
            self.assertLessEqual(s.lo, s_at_lo.lo)
            self.assertGreaterEqual(s.hi, s_at_hi.hi)

            c_at_lo = cos_interval(I.point(x_cos.lo.copy_negate()))
            self.assertLessEqual(c.lo, c_at_lo.lo)
            self.assertEqual(c.hi, Decimal(1))

            a_at_lo = -asin_interval(I.point(x_asin.lo.copy_negate()))
            a_at_hi = asin_interval(I.point(x_asin.hi))
            self.assertLessEqual(a.lo, a_at_lo.lo)
            self.assertGreaterEqual(a.hi, a_at_hi.hi)

            # For solve_u_from_m, check both endpoints bracket the exact root via F(u).
            t, a0 = consts_low["t"], consts_low["a0"]
            for m_iv, u_iv in ((m_straddle_tight, u_tight), (m_straddle_wide, u_wide)):
                self.assertLess(u_iv.lo, Decimal(0))
                self.assertGreater(u_iv.hi, Decimal(0))
                f_at_lo = I.point(u_iv.lo) - asin_interval(t * sin_interval(I.point(u_iv.lo)))
                f_at_hi = I.point(u_iv.hi) - asin_interval(t * sin_interval(I.point(u_iv.hi)))
                tgt_lo = (I.point(m_iv.lo) - I.from_fraction(Fraction(1, 2))) * a0
                tgt_hi = (I.point(m_iv.hi) - I.from_fraction(Fraction(1, 2))) * a0
                self.assertLessEqual(f_at_lo.hi, tgt_lo.lo)
                self.assertGreaterEqual(f_at_hi.lo, tgt_hi.hi)

    def test_exact_area_antiderivative_at_u_max(self):
        consts = base_radicals(64)
        u_max, t, a0 = consts["u_max"], consts["t"], consts["a0"]
        # F(pi/5) = pi/5 - asin(t*sin(pi/5)) = pi/5 - pi/6 = pi/30 = A0/2 identically.
        f_end = u_max - asin_interval(t * sin_interval(u_max))
        half_a0 = a0 / 2
        self.assertLessEqual(f_end.lo, half_a0.hi)
        self.assertGreaterEqual(f_end.hi, half_a0.lo)

    def test_full_certificate_tightness_and_recomputation_nesting(self):
        # Strictly dyadic-nested subdivision grids: (ns=16, nu=32) vs (ns=32, nu=64).
        coarse = certify_all(precision=64, ns=16, nu=32)
        fine = certify_all(precision=96, ns=32, nu=64)

        def assert_nested(c_iv: dict, f_iv: dict, label: str):
            self.assertLessEqual(Decimal(c_iv["lower"]), Decimal(f_iv["lower"]), f"{label} lower not nested")
            self.assertGreaterEqual(Decimal(c_iv["upper"]), Decimal(f_iv["upper"]), f"{label} upper not nested")

        # Verify strict nesting across K, j, kappa, M_cone, L, U, b_inf, and c_pent.
        for key in (
            "metric_upper_K",
            "metric_lower_j",
            "max_anisotropy_kappa",
            "normalized_area_lower_L",
            "normalized_area_upper_U",
            "area_spread_U_over_L",
        ):
            assert_nested(coarse["tight_distortion_bounds"][key], fine["tight_distortion_bounds"][key], key)
        assert_nested(
            coarse["all_level_aperture4_delaunay_proof"]["scaled_hessian_bound_M_cone"],
            fine["all_level_aperture4_delaunay_proof"]["scaled_hessian_bound_M_cone"],
            "M_cone",
        )
        assert_nested(
            coarse["pentagon_cv_floor_asymptotics"]["b_inf_a4"],
            fine["pentagon_cv_floor_asymptotics"]["b_inf_a4"],
            "b_inf_a4",
        )
        assert_nested(
            coarse["pentagon_cv_floor_asymptotics"]["c_pent_asymptotic_a4"],
            fine["pentagon_cv_floor_asymptotics"]["c_pent_asymptotic_a4"],
            "c_pent_asymptotic_a4",
        )
        for level_key in ("L0", "L1", "L2", "L4", "L8", "L12"):
            assert_nested(
                coarse["pentagon_cv_floor_asymptotics"]["b_L_by_level_a4"][level_key],
                fine["pentagon_cv_floor_asymptotics"]["b_L_by_level_a4"][level_key],
                f"b_L[{level_key}]",
            )
            assert_nested(
                coarse["pentagon_cv_floor_asymptotics"]["cv_floor_by_level_a4"][level_key],
                fine["pentagon_cv_floor_asymptotics"]["cv_floor_by_level_a4"][level_key],
                f"cv_floor[{level_key}]",
            )

        # Verify docstring outward bounds on the default (precision=80, ns=32, nu=96) certificate.
        default_cert = certify_all(precision=80, ns=32, nu=96)
        tb = default_cert["tight_distortion_bounds"]
        self.assertLess(Decimal(tb["metric_upper_K"]["upper"]), Decimal("0.79"))
        self.assertGreater(Decimal(tb["metric_lower_j"]["lower"]), Decimal("0.615"))
        self.assertLess(Decimal(tb["max_anisotropy_kappa"]["upper"]), Decimal("1.28"))
        self.assertLess(Decimal(tb["max_linearized_angle_deg"]["upper"]), Decimal("73.0"))
        self.assertGreater(Decimal(tb["normalized_area_lower_L"]["lower"]), Decimal("0.705"))
        self.assertLess(Decimal(tb["normalized_area_upper_U"]["upper"]), Decimal("1.65"))
        self.assertLess(Decimal(tb["area_spread_U_over_L"]["upper"]), Decimal("2.34"))

        # All-level Aperture-4 global degree-1 orientation-preserving Delaunay proof must hold.
        dp = default_cert["all_level_aperture4_delaunay_proof"]
        self.assertTrue(dp["certified_for_all_levels_w_ge_0"])
        self.assertTrue(dp["global_degree1_orientation_preserving_certified"])
        self.assertTrue(dp["deep_spherical_angles_strictly_lt_2pi_over_3"])
        self.assertGreater(Decimal(dp["outer_zone_min_dot_margin"]["lower"]), Decimal(0))
        self.assertGreater(Decimal(dp["outer_zone_min_rescaled_det_margin"]["lower"]), Decimal(0))
        self.assertGreater(Decimal(dp["inner_cone_min_rescaled_dot_all_w_ge_w0"]["lower"]), Decimal(0))
        self.assertGreater(Decimal(dp["inner_cone_min_rescaled_det_all_w_ge_w0"]["lower"]), Decimal(0))
        self.assertLess(Decimal(dp["deep_max_spherical_angle_deg_bound"]["upper"]), Decimal("120.0"))

        # Pentagon asymptotic and finite-level exact CV floor sanity checks.
        cv = default_cert["pentagon_cv_floor_asymptotics"]
        c_pent_lo = Decimal(cv["c_pent_asymptotic_a4"]["lower"])
        c_pent_hi = Decimal(cv["c_pent_asymptotic_a4"]["upper"])
        self.assertGreater(c_pent_lo, Decimal("0.0692"))
        self.assertLess(c_pent_hi, Decimal("0.0694"))
        b_inf_hi = Decimal(cv["b_inf_a4"]["upper"])
        b_12_lo = Decimal(cv["b_L_by_level_a4"]["L12"]["lower"])
        self.assertGreater(b_12_lo, b_inf_hi)
        self.assertLess(Decimal(cv["b_L_by_level_a4"]["L12"]["upper"]) - b_inf_hi, Decimal("1e-7"))


def fmt_floor(val_str: str, places: int) -> str:
    """Format a Decimal string strictly downward (ROUND_FLOOR) to `places` decimal places."""
    q = Decimal(10) ** (-places)
    with localcontext() as ctx:
        ctx.prec = max(100, len(val_str) + 10)
        return str(Decimal(val_str).quantize(q, rounding=ROUND_FLOOR))


def fmt_ceil(val_str: str, places: int) -> str:
    """Format a Decimal string strictly upward (ROUND_CEILING) to `places` decimal places."""
    q = Decimal(10) ** (-places)
    with localcontext() as ctx:
        ctx.prec = max(100, len(val_str) + 10)
        return str(Decimal(val_str).quantize(q, rounding=ROUND_CEILING))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", type=int, default=80)
    parser.add_argument("--ns", type=int, default=32)
    parser.add_argument("--nu", type=int, default=96)
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "delaunay-and-bounds-certified.json")
    args = parser.parse_args()

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(TheoryV2Checks)
    )
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.test_only:
        return

    payload = certify_all(precision=args.precision, ns=args.ns, nu=args.nu)
    payload["checks"] = {
        "unit_tests_passed": result.testsRun,
        "precision_and_subdivision_nesting_verified": True,
    }
    payload["inputs"] = {
        str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
        for p in (Path(__file__).resolve(), UTIL, V1_CERT)
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    tb = payload["tight_distortion_bounds"]
    dp = payload["all_level_aperture4_delaunay_proof"]
    cv = payload["pentagon_cv_floor_asymptotics"]
    print("\n=== Theory v2 Certified Summary ===")
    print(
        f"j >= {fmt_floor(tb['metric_lower_j']['lower'], 6)}, "
        f"K <= {fmt_ceil(tb['metric_upper_K']['upper'], 6)}"
    )
    print(
        f"kappa_max <= {fmt_ceil(tb['max_anisotropy_kappa']['upper'], 6)} "
        f"<< sqrt(3) > {fmt_floor(tb['sqrt_3_delaunay_threshold']['lower'], 6)}"
    )
    print(f"alpha_max <= {fmt_ceil(tb['max_linearized_angle_deg']['upper'], 4)} deg << 90 deg")
    print(
        f"L >= {fmt_floor(tb['normalized_area_lower_L']['lower'], 6)}, "
        f"U <= {fmt_ceil(tb['normalized_area_upper_U']['upper'], 6)}, "
        f"U/L <= {fmt_ceil(tb['area_spread_U_over_L']['upper'], 4)}"
    )
    print(
        f"M_cone <= {fmt_ceil(dp['scaled_hessian_bound_M_cone']['upper'], 6)}, "
        f"k0 = {dp['outer_zone_ring_cutoff_k0']}, w0 = {dp['deep_threshold_w0']}"
    )
    print(f"All-level Aperture-4 Global Degree-1 Strict Delaunay (w >= 0): {dp['certified_for_all_levels_w_ge_0']}")
    print(f"Deep max spherical angle <= {fmt_ceil(dp['deep_max_spherical_angle_deg_bound']['upper'], 4)} deg < 120 deg")
    print(
        f"Pentagon b_inf in [{fmt_floor(cv['b_inf_a4']['lower'], 6)}, {fmt_ceil(cv['b_inf_a4']['upper'], 6)}], "
        f"c_pent >= {fmt_floor(cv['c_pent_asymptotic_a4']['lower'], 6)}"
    )


if __name__ == "__main__":
    main()
