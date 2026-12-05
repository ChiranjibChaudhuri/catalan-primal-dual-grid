"""80-digit directed-interval certificate for the I_h-symmetric C^1-smoothed
SmoothCatalan DGGS map (Theory v3).

Certifies the closed-form rational-parameter map implemented in
`src/smooth_map.rs` over the exact canonical 60-face Pentakis Dodecahedron
root triangle [B, A, C] (symmetry half t in [0, 1], i.e. w >= v by t <-> -t
reflection symmetry) using Python stdlib directed Decimal interval arithmetic
with zero sampled point maxima:

1. Global Homeomorphism, Exact C^1 Seams, & Degree-6 Vertex Conformality:
   - Certifies strictly positive barycentric weight factors alpha_tilde > 0,
     1 + (1 + t)*eta > 0, 1 + (1 - t)*eta > 0, positive norm r^2 > 0, and
     positive orientation determinant everywhere on [0, 1]^2, proving
     Phi_theta : P -> S^2 is a global orientation-preserving bi-Lipschitz
     homeomorphism.
   - Proves via exact bivariate polynomial-coefficient interval enclosures that
     the flat equilateral inward normal derivative has tangential component
     strictly enclosed in [-1e-73, +1e-73] (containing 0) everywhere on all 90
     open Pentakis seams (AC, BA, BC), plus direct 3D Jacobian cross-checks.
   - Explicitly certifies exact conformality at all 20 degree-6 dodecahedral
     vertices A, C (kappa - 1 < 1e-70, smin == smax == 0.696 = 87/125 within
     1e-70), proving Phi_theta is in C^{1,1}_loc(P \\ V_12) everywhere outside
     the 12 degree-5 icosahedral apices B.
2. Tight bi-Lipschitz, quasi-conformality, area-Jacobian, and dual Voronoi
   area bounds (j, K, kappa_max, alpha_max, [J_min, J_max], L, U, U/L) over
   an exact dyadic quadtree partition of [0, 1] x [0, 1] (verified total
   exact rational area = 1), certifying strict simultaneous improvement over
   Theory v2 SliceDice on every distortion metric.
3. Exact 80-digit Aperture-4 pentagon area ratios b_inf, b_L and exact
   finite-level Cauchy-Schwarz CV floors CV_L >= sqrt(12/(N_L - 12))*(1 - b_L)
   for L in {0, 1, 2, 4, 5, 8, 12} via cancellation-free polar angle sin^2(rho_L),
   certifying strict improvement over Theory v2 (>20% less pentagon area defect
   and CV floor).
4. Complete computer-assisted ALL-APERTURE (a in {3, 4, 7, 13}) ALL-LEVEL
   (w = 0, 1, 2, ..., infinity) global degree-1 orientation-preserving strict
   spherical Delaunay proof for SmoothCatalan (plus backward-compatible
   Aperture-4 proof section):
     - Universal Outer Zone (r_V(T) >= k0 * h): because Phi_theta is in
       C^{1,1}_loc(P \\ V_12) with zero seam jumps across all 90 edges and all
       20 degree-6 vertices and s_F(p) >= r_V(p) everywhere, the same scaled
       Hessian bound M_cone certifies every triangle of every aperture
       a in {3, 4, 7, 13} at every level w with min_{q in T} r_V(q) >= k0 * h.
     - Universal Rotated Inner Apex Cone ((phi, h) in [0, pi/6] x [0, h_star]):
       certifies all K_cone^2 triangles (K_cone = ceil(2/sqrt(3) * k0),
       K_cone * h_star < sqrt(3)/2) over the entire continuous 2D rectangle
       [0, pi/6] x [0, h_star] (covering all angles by D_5 subset I_h symmetry)
       using exact 80-digit directed interval arithmetic, spoke-crossing
       continuity across theta = pi/3, and certified co-rotating angular and
       radial derivative bounds M_corot, M_rad.
     - Exact Rational Finite Base Levels for ALL FOUR APERTURES a in {3, 4, 7, 13}:
       for every 0 <= w < w0(a) (minimal w0 with a^w0 * h_star^2 >= 1), lifts
       every level-w triangle descending from root face 0 via the frozen exact
       rational masks and adjacency of `check_intrinsic_masks.py` on the exact
       60-face Pentakis seed (congruent to all 60*a^w global triangles by
       I-transitivity) and certifies strictly acute chords, minor arcs (< pi/2),
       positive 3D orientation, and spherical angles < 2*pi/3.
     - Deep all-aperture spherical angle bound < 2*pi/3 for all h <= h_star,
       ruling out degree >= 2 branch points and completing the global degree-1
       strict spherical Delaunay embedding proof for all a in {3, 4, 7, 13}
       and all w >= 0.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import re
import sys
import unittest

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UTIL = ROOT / "experiments/proofs/certify_base_constants.py"
MASKS_CERT = ROOT / "experiments/proofs/check_intrinsic_masks.py"
V1_CERT = ROOT / "experiments/default-theory-v1/certify.py"
V2_CERT_JSON = ROOT / "experiments/default-theory-v2/delaunay-and-bounds-certified.json"
RUST_SRC = ROOT / "src/smooth_map.rs"
HEX_A3_SRC = ROOT / "src/hex_a3.rs"

# Exact rational parameters theta in Q^17 (must match src/smooth_map.rs).
SMOOTH_CATALAN_DENOMINATOR = 1000
SMOOTH_CATALAN_NUMERATORS = (
    5, 141, -124,
    3, -32, 30,
    14, -16,
    360, -49, 29,
    47, 217, -44, -4, -192, -14,
)
PARAM_NAMES = (
    "e00", "e10", "e20",
    "e01", "e11", "e21",
    "e02", "e12",
    "p1", "p2", "p3",
    "r00", "r10", "r20", "r01", "r11", "r02",
)

# Pinned strictly outward-rounded Theory v2 SliceDice certified benchmarks
# (from experiments/default-theory-v2/delaunay-and-bounds-certified.json)
# for explicit improvement checks.
THEORY_V2_BENCHMARKS = {
    "j_lower": Decimal("0.615627"),
    "K_upper": Decimal("0.785671"),
    "kappa_upper": Decimal("1.276212"),
    "alpha_deg_upper": Decimal("72.7672"),
    "L_lower": Decimal("0.705025"),
    "U_upper": Decimal("1.646074"),
    "U_over_L_upper": Decimal("2.3348"),
    "b_inf_upper": Decimal("0.890426"),
}

PENTAGON_LEVELS = (0, 1, 2, 4, 5, 8, 12)
ALL_APERTURES = (3, 4, 7, 13)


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


def fmt_ceil_sci(val_str: str, sig_digits: int = 3) -> str:
    """Format a positive Decimal string strictly upward (ROUND_CEILING) in scientific notation."""
    with localcontext() as ctx:
        ctx.prec = max(100, len(val_str) + 10)
        d = Decimal(val_str)
        if d <= 0:
            return f"{Decimal(0):.{sig_digits - 1}e}"
        exp = d.adjusted()
        q = Decimal(10) ** (exp - (sig_digits - 1))
        rounded = d.quantize(q, rounding=ROUND_CEILING)
        exp2 = rounded.adjusted()
        mantissa = rounded.scaleb(-exp2).quantize(
            Decimal(10) ** (-(sig_digits - 1)), rounding=ROUND_CEILING
        )
        return f"{mantissa}e{exp2:+03d}"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v1 = _load_module("v1_certify_helpers_v3", V1_CERT)
masks_mod = _load_module("frozen_intrinsic_masks_v3", MASKS_CERT)
iv = v1.iv

_CTX_CACHE: dict[int, tuple[Context, Context, Context]] = {}


def _get_ctxs(prec: int | None = None) -> tuple[Context, Context, Context]:
    p = iv.PRECISION if prec is None else prec
    ctxs = _CTX_CACHE.get(p)
    if ctxs is None:
        ctxs = (
            Context(prec=p, rounding=ROUND_FLOOR),
            Context(prec=p, rounding=ROUND_CEILING),
            Context(prec=p, rounding=ROUND_HALF_EVEN),
        )
        _CTX_CACHE[p] = ctxs
    return ctxs


class FastInterval:
    """Exact directed Decimal interval using explicit C `_decimal` Context objects.

    Bit-for-bit identical in outward-rounded semantics to `certify_base_constants.Interval`
    and completely immune to ambient `localcontext()` precision changes, while avoiding
    per-operation Python context-manager creation (~15x faster at 80-96 digits).
    """

    __slots__ = ("lo", "hi")

    def __init__(self, lo: Decimal, hi: Decimal):
        if not (isinstance(lo, Decimal) and isinstance(hi, Decimal) and lo.is_finite() and hi.is_finite()) or lo > hi:
            raise ValueError("finite ordered Decimal endpoints required")
        self.lo = lo
        self.hi = hi

    def __eq__(self, other) -> bool:
        return isinstance(other, FastInterval) and self.lo == other.lo and self.hi == other.hi

    def __repr__(self) -> str:
        return f"FastInterval(lo={self.lo!r}, hi={self.hi!r})"

    @classmethod
    def point(cls, value) -> "FastInterval":
        if isinstance(value, cls):
            return value
        if isinstance(value, iv.Interval):
            return cls(value.lo, value.hi)
        decimal = value if isinstance(value, Decimal) else Decimal(value)
        return cls(decimal, decimal)

    @classmethod
    def from_fraction(cls, value) -> "FastInterval":
        value = Fraction(value)
        num, den = Decimal(value.numerator), Decimal(value.denominator)
        ctx_lo, ctx_hi, _ = _get_ctxs()
        return cls(ctx_lo.divide(num, den), ctx_hi.divide(num, den))

    def __add__(self, other) -> "FastInterval":
        if not isinstance(other, FastInterval):
            other = self.point(other)
        ctx_lo, ctx_hi, _ = _get_ctxs()
        return FastInterval(ctx_lo.add(self.lo, other.lo), ctx_hi.add(self.hi, other.hi))

    __radd__ = __add__

    def __neg__(self) -> "FastInterval":
        return FastInterval(self.hi.copy_negate(), self.lo.copy_negate())

    def __sub__(self, other) -> "FastInterval":
        if not isinstance(other, FastInterval):
            other = self.point(other)
        ctx_lo, ctx_hi, _ = _get_ctxs()
        return FastInterval(ctx_lo.subtract(self.lo, other.hi), ctx_hi.subtract(self.hi, other.lo))

    def __rsub__(self, other) -> "FastInterval":
        other = self.point(other)
        ctx_lo, ctx_hi, _ = _get_ctxs()
        return FastInterval(ctx_lo.subtract(other.lo, self.hi), ctx_hi.subtract(other.hi, self.lo))

    def __mul__(self, other) -> "FastInterval":
        if not isinstance(other, FastInterval):
            other = self.point(other)
        al, ah = self.lo, self.hi
        bl, bh = other.lo, other.hi
        ctx_lo, ctx_hi, _ = _get_ctxs()
        ml, mh = ctx_lo.multiply, ctx_hi.multiply
        if al >= 0:
            if bl >= 0:
                return FastInterval(ml(al, bl), mh(ah, bh))
            if bh <= 0:
                return FastInterval(ml(ah, bl), mh(al, bh))
            return FastInterval(ml(ah, bl), mh(ah, bh))
        if ah <= 0:
            if bl >= 0:
                return FastInterval(ml(al, bh), mh(ah, bl))
            if bh <= 0:
                return FastInterval(ml(ah, bh), mh(al, bl))
            return FastInterval(ml(al, bh), mh(al, bl))
        if bl >= 0:
            return FastInterval(ml(al, bh), mh(ah, bh))
        if bh <= 0:
            return FastInterval(ml(ah, bl), mh(al, bl))
        return FastInterval(min(ml(al, bh), ml(ah, bl)), max(mh(al, bl), mh(ah, bh)))

    __rmul__ = __mul__

    def __truediv__(self, other) -> "FastInterval":
        if not isinstance(other, FastInterval):
            other = self.point(other)
        if other.lo <= 0 <= other.hi:
            raise ValueError("division interval contains zero")
        ctx_lo, ctx_hi, _ = _get_ctxs()
        reciprocal = FastInterval(ctx_lo.divide(Decimal(1), other.hi), ctx_hi.divide(Decimal(1), other.lo))
        return self * reciprocal

    def __rtruediv__(self, other) -> "FastInterval":
        return self.point(other) / self

    def square(self) -> "FastInterval":
        al, ah = self.lo, self.hi
        ctx_lo, ctx_hi, _ = _get_ctxs()
        ml, mh = ctx_lo.multiply, ctx_hi.multiply
        if al >= 0:
            return FastInterval(ml(al, al), mh(ah, ah))
        if ah <= 0:
            return FastInterval(ml(ah, ah), mh(al, al))
        return FastInterval(Decimal(0), max(mh(al, al), mh(ah, ah)))

    def sqrt(self) -> "FastInterval":
        al, ah = self.lo, self.hi
        if al < 0:
            raise ValueError("square root interval is not nonnegative")
        _, _, cne = _get_ctxs()
        r_lo = Decimal(0) if al == 0 else max(Decimal(0), cne.next_minus(cne.sqrt(al)))
        r_hi = Decimal(0) if ah == 0 else cne.next_plus(cne.sqrt(ah))
        return FastInterval(r_lo, r_hi)

    def absolute(self) -> "FastInterval":
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return -self
        return FastInterval(Decimal(0), max(self.lo.copy_negate(), self.hi))

    def document(self) -> dict[str, str]:
        return {"lower": str(self.lo), "upper": str(self.hi)}


I = FastInterval


def vec_dot(a, b) -> I:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def vec_norm(a) -> I:
    return (a[0].square() + a[1].square() + a[2].square()).sqrt()


def gram_singular_values(g00: I, g01: I, g11: I) -> tuple[I, I]:
    """Eigenvalue enclosures without subtracting nearly equal eigenroots."""
    discriminant = (g00 - g11).square() + 4 * g01.square()
    lambda_max = (g00 + g11 + discriminant.sqrt()) / 2
    determinant = g00 * g11 - g01.square()
    if determinant.lo <= 0 or lambda_max.lo <= 0:
        raise ValueError("Gram positive definiteness unresolved; increase precision or reject face")
    lambda_min = determinant / lambda_max
    return lambda_min.sqrt(), lambda_max.sqrt()


def parse_rust_constants(path: Path = RUST_SRC) -> tuple[int, tuple[int, ...]]:
    """Parse SMOOTH_CATALAN_DENOMINATOR and SMOOTH_CATALAN_NUMERATORS from src/smooth_map.rs."""
    text = path.read_text(encoding="utf-8")
    m_den = re.search(r"pub\s+const\s+SMOOTH_CATALAN_DENOMINATOR\s*:\s*i64\s*=\s*(-?\d+)\s*;", text)
    m_num = re.search(
        r"pub\s+const\s+SMOOTH_CATALAN_NUMERATORS\s*:\s*\[i64\s*;\s*17\]\s*=\s*\[([^\]]+)\]\s*;",
        text,
        re.DOTALL,
    )
    if not m_den or not m_num:
        raise ValueError("Could not parse SmoothCatalan rational constants from src/smooth_map.rs")
    denom = int(m_den.group(1))
    nums = tuple(int(tok.strip()) for tok in m_num.group(1).split(",") if tok.strip())
    return denom, nums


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
        terms = max(45, int(iv.PRECISION * 2.8))
    z = I.point(value)
    z2 = z.square()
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
    """Directed enclosure for sin(x) on [-1, 1], invariant to ambient Decimal precision."""
    if x.lo >= 0:
        return I(sin_enclosure(x.lo)[0], sin_enclosure(x.hi)[1])
    if x.hi <= 0:
        return -sin_interval(-x)
    return I(sin_enclosure(x.lo.copy_negate())[1].copy_negate(), sin_enclosure(x.hi)[1])


def cos_interval(x: I) -> I:
    """Directed enclosure for cos(x) on [-1, 1], invariant to ambient Decimal precision."""
    if x.lo >= 0:
        return I(cos_enclosure(x.hi)[0], cos_enclosure(x.lo)[1])
    if x.hi <= 0:
        return cos_interval(-x)
    m = max(x.lo.copy_negate(), x.hi)
    return I(cos_enclosure(m)[0], Decimal(1))


def asin_interval(x: I) -> I:
    """Directed enclosure for asin(x) on [-0.65, 0.65], invariant to ambient Decimal precision."""
    if x.lo >= 0:
        return I(asin_enclosure(x.lo)[0], asin_enclosure(x.hi)[1])
    if x.hi <= 0:
        return -asin_interval(-x)
    return I(asin_enclosure(x.lo.copy_negate())[1].copy_negate(), asin_enclosure(x.hi)[1])


class DirectedDecimalOps:
    """Fast explicit-Context directed Decimal interval primitives on (lo, hi) tuples.

    Completely ignores the thread-local Decimal context (immune to low ambient
    precision) while using explicit C `_decimal` Context objects with sign-dispatched
    interval multiplication (exact bit-for-bit directed rounding at `precision` digits).
    """

    def __init__(self, precision: int):
        self.precision = precision
        self.ctx_lo = Context(prec=precision, rounding=ROUND_FLOOR)
        self.ctx_hi = Context(prec=precision, rounding=ROUND_CEILING)
        self.ctx_ne = Context(prec=precision, rounding=ROUND_HALF_EVEN)

    def add(self, a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
        return (self.ctx_lo.add(a[0], b[0]), self.ctx_hi.add(a[1], b[1]))

    def sub(self, a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
        return (self.ctx_lo.subtract(a[0], b[1]), self.ctx_hi.subtract(a[1], b[0]))

    def mul(self, a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
        al, ah = a
        bl, bh = b
        ml, mh = self.ctx_lo.multiply, self.ctx_hi.multiply
        if al >= 0:
            if bl >= 0:
                return (ml(al, bl), mh(ah, bh))
            if bh <= 0:
                return (ml(ah, bl), mh(al, bh))
            return (ml(ah, bl), mh(ah, bh))
        if ah <= 0:
            if bl >= 0:
                return (ml(al, bh), mh(ah, bl))
            if bh <= 0:
                return (ml(ah, bh), mh(al, bl))
            return (ml(al, bh), mh(al, bl))
        if bl >= 0:
            return (ml(al, bh), mh(ah, bh))
        if bh <= 0:
            return (ml(ah, bl), mh(al, bl))
        return (min(ml(al, bh), ml(ah, bl)), max(mh(al, bl), mh(ah, bh)))

    def sq(self, a: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
        al, ah = a
        ml, mh = self.ctx_lo.multiply, self.ctx_hi.multiply
        if al >= 0:
            return (ml(al, al), mh(ah, ah))
        if ah <= 0:
            return (ml(ah, ah), mh(al, al))
        return (Decimal(0), max(mh(al, al), mh(ah, ah)))

    def div(self, a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
        bl, bh = b
        if bl <= 0 <= bh:
            raise ValueError("division interval contains zero")
        inv = (self.ctx_lo.divide(Decimal(1), bh), self.ctx_hi.divide(Decimal(1), bl))
        return self.mul(a, inv)

    def sqrt(self, a: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
        al, ah = a
        if al < 0:
            raise ValueError("square root interval is not nonnegative")
        cne = self.ctx_ne
        r_lo = Decimal(0) if al == 0 else max(Decimal(0), cne.next_minus(cne.sqrt(al)))
        r_hi = Decimal(0) if ah == 0 else cne.next_plus(cne.sqrt(ah))
        return (r_lo, r_hi)


def poly_mul(a: list[I], b: list[I]) -> list[I]:
    out = [I.point(0) for _ in range(len(a) + len(b) - 1)]
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] = out[i + j] + ai * bj
    return out


def poly_add(a: list[I], b: list[I], sign: int = 1) -> list[I]:
    n = max(len(a), len(b))
    out = [I.point(0) for _ in range(n)]
    for i, ai in enumerate(a):
        out[i] = out[i] + ai
    for i, bi in enumerate(b):
        out[i] = out[i] + (bi if sign >= 0 else -bi)
    return out


def poly_deriv(a: list[I]) -> list[I]:
    if len(a) <= 1:
        return [I.point(0)]
    return [I.point(i) * a[i] for i in range(1, len(a))]


def vec_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_scale(a, c: I):
    return (a[0] * c, a[1] * c, a[2] * c)


def vec_norm2(a) -> I:
    return a[0].square() + a[1].square() + a[2].square()


def ez_cross(a):
    """Exact cross product e_z x a = (-a_y, a_x, 0)."""
    return (-a[1], a[0], I.point(0))


def mat3x2_op_norm(c0, c1) -> I:
    """Exact operator norm (largest singular value) of a 3x2 matrix [c0, c1]."""
    g00 = vec_norm2(c0)
    g01 = vec_dot(c0, c1)
    g11 = vec_norm2(c1)
    disc = (g00 - g11).square() + 4 * g01.square()
    lam_max = (g00 + g11 + disc.sqrt()) / 2
    return lam_max.sqrt()


def hull_iv(a: I, b: I) -> I:
    return I(min(a.lo, b.lo), max(a.hi, b.hi))


def hull_vec(a, b):
    return tuple(hull_iv(x, y) for x, y in zip(a, b))


def rot_z_vec(v, c: I, s: I):
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def intersect_iv(a: I, b: I) -> I:
    lo = max(a.lo, b.lo)
    hi = min(a.hi, b.hi)
    if lo > hi:
        raise AssertionError(f"Disjoint interval intersection: {a} vs {b}")
    return I(lo, hi)


def intersect_vec(a, b):
    return tuple(intersect_iv(x, y) for x, y in zip(a, b))


def centered_scalar(val_mid: I, deriv_s: I, deriv_q: I, ds: I, dq: I) -> I:
    rad_iv = I.point(deriv_s.absolute().hi) * ds + I.point(deriv_q.absolute().hi) * dq
    return val_mid + I(rad_iv.hi.copy_negate(), rad_iv.hi)


def centered_vec(val_mid, deriv_s, deriv_t, ds: I, dt: I):
    """Exact MVT centered-form enclosure: f(S, T) subset f(s_c, t_c) + [-rad, +rad],
    strictly monotone under dyadic subdivision."""
    out = []
    for vm, fs, ft in zip(val_mid, deriv_s, deriv_t):
        rad_iv = I.point(fs.absolute().hi) * ds + I.point(ft.absolute().hi) * dt
        out.append(vm + I(rad_iv.hi.copy_negate(), rad_iv.hi))
    return tuple(out)


def base_model(precision: int = 80) -> dict:
    """Construct exact Pentakis constants, canonical vertices, and C^1 polynomial tables."""
    iv.PRECISION = precision
    pi = I.point(v1.pi_bounds(precision))
    r3 = I.point(3).sqrt()
    r5 = I.point(5).sqrt()
    c_ba = ((5 + 2 * r5) / 15).sqrt()
    c_ac = r5 / 3
    sin_th = (1 - c_ba.square()).sqrt()
    c36 = (r5 + 1) / 4
    s36 = ((5 - r5) / 8).sqrt()
    c72 = (r5 - 1) / 4
    s72 = ((5 + r5) / 8).sqrt()
    tan36 = (5 - 2 * r5).sqrt()
    a0 = pi / 15
    jac_exact = 4 * a0 / r3

    denom_ba = 1 - c_ba.square()
    lam_ac = c_ba / (1 + c_ac)
    mu_a = (c_ac - c_ba.square()) / denom_ba
    mu_b = c_ba * (1 - c_ac) / denom_ba

    B = (I.point(0), I.point(0), I.point(1))
    A = (sin_th * c36, -(sin_th * s36), c_ba)
    C = (sin_th * c36, sin_th * s36, c_ba)
    E_sum = (sin_th * c36, I.point(0), c_ba)
    E_diff = (I.point(0), sin_th * s36, I.point(0))

    ac_cr = vec_cross(A, C)
    n_ac = vec_scale(ac_cr, I.point(1) / vec_norm(ac_cr))
    ba_cr = vec_cross(B, A)
    n_ba = vec_scale(ba_cr, I.point(1) / vec_norm(ba_cr))

    th = [I.from_fraction(Fraction(n, SMOOTH_CATALAN_DENOMINATOR)) for n in SMOOTH_CATALAN_NUMERATORS]
    (
        e00, e10, e20,
        e01, e11, e21,
        e02, e12,
        p1, p2, p3,
        r00, r10, r20, r01, r11, r02,
    ) = th

    eta_c = [
        [e00, e01, e02],
        [e10, e11, e12],
        [e20, e21, I.point(0)],
    ]

    eta11 = e00 + e10 + e20
    eta_s11 = e10 + 2 * e20
    eta_q11 = -(e01 + e11 + e21)
    alpha_q11_ac = 2 * mu_b * (eta11 + 4 * eta_q11 - eta_s11)
    p0 = (
        2 * mu_b * eta_s11
        - mu_b * (1 + 2 * eta11) * (4 * (1 + mu_a) * eta11 - (1 - 2 * mu_a))
        - 4 * alpha_q11_ac
    )

    psi_s = [
        p0 + p1 + p2 + p3,
        -p1 - 2 * p2 - 3 * p3,
        p2 + 3 * p3,
        -p3,
    ]
    oms_psi = poly_mul([I.point(1), I.point(-1)], psi_s)
    alpha_e = poly_add([2 * mu_b * (1 + 2 * e00), 4 * mu_b * e10, 4 * mu_b * e20], oms_psi)
    alpha_e_s = poly_deriv(alpha_e)
    term1 = [I.point(0)] + poly_add(alpha_e_s, psi_s, -1)
    bracket = [4 * (1 + mu_a) * e00 - (1 - 2 * mu_a), 4 * (1 + mu_a) * e10, 4 * (1 + mu_a) * e20]
    term2 = poly_mul(alpha_e, bracket)
    alpha_q_ba = [x / 8 for x in poly_add(term1, term2, -1)]

    eta1 = [eta11, e01 + e11 + e21, e02 + e12]
    eta1_omq = [e01 + e11 + e21, 2 * (e02 + e12)]
    eta_s1 = [e10 + 2 * e20, e11 + 2 * e21, e12]
    p_a = poly_mul([I.point(2), I.point(-1)], eta1)
    two_omq_d = poly_mul([I.point(2), I.point(-2)], eta1_omq)
    alpha_ac = [I.point(0)] * 4
    alpha_ac[0] = 2 * mu_b * (1 + p_a[0])
    for j in range(1, 4):
        alpha_ac[j] = 2 * mu_b * (p_a[j] + eta_s1[j - 1] + two_omq_d[j - 1])
    delta_ac_1_check = alpha_ac[1] + alpha_q11_ac
    if not (delta_ac_1_check.lo <= 0 <= delta_ac_1_check.hi):
        raise AssertionError("delta_ac linear corner cancellation failed")
    delta_ac = [I.point(0), I.point(0), alpha_ac[2], alpha_ac[3]]

    at_c = [[I.point(0) for _ in range(5)] for _ in range(7)]
    for i, val in enumerate(alpha_e):
        at_c[i][0] = at_c[i][0] + val
    for i, val in enumerate(alpha_q_ba):
        at_c[i][1] = at_c[i][1] - val
    for j, val in enumerate(delta_ac):
        at_c[1][j] = at_c[1][j] + val
    for i, val in enumerate(poly_mul([I.point(1), I.point(-1)], [r00, r10, r20])):
        at_c[i][2] = at_c[i][2] + val
    for i, val in enumerate(poly_mul([I.point(1), I.point(-1)], [r01, r11])):
        at_c[i][3] = at_c[i][3] + val
    at_c[0][4] = at_c[0][4] + r02
    at_c[1][4] = at_c[1][4] - r02

    return dict(
        precision=precision,
        pi=pi, r3=r3, r5=r5, c_ba=c_ba, c_ac=c_ac, sin_th=sin_th,
        c36=c36, s36=s36, c72=c72, s72=s72, tan36=tan36, a0=a0, jac_exact=jac_exact,
        lam_ac=lam_ac, mu_a=mu_a, mu_b=mu_b,
        B=B, A=A, C=C, E_sum=E_sum, E_diff=E_diff,
        n_ac=n_ac, n_ba=n_ba, ac_cross_norm=vec_norm(ac_cr), ba_cross_norm=vec_norm(ba_cr),
        eta_c=eta_c, at_c=at_c, two_over_r3=2 / r3, four_over_r3=4 / r3,
        half_r3=r3 / 2,
        four_thirds=I.from_fraction(Fraction(4, 3)),
        six_fifths=I.from_fraction(Fraction(6, 5)),
        half=I.from_fraction(Fraction(1, 2)),
    )


def eval_biv_2(table: list[list[I]], s: I, omq: I):
    """Horner evaluation of bivariate polynomial sum_{i,j} table[i][j] s^i omq^j
    and all partial derivatives up to order 2 in (s, omq)."""
    f = fs = fss = fq = fsq = fqq = I.point(0)
    for row in reversed(table):
        v = v1 = v2 = I.point(0)
        for coeff in reversed(row):
            v2 = v2 * omq + 2 * v1
            v1 = v1 * omq + v
            v = v * omq + coeff
        fss = fss * s + 2 * fs
        fs = fs * s + f
        f = f * s + v
        fsq = fsq * s + fq
        fq = fq * s + v1
        fqq = fqq * s + v2
    return f, fs, fq, fss, fsq, fqq


def eval_biv_2_tight(table: list[list[I]], S: I, omq: I):
    """Exact MVT-tightened Horner evaluation of bivariate polynomial and all
    partial derivatives up to order 2 on box S x omq."""
    f, fs, fq, fss, fsq, fqq = eval_biv_2(table, S, omq)
    if S.hi > S.lo or omq.hi > omq.lo:
        s_mid = (I.point(S.lo) + I.point(S.hi)) / 2
        q_mid = (I.point(omq.lo) + I.point(omq.hi)) / 2
        ds = I(Decimal(0), max((I.point(S.hi) - s_mid).hi, (s_mid - I.point(S.lo)).hi))
        dq = I(Decimal(0), max((I.point(omq.hi) - q_mid).hi, (q_mid - I.point(omq.lo)).hi))
        fm, fsm, fqm, _, _, _ = eval_biv_2(table, s_mid, q_mid)
        fs = intersect_iv(fs, centered_scalar(fsm, fss, fsq, ds, dq))
        fq = intersect_iv(fq, centered_scalar(fqm, fsq, fqq, ds, dq))
        f = intersect_iv(f, centered_scalar(fm, fs, fq, ds, dq))
    return f, fs, fq, fss, fsq, fqq


def eval_point_full(s_pt: I, t_pt: I, model: dict, include_cone_derivs: bool = False):
    """Exact point-interval evaluation of (Phi, Jx, Jy, smin, smax, kappa, J, op_bound)."""
    B, E_sum, E_diff = model["B"], model["E_sum"], model["E_diff"]
    t2 = t_pt.square()
    omq = 1 - t2
    oms = 1 - s_pt
    eta, eta_s, eta_omq, eta_ss, eta_somq, eta_omq2 = eval_biv_2(model["eta_c"], s_pt, omq)
    at, at_s, at_omq, at_ss, at_somq, at_omq2 = eval_biv_2(model["at_c"], s_pt, omq)

    alpha = oms * at
    alpha_s = -at + oms * at_s
    alpha_ss = -2 * at_s + oms * at_ss
    alpha_t = -2 * t_pt * oms * at_omq
    alpha_st = 2 * t_pt * (at_omq - oms * at_somq)
    alpha_tt = oms * (-2 * at_omq + 4 * t2 * at_omq2)

    sig = 1 + omq * eta
    sig_s = omq * eta_s
    sig_ss = omq * eta_ss
    g1 = eta + omq * eta_omq
    g1_s = eta_s + omq * eta_somq
    g2 = 2 * eta_omq + omq * eta_omq2
    sig_t = -2 * t_pt * g1
    sig_st = -2 * t_pt * g1_s
    sig_tt = -2 * g1 + 4 * t2 * g2

    V = vec_add(vec_scale(E_sum, sig), vec_scale(E_diff, t_pt))
    V_s = vec_scale(E_sum, sig_s)
    V_ss = vec_scale(E_sum, sig_ss)
    V_t = vec_add(vec_scale(E_sum, sig_t), E_diff)
    V_st = vec_scale(E_sum, sig_st)
    V_tt = vec_scale(E_sum, sig_tt)

    P = vec_add(vec_scale(B, alpha), vec_scale(V, s_pt))
    P_s = vec_add(vec_add(vec_scale(B, alpha_s), V), vec_scale(V_s, s_pt))
    P_t = vec_add(vec_scale(B, alpha_t), vec_scale(V_t, s_pt))
    P_ss = vec_add(vec_add(vec_scale(B, alpha_ss), vec_scale(V_s, I.point(2))), vec_scale(V_ss, s_pt))
    P_st = vec_add(vec_add(vec_scale(B, alpha_st), V_t), vec_scale(V_st, s_pt))

    r2 = vec_norm2(P)
    r = r2.sqrt()
    inv_r = I.point(1) / r
    inv_r3 = inv_r / r2
    Phi = vec_scale(P, inv_r)

    BV = vec_dot(B, V)
    VV = vec_norm2(V)
    M = vec_sub(vec_scale(B, alpha * BV + s_pt * VV), vec_scale(V, alpha + s_pt * BV))
    lam_s = vec_dot(P_s, Phi) * inv_r
    lam_t = vec_dot(P_t, Phi) * inv_r

    U1 = vec_scale(vec_sub(P_s, vec_scale(Phi, vec_dot(P_s, Phi))), inv_r)
    U2 = vec_add(
        vec_scale(M, alpha_t * inv_r3),
        vec_scale(vec_sub(V_t, vec_scale(Phi, vec_dot(V_t, Phi))), inv_r),
    )
    U1_s = vec_sub(
        vec_sub(vec_scale(vec_sub(P_ss, vec_scale(Phi, vec_dot(P_ss, Phi))), inv_r), vec_scale(U1, 2 * lam_s)),
        vec_scale(Phi, vec_norm2(U1)),
    )
    U1_t = vec_sub(
        vec_sub(
            vec_sub(vec_scale(vec_sub(P_st, vec_scale(Phi, vec_dot(P_st, Phi))), inv_r), vec_scale(U1, lam_t)),
            vec_scale(U2, s_pt * lam_s),
        ),
        vec_scale(Phi, s_pt * vec_dot(U1, U2)),
    )
    U2_t = vec_sub(
        vec_sub(
            vec_add(
                vec_scale(M, alpha_tt * inv_r3),
                vec_scale(vec_sub(V_tt, vec_scale(Phi, vec_dot(V_tt, Phi))), inv_r),
            ),
            vec_scale(U2, 2 * lam_t),
        ),
        vec_scale(Phi, s_pt * vec_norm2(U2)),
    )

    Jx = vec_scale(vec_sub(U1, vec_scale(U2, t_pt)), model["two_over_r3"])
    Jy = vec_scale(U2, I.point(2))
    g00 = vec_norm2(Jx)
    g01 = vec_dot(Jx, Jy)
    g11 = vec_norm2(Jy)
    smin, smax = gram_singular_values(g00, g01, g11)
    J = (g00 * g11 - g01.square()).sqrt()
    kappa = smax / smin

    a = vec_scale(
        vec_add(
            vec_sub(vec_scale(U1_s, s_pt), vec_scale(U1_t, 2 * t_pt)),
            vec_add(vec_scale(U2, 2 * t_pt), vec_scale(U2_t, t2)),
        ),
        model["four_thirds"],
    )
    b = vec_scale(vec_sub(vec_sub(U1_t, U2), vec_scale(U2_t, t_pt)), model["four_over_r3"])
    c = vec_scale(U2_t, I.point(4))
    sum_ac = vec_add(a, c)
    diff_ac = vec_sub(a, c)
    op_bound = vec_norm(sum_ac) / 2 + (vec_norm2(diff_ac) / 4 + vec_norm2(b)).sqrt()

    out = dict(Phi=Phi, Jx=Jx, Jy=Jy, smin=smin, smax=smax, kappa=kappa, J=J, op_bound=op_bound)
    if include_cone_derivs:
        BVs = vec_dot(B, V_s)
        VVs = vec_dot(V, V_s)
        M_s = vec_sub(
            vec_sub(
                vec_scale(B, alpha_s * BV + alpha * BVs + VV + 2 * s_pt * VVs),
                vec_scale(V, alpha_s + BV + s_pt * BVs),
            ),
            vec_scale(V_s, alpha + s_pt * BV),
        )
        term_m = vec_scale(M, alpha_t * inv_r3)
        dterm_m = vec_sub(
            vec_scale(vec_add(vec_scale(M, alpha_st), vec_scale(M_s, alpha_t)), inv_r3),
            vec_scale(term_m, 3 * lam_s),
        )
        Vt_dot_Phi = vec_dot(V_t, Phi)
        Vt_perp_r = vec_scale(vec_sub(V_t, vec_scale(Phi, Vt_dot_Phi)), inv_r)
        dterm_v = vec_sub(
            vec_sub(
                vec_scale(vec_sub(V_st, vec_scale(Phi, vec_dot(V_st, Phi))), inv_r),
                vec_scale(Vt_perp_r, lam_s),
            ),
            vec_scale(vec_add(vec_scale(Phi, vec_dot(V_t, U1)), vec_scale(U1, Vt_dot_Phi)), inv_r),
        )
        U2_s = vec_add(dterm_m, dterm_v)
        Jx_s = vec_scale(vec_sub(U1_s, vec_scale(U2_s, t_pt)), model["two_over_r3"])
        Jy_s = vec_scale(U2_s, I.point(2))
        neg_half_t = -t_pt * model["half"]
        Cx = vec_sub(
            vec_add(vec_add(vec_scale(a, neg_half_t), vec_scale(b, model["half_r3"])), Jy),
            vec_scale(ez_cross(Jx), model["six_fifths"]),
        )
        Cy = vec_sub(
            vec_sub(vec_add(vec_scale(b, neg_half_t), vec_scale(c, model["half_r3"])), Jx),
            vec_scale(ez_cross(Jy), model["six_fifths"]),
        )
        out.update(Jx_s=Jx_s, Jy_s=Jy_s, Cx=Cx, Cy=Cy, rad_op=mat3x2_op_norm(Jx_s, Jy_s), corot_op=mat3x2_op_norm(Cx, Cy))
    return out


def eval_box_full(S: I, T: I, model: dict):
    """Evaluate exact non-singular Phi, weight positivity, Jacobian, singular values,
    J, orientation, scaled Hessian ||s * D^2 Phi||_op, radial Jacobian derivative
    ||d(dPhi)/ds||_op, and co-rotating angular derivative ||C(s,t)||_op over
    box S x T subset [0, 1] x [0, 1].
    Returns None if positivity, positive definiteness, or orientation is unresolved."""
    B, E_sum, E_diff = model["B"], model["E_sum"], model["E_diff"]
    t2 = T.square()
    omq = 1 - t2
    oms = 1 - S

    eta, eta_s, eta_omq, eta_ss, eta_somq, eta_omq2 = eval_biv_2_tight(model["eta_c"], S, omq)
    at, at_s, at_omq, at_ss, at_somq, at_omq2 = eval_biv_2_tight(model["at_c"], S, omq)

    # Strictly positive barycentric weight factors for global homeomorphism:
    # P(u, v, w) = u * at * B + v * (1 + (1 + t)*eta) * A + w * (1 + (1 - t)*eta) * C.
    w_a_factor = 1 + (1 + T) * eta
    w_c_factor = 1 + (1 - T) * eta
    if at.lo <= 0 or w_a_factor.lo <= 0 or w_c_factor.lo <= 0:
        return None

    alpha = oms * at
    alpha_s = -at + oms * at_s
    alpha_ss = -2 * at_s + oms * at_ss
    alpha_t = -2 * T * oms * at_omq
    alpha_st = 2 * T * (at_omq - oms * at_somq)
    alpha_tt = oms * (-2 * at_omq + 4 * t2 * at_omq2)

    sig = 1 + omq * eta
    sig_s = omq * eta_s
    sig_ss = omq * eta_ss
    g1 = eta + omq * eta_omq
    g1_s = eta_s + omq * eta_somq
    g2 = 2 * eta_omq + omq * eta_omq2
    sig_t = -2 * T * g1
    sig_st = -2 * T * g1_s
    sig_tt = -2 * g1 + 4 * t2 * g2

    V = vec_add(vec_scale(E_sum, sig), vec_scale(E_diff, T))
    V_s = vec_scale(E_sum, sig_s)
    V_ss = vec_scale(E_sum, sig_ss)
    V_t = vec_add(vec_scale(E_sum, sig_t), E_diff)
    V_st = vec_scale(E_sum, sig_st)
    V_tt = vec_scale(E_sum, sig_tt)

    P = vec_add(vec_scale(B, alpha), vec_scale(V, S))
    P_s = vec_add(vec_add(vec_scale(B, alpha_s), V), vec_scale(V_s, S))
    P_t = vec_add(vec_scale(B, alpha_t), vec_scale(V_t, S))
    P_ss = vec_add(vec_add(vec_scale(B, alpha_ss), vec_scale(V_s, I.point(2))), vec_scale(V_ss, S))
    P_st = vec_add(vec_add(vec_scale(B, alpha_st), V_t), vec_scale(V_st, S))

    r2 = vec_norm2(P)
    if r2.lo <= 0:
        return None
    r = r2.sqrt()
    inv_r = I.point(1) / r
    inv_r3 = inv_r / r2
    Phi = vec_scale(P, inv_r)

    BV = vec_dot(B, V)
    VV = vec_norm2(V)
    M = vec_sub(vec_scale(B, alpha * BV + S * VV), vec_scale(V, alpha + S * BV))
    lam_s = vec_dot(P_s, Phi) * inv_r
    lam_t = vec_dot(P_t, Phi) * inv_r

    U1 = vec_scale(vec_sub(P_s, vec_scale(Phi, vec_dot(P_s, Phi))), inv_r)
    U2 = vec_add(
        vec_scale(M, alpha_t * inv_r3),
        vec_scale(vec_sub(V_t, vec_scale(Phi, vec_dot(V_t, Phi))), inv_r),
    )

    U1_s = vec_sub(
        vec_sub(vec_scale(vec_sub(P_ss, vec_scale(Phi, vec_dot(P_ss, Phi))), inv_r), vec_scale(U1, 2 * lam_s)),
        vec_scale(Phi, vec_norm2(U1)),
    )
    U1_t = vec_sub(
        vec_sub(
            vec_sub(vec_scale(vec_sub(P_st, vec_scale(Phi, vec_dot(P_st, Phi))), inv_r), vec_scale(U1, lam_t)),
            vec_scale(U2, S * lam_s),
        ),
        vec_scale(Phi, S * vec_dot(U1, U2)),
    )
    U2_t = vec_sub(
        vec_sub(
            vec_add(
                vec_scale(M, alpha_tt * inv_r3),
                vec_scale(vec_sub(V_tt, vec_scale(Phi, vec_dot(V_tt, Phi))), inv_r),
            ),
            vec_scale(U2, 2 * lam_t),
        ),
        vec_scale(Phi, S * vec_norm2(U2)),
    )

    BVs = vec_dot(B, V_s)
    VVs = vec_dot(V, V_s)
    M_s = vec_sub(
        vec_sub(
            vec_scale(B, alpha_s * BV + alpha * BVs + VV + 2 * S * VVs),
            vec_scale(V, alpha_s + BV + S * BVs),
        ),
        vec_scale(V_s, alpha + S * BV),
    )
    term_m = vec_scale(M, alpha_t * inv_r3)
    dterm_m = vec_sub(
        vec_scale(vec_add(vec_scale(M, alpha_st), vec_scale(M_s, alpha_t)), inv_r3),
        vec_scale(term_m, 3 * lam_s),
    )
    Vt_dot_Phi = vec_dot(V_t, Phi)
    Vt_perp_r = vec_scale(vec_sub(V_t, vec_scale(Phi, Vt_dot_Phi)), inv_r)
    dterm_v = vec_sub(
        vec_sub(
            vec_scale(vec_sub(V_st, vec_scale(Phi, vec_dot(V_st, Phi))), inv_r),
            vec_scale(Vt_perp_r, lam_s),
        ),
        vec_scale(vec_add(vec_scale(Phi, vec_dot(V_t, U1)), vec_scale(U1, Vt_dot_Phi)), inv_r),
    )
    U2_s = vec_add(dterm_m, dterm_v)

    Jx_raw = vec_scale(vec_sub(U1, vec_scale(U2, T)), model["two_over_r3"])
    Jy_raw = vec_scale(U2, I.point(2))
    Jx_s = vec_scale(vec_sub(U1_s, vec_scale(U2_s, T)), model["two_over_r3"])
    Jy_s = vec_scale(U2_s, I.point(2))
    mid_pt = None

    if S.hi > S.lo or T.hi > T.lo:
        s_mid = (I.point(S.lo) + I.point(S.hi)) / 2
        t_mid = (I.point(T.lo) + I.point(T.hi)) / 2
        ds_use = I(Decimal(0), max((I.point(S.hi) - s_mid).hi, (s_mid - I.point(S.lo)).hi))
        dt_use = I(Decimal(0), max((I.point(T.hi) - t_mid).hi, (t_mid - I.point(T.lo)).hi))
        mid_pt = eval_point_full(s_mid, t_mid, model)
        Jx_t = vec_scale(vec_sub(vec_sub(U1_t, U2), vec_scale(U2_t, T)), model["two_over_r3"])
        Jy_t = vec_scale(U2_t, I.point(2))
        Phi = intersect_vec(Phi, centered_vec(mid_pt["Phi"], U1, vec_scale(U2, S), ds_use, dt_use))
        Jx = intersect_vec(Jx_raw, centered_vec(mid_pt["Jx"], Jx_s, Jx_t, ds_use, dt_use))
        Jy = intersect_vec(Jy_raw, centered_vec(mid_pt["Jy"], Jy_s, Jy_t, ds_use, dt_use))
        U2 = intersect_vec(U2, vec_scale(Jy, model["half"]))
        U1 = intersect_vec(U1, vec_add(vec_scale(Jx, model["r3"] / 2), vec_scale(U2, T)))
    else:
        Jx = Jx_raw
        Jy = Jy_raw

    orient = vec_dot(Phi, vec_cross(Jx, Jy))
    if orient.lo <= 0:
        return None
    g00 = vec_norm2(Jx)
    g01 = vec_dot(Jx, Jy)
    g11 = vec_norm2(Jy)
    det_g = g00 * g11 - g01.square()
    if det_g.lo <= 0:
        return None
    smin, smax = gram_singular_values(g00, g01, g11)
    J = det_g.sqrt()
    kappa = smax / smin

    a = vec_scale(
        vec_add(
            vec_sub(vec_scale(U1_s, S), vec_scale(U1_t, 2 * T)),
            vec_add(vec_scale(U2, 2 * T), vec_scale(U2_t, t2)),
        ),
        model["four_thirds"],
    )
    b = vec_scale(vec_sub(vec_sub(U1_t, U2), vec_scale(U2_t, T)), model["four_over_r3"])
    b_alt = vec_scale(vec_sub(vec_scale(U2_s, S), vec_scale(U2_t, T)), model["four_over_r3"])
    for c1, c2 in zip(b, b_alt):
        if c1.hi < c2.lo or c2.hi < c1.lo:
            raise AssertionError("Mixed partial symmetry check failed")
    b_tight = tuple(I(max(c1.lo, c2.lo), min(c1.hi, c2.hi)) for c1, c2 in zip(b, b_alt))
    c = vec_scale(U2_t, I.point(4))

    sum_ac = vec_add(a, c)
    diff_ac = vec_sub(a, c)
    op_bound = vec_norm(sum_ac) / 2 + (vec_norm2(diff_ac) / 4 + vec_norm2(b_tight)).sqrt()

    rad_op = mat3x2_op_norm(Jx_s, Jy_s)
    neg_half_t = -T * model["half"]
    Cx = vec_sub(
        vec_add(vec_add(vec_scale(a, neg_half_t), vec_scale(b_tight, model["half_r3"])), Jy),
        vec_scale(ez_cross(Jx), model["six_fifths"]),
    )
    Cy = vec_sub(
        vec_sub(vec_add(vec_scale(b_tight, neg_half_t), vec_scale(c, model["half_r3"])), Jx),
        vec_scale(ez_cross(Jy), model["six_fifths"]),
    )
    corot_op = mat3x2_op_norm(Cx, Cy)

    return dict(
        Phi=Phi, Jx=Jx, Jy=Jy, r2=r2,
        at=at, w_a_factor=w_a_factor, w_c_factor=w_c_factor,
        smin=smin, smax=smax, kappa=kappa, J=J, orient=orient,
        op_bound=op_bound, rad_op=rad_op, corot_op=corot_op,
        mid=mid_pt,
    )


def certify_exact_c1_seams(model: dict, min_r2_lo: Decimal, precision: int = 80) -> dict:
    """Certify exact C^1 seam smoothness across all 90 Pentakis edges (AC, BA, BC)
    by proving every polynomial coefficient of the tangential normal-derivative
    numerator encloses 0 to < 10^-(precision-6), direct 3D Jacobian cross-checks,
    and exact conformality at the 20 degree-6 dodecahedral vertices A, C
    (establishing C^{1,1}_loc(P \\ V_12) everywhere outside the 12 apices B)."""
    lam_ac, mu_a, mu_b = model["lam_ac"], model["mu_a"], model["mu_b"]
    eta_c, at_c = model["eta_c"], model["at_c"]
    min_r2 = I.point(min_r2_lo)
    c1_tol = Decimal(10) ** (-(precision - 6))
    deg6_tol = Decimal(10) ** (-(precision - 10))

    corner_id = 4 * lam_ac * mu_b - 1
    if not (corner_id.lo <= 0 <= corner_id.hi):
        raise AssertionError("Corner identity 4*lam_ac*mu_b == 1 failed")

    # 1. Edge AC (s = 1, all omq = 1 - t^2 in [0, 1]).
    at1 = [sum((at_c[i][j] for i in range(7)), I.point(0)) for j in range(5)]
    eta1 = [sum((eta_c[i][j] for i in range(3)), I.point(0)) for j in range(3)]
    eta_s1 = [eta_c[1][j] + 2 * eta_c[2][j] for j in range(3)]
    eta_omq1 = [eta1[1], 2 * eta1[2]]
    rhs_ac = poly_add(
        [I.point(1)],
        poly_add(
            poly_mul([I.point(2), I.point(-1)], eta1),
            [I.point(0)] + poly_add(eta_s1, poly_mul([I.point(2), I.point(-2)], eta_omq1)),
        ),
    )
    F_ac = poly_add([2 * lam_ac * c for c in at1], rhs_ac, -1)
    for idx, coeff in enumerate(F_ac):
        if not (coeff.lo <= 0 <= coeff.hi):
            raise AssertionError(f"AC C^1 polynomial coefficient omq^{idx} does not contain 0: {coeff}")
    sum_abs_ac = sum((c.absolute() for c in F_ac), I.point(0))
    ac_uniform_bound = (model["two_over_r3"] * (model["ac_cross_norm"] / 2) * sum_abs_ac) / min_r2

    # 2. Edge BA (t = -1, omq = 0, all s in (0, 1]; and BC by t <-> -t symmetry).
    at0 = [at_c[i][0] for i in range(7)]
    at0_s = poly_deriv(at0)
    at1_omq = [at_c[i][1] for i in range(7)]
    eta0 = [eta_c[i][0] for i in range(3)]
    oms_p = [I.point(1), I.point(-1)]
    inner_s = poly_add(
        poly_add([-c for c in at0], poly_mul(oms_p, at0_s)),
        [mu_b * (4 * eta0[0] + 2), 4 * mu_b * eta0[1], 4 * mu_b * eta0[2]],
    )
    part1 = [I.point(0)] + inner_s
    part2 = [8 * c for c in poly_mul(oms_p, at1_omq)]
    br_ba = [4 * (1 + mu_a) * eta0[0] - (1 - 2 * mu_a), 4 * (1 + mu_a) * eta0[1], 4 * (1 + mu_a) * eta0[2]]
    part3 = poly_mul(poly_mul(oms_p, at0), br_ba)
    H_ba = poly_add(poly_add(part1, part2), part3, -1)
    for idx, coeff in enumerate(H_ba):
        if not (coeff.lo <= 0 <= coeff.hi):
            raise AssertionError(f"BA C^1 polynomial coefficient s^{idx} does not contain 0: {coeff}")
    sum_abs_ba = sum((c.absolute() for c in H_ba), I.point(0))
    ba_uniform_bound = ((I.point(1) / model["r3"]) * model["ba_cross_norm"] * sum_abs_ba) / min_r2

    if ac_uniform_bound.hi >= c1_tol or ba_uniform_bound.hi >= c1_tol:
        raise AssertionError(f"C^1 seam bounds not < {c1_tol}: AC={ac_uniform_bound}, BA={ba_uniform_bound}")

    # 3. Direct 3D point-interval Jacobian cross-check along AC (s=1) and BC (t=1).
    bc_cr = vec_cross(model["C"], model["B"])
    n_bc = vec_scale(bc_cr, I.point(1) / vec_norm(bc_cr))
    max_3d_ac = Decimal(0)
    max_3d_bc = Decimal(0)
    for num in (0, 1, 2, 3, 4):
        coord = I.from_fraction(Fraction(num, 4))
        res_ac = eval_box_full(I.point(1), coord, model)
        t_ac = vec_cross(model["n_ac"], res_ac["Phi"])
        tang_ac = vec_dot(vec_scale(res_ac["Jx"], I.point(-1)), t_ac)
        if not (tang_ac.lo <= 0 <= tang_ac.hi):
            raise AssertionError(f"3D AC C^1 point check failed at t={num}/4: {tang_ac}")
        max_3d_ac = max(max_3d_ac, tang_ac.absolute().hi)

        res_bc = eval_box_full(coord, I.point(1), model)
        d_bc = vec_sub(vec_scale(res_bc["Jx"], model["half"]), vec_scale(res_bc["Jy"], model["r3"] / 2))
        t_bc = vec_cross(n_bc, res_bc["Phi"])
        tang_bc = vec_dot(d_bc, t_bc)
        if not (tang_bc.lo <= 0 <= tang_bc.hi):
            raise AssertionError(f"3D BC C^1 point check failed at s={num}/4: {tang_bc}")
        max_3d_bc = max(max_3d_bc, tang_bc.absolute().hi)

    if max_3d_ac >= c1_tol or max_3d_bc >= c1_tol:
        raise AssertionError(f"3D point C^1 checks not < {c1_tol}: AC={max_3d_ac}, BC={max_3d_bc}")

    # 4. Exact conformality at degree-6 dodecahedral vertices A, C: (s, t) = (1, 1)
    #    (and (1, -1) by t <-> -t symmetry). Exact isotropic scale = (2/3)*(1 + 2*eta11) = 87/125 = 0.696.
    deg6 = eval_point_full(I.point(1), I.point(1), model)
    exact_scale = I.from_fraction(Fraction(87, 125))
    kappa_m1 = deg6["kappa"] - I.point(1)
    smin_res = (deg6["smin"] - exact_scale).absolute()
    smax_res = (deg6["smax"] - exact_scale).absolute()
    orth_res = vec_dot(deg6["Jx"], deg6["Jy"]).absolute()
    scale_res_hi = max(smin_res.hi, smax_res.hi)
    if kappa_m1.hi >= deg6_tol or scale_res_hi >= deg6_tol or orth_res.hi >= deg6_tol:
        raise AssertionError(
            f"Degree-6 vertex conformality failed: kappa-1={kappa_m1}, "
            f"scale_res={scale_res_hi}, orth_res={orth_res}"
        )

    return {
        "all_90_seams_exact_c1_certified": True,
        "all_20_degree6_vertices_exact_conformal_certified": True,
        "c1_1_loc_outside_12_apices_certified": True,
        "corner_60deg_compatibility_residual": corner_id.document(),
        "ac_polynomial_degree": len(F_ac) - 1,
        "ac_all_coefficients_contain_zero": True,
        "ac_uniform_tangential_derivative_bound": I(Decimal(0), ac_uniform_bound.hi).document(),
        "ba_bc_polynomial_degree": len(H_ba) - 1,
        "ba_bc_all_coefficients_contain_zero": True,
        "ba_bc_uniform_tangential_derivative_bound": I(Decimal(0), ba_uniform_bound.hi).document(),
        "direct_3d_point_check_max_ac": str(max_3d_ac),
        "direct_3d_point_check_max_ba_bc": str(max_3d_bc),
        "degree6_vertex_exact_isotropic_scale": "0.696",
        "degree6_vertex_kappa": deg6["kappa"].document(),
        "degree6_vertex_smin": deg6["smin"].document(),
        "degree6_vertex_smax": deg6["smax"].document(),
        "degree6_vertex_kappa_minus_1_upper": str(kappa_m1.hi),
        "degree6_vertex_scale_residual_upper": str(scale_res_hi),
        "degree6_vertex_orthogonality_residual_upper": str(orth_res.hi),
    }


def precompute_cone_vertex_poly(z: tuple[int, int], model: dict) -> dict:
    """Precompute exact polynomial representation of (Phi_z(h) - B) / h for z = (i, j)."""
    i, j = z
    k = i + j
    if k == 0:
        return dict(is_apex=True)
    t_frac = Fraction(j - i, k)
    omq_frac = Fraction(1) - t_frac * t_frac
    t_iv = I.from_fraction(t_frac)
    omq_iv = I.from_fraction(omq_frac)
    k_iv = I.point(k)

    eta_h = []
    k_pow = I.point(1)
    for row in model["eta_c"]:
        val = (row[2] * omq_iv + row[1]) * omq_iv + row[0]
        eta_h.append(val * k_pow)
        k_pow = k_pow * k_iv

    at_h = []
    k_pow = I.point(1)
    for row in model["at_c"]:
        val = (((row[4] * omq_iv + row[3]) * omq_iv + row[2]) * omq_iv + row[1]) * omq_iv + row[0]
        at_h.append(val * k_pow)
        k_pow = k_pow * k_iv

    alpha_h = poly_mul([I.point(1), -k_iv], at_h)
    a0 = alpha_h[0]
    if a0.lo <= 0:
        raise AssertionError(f"Non-positive apex weight a0 at z={z}")
    inv_a0 = I.point(1) / a0
    A1_over_a0 = [c * inv_a0 for c in alpha_h[1:]]

    sig_h = [I.point(1) + omq_iv * eta_h[0], omq_iv * eta_h[1], omq_iv * eta_h[2]]
    E_sum, E_diff, B = model["E_sum"], model["E_diff"], model["B"]
    V0 = vec_add(vec_scale(E_sum, sig_h[0]), vec_scale(E_diff, t_iv))
    k_over_a0 = k_iv * inv_a0

    U0 = vec_add(vec_scale(B, A1_over_a0[0]), vec_scale(V0, k_over_a0))
    BV0 = vec_dot(B, V0)
    Q0 = vec_scale(vec_sub(V0, vec_scale(B, BV0)), k_over_a0)
    D0 = 2 * vec_dot(B, U0)

    return dict(
        is_apex=False,
        U0=U0, Q0=Q0, D0=D0,
        U_rem_B=A1_over_a0[1:],
        U_rem_Esum=[k_over_a0 * sig_h[1], k_over_a0 * sig_h[2]],
        B=B, E_sum=E_sum,
    )


def eval_cone_split_Q(vdata: dict, h: I):
    if vdata["is_apex"]:
        z3 = (I.point(0), I.point(0), I.point(0))
        return z3, z3

    def horner(coeffs: list[I], x: I) -> I:
        acc = I.point(0)
        for c in reversed(coeffs):
            acc = acc * x + c
        return acc

    u_rem_b = horner(vdata["U_rem_B"], h)
    u_rem_e = horner(vdata["U_rem_Esum"], h)
    U_rem = vec_add(vec_scale(vdata["B"], u_rem_b), vec_scale(vdata["E_sum"], u_rem_e))
    U = vec_add(vdata["U0"], vec_scale(U_rem, h))

    D_rem = 2 * vec_dot(vdata["B"], U_rem) + vec_norm2(U)
    D = vdata["D0"] + h * D_rem
    rad = 1 + h * D
    if rad.lo <= 0:
        return None
    W = rad.sqrt()
    denom = W * (1 + W)

    term_u = vec_sub(vec_scale(U_rem, I.point(1) / W), vec_scale(vdata["U0"], D / denom))
    coeff_b = (2 * D_rem - vdata["D0"] * D * (2 + W) / (1 + W)) / (2 * denom)
    Delta_Q = vec_scale(vec_sub(term_u, vec_scale(vdata["B"], coeff_b)), h)
    return vdata["Q0"], Delta_Q


def eval_cone_triangle_raw(z0, z1, z2, h: I, vdata_map: dict):
    """Evaluate (min_dot, det_2d, det_3d) without raising so caller can split h if needed."""
    split = []
    for z in (z0, z1, z2):
        sp = eval_cone_split_Q(vdata_map[z], h)
        if sp is None:
            return None
        split.append(sp)
    q0_0, dq_0 = split[0]
    q0_1, dq_1 = split[1]
    q0_2, dq_2 = split[2]
    e01 = vec_add(vec_sub(q0_1, q0_0), vec_sub(dq_1, dq_0))
    e02 = vec_add(vec_sub(q0_2, q0_0), vec_sub(dq_2, dq_0))
    cross_012 = vec_cross(e01, e02)
    det_2d = cross_012[2]
    p0 = (
        h * (q0_0[0] + dq_0[0]),
        h * (q0_0[1] + dq_0[1]),
        I.point(1) + h * (q0_0[2] + dq_0[2]),
    )
    det_3d = vec_dot(p0, cross_012)
    min_lo = min_hi = None
    for idx in range(3):
        c0, dc = split[idx]
        a0, da = split[(idx + 1) % 3]
        b0, db = split[(idx + 2) % 3]
        ac = vec_add(vec_sub(a0, c0), vec_sub(da, dc))
        bc = vec_add(vec_sub(b0, c0), vec_sub(db, dc))
        d = vec_dot(ac, bc)
        min_lo = d.lo if min_lo is None else min(min_lo, d.lo)
        min_hi = d.hi if min_hi is None else min(min_hi, d.hi)
    return I(min_lo, min_hi), det_2d, det_3d


def certify_cone_triangle_on_h(z0, z1, z2, h_lo: Fraction, h_hi: Fraction, vdata_map: dict, depth: int = 0):
    """Recursively bisect [h_lo, h_hi] until positive 2D/3D orientation and strict acuteness hold."""
    h_iv = I(I.from_fraction(h_lo).lo, I.from_fraction(h_hi).hi)
    raw = eval_cone_triangle_raw(z0, z1, z2, h_iv, vdata_map)
    if raw is not None:
        d, det2d, det3d = raw
        if d.lo > 0 and det2d.lo > 0 and det3d.lo > 0:
            return d, det3d, 1
    if depth >= 6:
        raise AssertionError(f"Cone triangle {(z0, z1, z2)} failed certification on [{h_lo}, {h_hi}]")
    h_mid = (h_lo + h_hi) / 2
    d1, det1, n1 = certify_cone_triangle_on_h(z0, z1, z2, h_lo, h_mid, vdata_map, depth + 1)
    d2, det2, n2 = certify_cone_triangle_on_h(z0, z1, z2, h_mid, h_hi, vdata_map, depth + 1)
    return I(min(d1.lo, d2.lo), min(d1.hi, d2.hi)), I(min(det1.lo, det2.lo), min(det1.hi, det2.hi)), n1 + n2


def eval_unit_point(s: I, t: I, model: dict):
    if s.lo == 0 and s.hi == 0:
        return model["B"]
    omq = 1 - t.square()
    eta = I.point(0)
    for row in reversed(model["eta_c"]):
        eta = eta * s + ((row[2] * omq + row[1]) * omq + row[0])
    at = I.point(0)
    for row in reversed(model["at_c"]):
        at = at * s + ((((row[4] * omq + row[3]) * omq + row[2]) * omq + row[1]) * omq + row[0])
    alpha = (1 - s) * at
    sig = 1 + omq * eta
    V = vec_add(vec_scale(model["E_sum"], sig), vec_scale(model["E_diff"], t))
    P = vec_add(vec_scale(model["B"], alpha), vec_scale(V, s))
    return vec_scale(P, I.point(1) / vec_norm(P))


def eval_unit_point_on_frame(s: I, t: I, B_f, E_sum_f, E_diff_f, model: dict):
    """Evaluate exact SmoothCatalan map Phi_theta on an arbitrary congruent Pentakis root face."""
    if s.lo == 0 and s.hi == 0:
        return B_f
    omq = 1 - t.square()
    eta = I.point(0)
    for row in reversed(model["eta_c"]):
        eta = eta * s + ((row[2] * omq + row[1]) * omq + row[0])
    at = I.point(0)
    for row in reversed(model["at_c"]):
        at = at * s + ((((row[4] * omq + row[3]) * omq + row[2]) * omq + row[1]) * omq + row[0])
    alpha = (1 - s) * at
    sig = 1 + omq * eta
    V = vec_add(vec_scale(E_sum_f, sig), vec_scale(E_diff_f, t))
    P = vec_add(vec_scale(B_f, alpha), vec_scale(V, s))
    return vec_scale(P, I.point(1) / vec_norm(P))


def eval_finite_triangle(z0, z1, z2, n_div: int, model: dict, pt_cache: dict):
    def get_pt(z):
        key = (n_div, z)
        if key not in pt_cache:
            i, j = z
            s_int = i + j
            if s_int == 0:
                pt_cache[key] = model["B"]
            else:
                s_iv = I.from_fraction(Fraction(s_int, n_div))
                t_iv = I.from_fraction(Fraction(j - i, s_int))
                pt_cache[key] = eval_unit_point(s_iv, t_iv, model)
        return pt_cache[key]

    pts = [get_pt(z0), get_pt(z1), get_pt(z2)]
    orient_det = vec_dot(pts[0], vec_cross(pts[1], pts[2]))
    if orient_det.lo <= 0:
        raise AssertionError(f"Finite triangle {(z0, z1, z2)} at n_div={n_div} failed 3D orientation")

    min_dot_lo = min_dot_hi = None
    max_c2_lo = max_c2_hi = None
    min_cs_lo = min_cs_hi = None
    for idx in range(3):
        c = pts[idx]
        a = pts[(idx + 1) % 3]
        b = pts[(idx + 2) % 3]
        ac = vec_sub(a, c)
        bc = vec_sub(b, c)
        d = vec_dot(ac, bc)
        c_ac2 = vec_norm2(ac)
        c_bc2 = vec_norm2(bc)
        denom = (c_ac2 * (1 - c_ac2 / 4) * c_bc2 * (1 - c_bc2 / 4)).sqrt()
        cos_sph = (d - c_ac2 * c_bc2 / 4) / denom
        if cos_sph.lo <= Decimal("-0.5"):
            raise AssertionError(f"Finite triangle {(z0, z1, z2)} at n_div={n_div} angle not < 2*pi/3")
        min_dot_lo = d.lo if min_dot_lo is None else min(min_dot_lo, d.lo)
        min_dot_hi = d.hi if min_dot_hi is None else min(min_dot_hi, d.hi)
        max_c2_lo = c_ac2.lo if max_c2_lo is None else max(max_c2_lo, c_ac2.lo)
        max_c2_hi = c_ac2.hi if max_c2_hi is None else max(max_c2_hi, c_ac2.hi)
        min_cs_lo = cos_sph.lo if min_cs_lo is None else min(min_cs_lo, cos_sph.lo)
        min_cs_hi = cos_sph.hi if min_cs_hi is None else min(min_cs_hi, cos_sph.hi)
    return (
        I(min_dot_lo, min_dot_hi),
        I(max_c2_lo, max_c2_hi),
        orient_det,
        I(min_cs_lo, min_cs_hi),
    )


def certify_pentagon_cv_floors(model: dict, levels: tuple[int, ...] = PENTAGON_LEVELS) -> dict:
    """Certify exact Aperture-4 asymptotic pentagon area ratio b_inf, c_pent,
    and exact finite-level b_L and Cauchy-Schwarz CV floors CV_L for all `levels`
    using cancellation-free sin^2(rho_L) from the x, y components of Phi(2^-L, 1)."""
    pi, s36, tan36 = model["pi"], model["s36"], model["tan36"]
    sr_ba = model["sin_th"] / model["at_c"][0][0]
    b_inf_a4 = (75 * tan36 / (8 * pi)) * sr_ba.square()
    # sqrt(12 / 30) = sqrt(2 / 5)
    c_pent_a4 = I.from_fraction(Fraction(2, 5)).sqrt() * (I.point(1) - b_inf_a4)

    b_L_by_level = {}
    cv_floor_by_level = {}
    for L in levels:
        n_cells = 30 * (4 ** L) + 2
        h = I.point(1) / I.point(1 << L)
        phi = eval_unit_point(h, I.point(1), model)
        # Exact cancellation-free half-angle sin^2(rho_L) = (1 - cos(theta_L))/2
        # = (Phi_x^2 + Phi_y^2) / (2 * (1 + Phi_z)), zero 1 - cos cancellation.
        sin_rho_sq = (phi[0].square() + phi[1].square()) / (I.point(2) * (I.point(1) + phi[2]))
        cos_rho = (I.point(1) - sin_rho_sq).sqrt()
        E1 = pi / I.point(5) - asin_interval(s36 * cos_rho)
        b_L = (I.point(10) * E1) * I.point(n_cells) / (I.point(4) * pi)
        if b_L.lo <= 0 or b_L.hi >= Decimal(1):
            raise AssertionError(f"Pentagon normalized area b_{L}={b_L} outside (0, 1)")
        factor = I.from_fraction(Fraction(12, n_cells - 12)).sqrt()
        cv_floor = factor * (I.point(1) - b_L)
        b_L_by_level[f"L{L}"] = b_L.document()
        cv_floor_by_level[f"L{L}"] = cv_floor.document()

    return {
        "b_inf_a4": b_inf_a4.document(),
        "c_pent_asymptotic_a4": c_pent_a4.document(),
        "b_L_by_level_a4": b_L_by_level,
        "cv_floor_by_level_a4": cv_floor_by_level,
    }


def build_pentakis_seed_exact(model: dict) -> dict:
    """Construct the exact 60-face Pentakis Dodecahedron seed (matching
    `src/polyhedra.rs` and `src/analytic_base.rs::pentakis_seed`) in exact
    directed Decimal interval arithmetic and verify Gram + orientation congruence."""
    phi = (I.point(1) + model["r5"]) / 2
    zero = I.point(0)
    one = I.point(1)
    neg_one = I.point(-1)
    neg_phi = -phi
    raw_ico = (
        (neg_one, phi, zero), (one, phi, zero),
        (neg_one, neg_phi, zero), (one, neg_phi, zero),
        (zero, neg_one, phi), (zero, one, phi),
        (zero, neg_one, neg_phi), (zero, one, neg_phi),
        (phi, zero, neg_one), (phi, zero, one),
        (neg_phi, zero, neg_one), (neg_phi, zero, one),
    )

    def norm_v(v):
        return vec_scale(v, one / vec_norm(v))

    ico_verts = [norm_v(v) for v in raw_ico]
    ico_faces = (
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    )

    def build_adjacency(faces):
        emap = {}
        for fi, f in enumerate(faces):
            for axis in range(3):
                key = (f[(axis + 1) % 3], f[(axis + 2) % 3])
                if key in emap:
                    raise AssertionError(f"Duplicate directed edge {key}")
                emap[key] = (fi, axis)
        adj = []
        for fi, f in enumerate(faces):
            row = []
            for axis in range(3):
                rev = (f[(axis + 2) % 3], f[(axis + 1) % 3])
                row.append(emap[rev])
            adj.append(tuple(row))
        # Verify strict involution on all half-edges.
        for fi, row in enumerate(adj):
            for axis, (g, j) in enumerate(row):
                if adj[g][j] != (fi, axis):
                    raise AssertionError(f"Adjacency not an involution at ({fi}, {axis})")
        return tuple(adj)

    ico_adj = build_adjacency(ico_faces)
    pent_verts = list(ico_verts) + [
        norm_v(vec_add(vec_add(ico_verts[a], ico_verts[b]), ico_verts[c]))
        for a, b, c in ico_faces
    ]
    pent_faces = []
    for p, f in enumerate(ico_faces):
        for e in range(3):
            g, _ = ico_adj[p][(e + 2) % 3]
            pent_faces.append((f[e], 12 + g, 12 + p))
    pent_faces = tuple(pent_faces)
    base_adj = build_adjacency(pent_faces)
    if len(pent_verts) != 32 or len(pent_faces) != 60:
        raise AssertionError("Pentakis seed vertex/face count mismatch")

    c_ba, c_ac, half = model["c_ba"], model["c_ac"], model["half"]
    frames = []
    for fi, (ib, ia, ic) in enumerate(pent_faces):
        B_f, A_f, C_f = pent_verts[ib], pent_verts[ia], pent_verts[ic]
        d_ba = vec_dot(B_f, A_f)
        d_bc = vec_dot(B_f, C_f)
        d_ac = vec_dot(A_f, C_f)
        orient = vec_dot(B_f, vec_cross(A_f, C_f))
        if d_ba.hi < c_ba.lo or d_ba.lo > c_ba.hi:
            raise AssertionError(f"Pentakis face {fi} B.A mismatch")
        if d_bc.hi < c_ba.lo or d_bc.lo > c_ba.hi:
            raise AssertionError(f"Pentakis face {fi} B.C mismatch")
        if d_ac.hi < c_ac.lo or d_ac.lo > c_ac.hi:
            raise AssertionError(f"Pentakis face {fi} A.C mismatch")
        if orient.lo <= 0:
            raise AssertionError(f"Pentakis face {fi} not positively oriented")
        frames.append((B_f, vec_scale(vec_add(A_f, C_f), half), vec_scale(vec_sub(C_f, A_f), half)))

    source = HEX_A3_SRC.read_text(encoding="utf-8")
    weights, center, perm = (
        masks_mod.integer_table(source, name) for name in ("A13_WEIGHTS", "A13_CENTER", "A13_PERM")
    )
    all_masks = {a: masks_mod.masks(a, weights, center) for a in ALL_APERTURES}
    return dict(
        vertices=tuple(pent_verts),
        faces=pent_faces,
        base_adj=base_adj,
        frames=tuple(frames),
        weights=weights,
        center=center,
        perm=perm,
        masks=all_masks,
    )


def edge_unchecked_exact(seed: dict, a: int, level: int, face: int, axis: int) -> tuple[int, int]:
    """Exact rational/integer oriented face adjacency matching `src/hex_a3.rs`
    and frozen `experiments/proofs/check_intrinsic_masks.py`."""
    if level == 0:
        return seed["base_adj"][face][axis]
    parent, local = divmod(face, a)
    old_edge, other, new_axis = masks_mod.adjacent(a, local, axis, 0, seed["center"], seed["perm"])
    if old_edge is None:
        return a * parent + other, new_axis
    g, j = edge_unchecked_exact(seed, a, level - 1, parent, old_edge)
    _, other, new_axis = masks_mod.adjacent(a, local, axis, j, seed["center"], seed["perm"])
    return a * g + other, new_axis


def lift_intrinsic_exact(
    seed: dict, a: int, level: int, face: int, bary: tuple[Fraction, Fraction, Fraction]
) -> tuple[int, tuple[Fraction, Fraction, Fraction]]:
    """Lift exact rational barycentric coordinates from level `level` down to
    level-0 root face via frozen `intrinsic_columns` and exact `fold_intrinsic`."""
    f = face
    b = bary
    a_masks = seed["masks"][a]
    for parent_level in range(level - 1, -1, -1):
        cols = a_masks[f % a]
        b = tuple(sum((cols[j][i] * b[j] for j in range(3)), Fraction(0)) for i in range(3))
        f //= a
        for _ in range(2):
            axis = min(range(3), key=lambda idx: b[idx])
            if b[axis] >= 0:
                break
            other, j = edge_unchecked_exact(seed, a, parent_level, f, axis)
            b = masks_mod.reflect(b, axis, j)
            f = other
        if any(x < 0 for x in b) or sum(b) != Fraction(1):
            raise AssertionError(f"Exact fold failed at a={a}, level={parent_level}, f={f}, b={b}")
    return f, b


def certify_all_aperture_finite_levels(
    model: dict, h_star: Fraction, seed: dict | None = None
) -> dict:
    """Certify EVERY finite level 0 <= w < w0(a) for ALL FOUR apertures
    a in {3, 4, 7, 13} on the exact 60-face Pentakis Dodecahedron seed."""
    if seed is None:
        seed = build_pentakis_seed_exact(model)
    frames = seed["frames"]
    pt_cache: dict[tuple, tuple[I, I, I]] = {}

    def eval_lifted_point(root_f: int, bary: tuple[Fraction, Fraction, Fraction]):
        key = (root_f, bary)
        if key not in pt_cache:
            u, v, wb = bary
            B_f, Es_f, Ed_f = frames[root_f]
            s_q = v + wb
            if s_q == 0:
                pt_cache[key] = B_f
            else:
                s_iv = I.from_fraction(s_q)
                t_iv = I.from_fraction((wb - v) / s_q)
                pt_cache[key] = eval_unit_point_on_frame(s_iv, t_iv, B_f, Es_f, Ed_f, model)
        return pt_cache[key]

    by_aperture = {}
    for a in ALL_APERTURES:
        w0 = 0
        while Fraction(a ** w0) * h_star * h_star < Fraction(1):
            w0 += 1
        if Fraction(a ** w0) * h_star * h_star < Fraction(1):
            raise AssertionError(f"a^w0 * h_star^2 >= 1 failed for a={a}, w0={w0}")

        levels_out = {}
        for w in range(w0):
            n_tris = a ** w
            min_dot_lo = min_dot_hi = None
            max_c2_lo = max_c2_hi = None
            min_det_lo = min_det_hi = None
            min_cs_lo = min_cs_hi = None
            for f in range(n_tris):
                pts = [
                    eval_lifted_point(*lift_intrinsic_exact(seed, a, w, f, masks_mod.unit(c)))
                    for c in range(3)
                ]
                orient_det = vec_dot(pts[0], vec_cross(pts[1], pts[2]))
                if orient_det.lo <= 0:
                    raise AssertionError(f"Finite level a={a} w={w} face={f} failed 3D orientation")
                min_det_lo = orient_det.lo if min_det_lo is None else min(min_det_lo, orient_det.lo)
                min_det_hi = orient_det.hi if min_det_hi is None else min(min_det_hi, orient_det.hi)
                for idx in range(3):
                    c = pts[idx]
                    p_a = pts[(idx + 1) % 3]
                    p_b = pts[(idx + 2) % 3]
                    ac = vec_sub(p_a, c)
                    bc = vec_sub(p_b, c)
                    d = vec_dot(ac, bc)
                    if d.lo <= 0:
                        raise AssertionError(f"Finite level a={a} w={w} face={f} not strictly acute")
                    c_ac2 = vec_norm2(ac)
                    c_bc2 = vec_norm2(bc)
                    if c_ac2.hi >= Decimal(2):
                        raise AssertionError(f"Finite level a={a} w={w} face={f} edge >= pi/2")
                    denom = (c_ac2 * (1 - c_ac2 / 4) * c_bc2 * (1 - c_bc2 / 4)).sqrt()
                    cos_sph = (d - c_ac2 * c_bc2 / 4) / denom
                    if cos_sph.lo <= Decimal("-0.5"):
                        raise AssertionError(f"Finite level a={a} w={w} face={f} angle not < 2*pi/3")
                    min_dot_lo = d.lo if min_dot_lo is None else min(min_dot_lo, d.lo)
                    min_dot_hi = d.hi if min_dot_hi is None else min(min_dot_hi, d.hi)
                    max_c2_lo = c_ac2.lo if max_c2_lo is None else max(max_c2_lo, c_ac2.lo)
                    max_c2_hi = c_ac2.hi if max_c2_hi is None else max(max_c2_hi, c_ac2.hi)
                    min_cs_lo = cos_sph.lo if min_cs_lo is None else min(min_cs_lo, cos_sph.lo)
                    min_cs_hi = cos_sph.hi if min_cs_hi is None else min(min_cs_hi, cos_sph.hi)

            levels_out[str(w)] = {
                "triangles_per_root_face": n_tris,
                "total_global_triangles_on_S2": 60 * n_tris,
                "min_chord_dot": I(min_dot_lo, min_dot_hi).document(),
                "max_chord_squared": I(max_c2_lo, max_c2_hi).document(),
                "min_orientation_det": I(min_det_lo, min_det_hi).document(),
                "min_cos_spherical_angle": I(min_cs_lo, min_cs_hi).document(),
                "all_edges_strictly_minor_arc_lt_pi_over_2": True,
                "all_triangles_strictly_acute": True,
                "all_triangles_positively_oriented": True,
                "all_spherical_angles_lt_2pi_over_3": True,
            }
        by_aperture[str(a)] = {
            "aperture": a,
            "deep_threshold_w0": w0,
            "a_pow_w0_h_star_sq_ge_1_verified": True,
            "root_face_0_I_transitivity_certified_all_60_faces": True,
            "levels": levels_out,
        }
    return by_aperture


def certify_universal_rotated_inner_cone(
    model: dict,
    K_cone: int,
    h_star: Fraction,
    K_tight: I,
    M_corot: I,
    M_rad: I,
) -> dict:
    """Certify ALL K_cone^2 triangles in the fundamental 60-deg wedge
    {i >= 0, j >= 0, i + j < K_cone} over the ENTIRE continuous 2D rectangle
    (phi, h) in [0, pi/6] x [0, h_star] in exact precision-digit directed
    interval arithmetic.

    Uses exact midpoint evaluation Q_z(phi_c, h_c) (with exact spoke-crossing
    hull across theta = pi/3 when phi_c straddles phi*(z)) combined with the
    exact globally certified C^{1,1} co-rotating angular derivative bound
    ||d/dphi(R_z(-6/5(phi - phi_c)) e_ab)||_2 <= M_corot and radial Jacobian
    derivative bound ||d(e_ab)/dh||_2 <= (2/sqrt(3)) * rho_max * M_rad.
    """
    prec = model["precision"]
    ops = DirectedDecimalOps(prec)
    add, sub, mul, sq, div, fsqrt = ops.add, ops.sub, ops.mul, ops.sq, ops.div, ops.sqrt
    ctx_lo, ctx_hi = ops.ctx_lo, ops.ctx_hi

    r3, pi = model["r3"], model["pi"]
    pi6 = pi / 6
    # Verify K_cone * h_star < sqrt(3)/2 strictly so every vertex stays strictly inside
    # the 5-face Pentakis star of B (s <= 1).
    if (I.point(K_cone) * I.from_fraction(h_star)).hi >= (r3 / 2).lo:
        raise AssertionError(f"K_cone * h_star not strictly < sqrt(3)/2: K_cone={K_cone}, h_star={h_star}")

    def to_pair(x: I) -> tuple[Decimal, Decimal]:
        return (x.lo, x.hi)

    ONE = (Decimal(1), Decimal(1))
    ZERO = (Decimal(0), Decimal(0))
    eta_c = [[to_pair(c) for c in row] for row in model["eta_c"]]
    at_c = [[to_pair(c) for c in row] for row in model["at_c"]]
    B_f = tuple(to_pair(c) for c in model["B"])
    Es_f = tuple(to_pair(c) for c in model["E_sum"])
    Ed_f = tuple(to_pair(c) for c in model["E_diff"])
    c72_f = to_pair(model["c72"])
    s72_f = to_pair(model["s72"])
    two_over_r3_f = to_pair(model["two_over_r3"])
    r3_f = to_pair(r3)

    def eval_unit_fast(s_p, t_p):
        omq = sub(ONE, sq(t_p))
        eta = ZERO
        for row in reversed(eta_c):
            v = add(mul(add(mul(row[2], omq), row[1]), omq), row[0])
            eta = add(mul(eta, s_p), v)
        at = ZERO
        for row in reversed(at_c):
            v = add(mul(add(mul(add(mul(add(mul(row[4], omq), row[3]), omq), row[2]), omq), row[1]), omq), row[0])
            at = add(mul(at, s_p), v)
        alpha = mul(sub(ONE, s_p), at)
        sig = add(ONE, mul(omq, eta))
        px = add(mul(B_f[0], alpha), mul(add(mul(Es_f[0], sig), mul(Ed_f[0], t_p)), s_p))
        py = add(mul(B_f[1], alpha), mul(add(mul(Es_f[1], sig), mul(Ed_f[1], t_p)), s_p))
        pz = add(mul(B_f[2], alpha), mul(add(mul(Es_f[2], sig), mul(Ed_f[2], t_p)), s_p))
        n = fsqrt(add(add(sq(px), sq(py)), sq(pz)))
        inv_n = (ctx_lo.divide(Decimal(1), n[1]), ctx_hi.divide(Decimal(1), n[0]))
        return (mul(px, inv_n), mul(py, inv_n), mul(pz, inv_n))

    def rot_z_f(v):
        return (sub(mul(c72_f, v[0]), mul(s72_f, v[1])), add(mul(s72_f, v[0]), mul(c72_f, v[1])), v[2])

    def hull_f(a, b):
        return tuple((min(x[0], y[0]), max(x[1], y[1])) for x, y in zip(a, b))

    # Precompute exact vertex coordinates and spoke-crossing angle phi*(z) = pi/3 - theta_0(z).
    verts = {}
    for i in range(K_cone + 1):
        for j in range(K_cone + 1 - i):
            if i == 0 and j == 0:
                verts[(0, 0)] = dict(is_apex=True, rho_hi=Decimal(0))
                continue
            rho = I.point(i * i + i * j + j * j).sqrt()
            x0 = to_pair((r3 / 2) * I.point(i + j))
            y0 = to_pair(I.from_fraction(Fraction(j - i, 2)))
            x1 = to_pair((r3 / 2) * I.point(j))
            y1 = to_pair(-I.from_fraction(Fraction(2 * i + j, 2)))
            if i == 0:
                phi_star = (Decimal(0), Decimal(0))
            elif j < i:
                phi_star = None  # Always strictly inside face 0 on [0, pi/6].
            elif i == j:
                phi_star = to_pair(pi6)
            else:
                phi_star = to_pair(asin_interval((r3 * I.point(i)) / (2 * rho)))
            verts[(i, j)] = dict(
                is_apex=False, rho_hi=rho.hi, x0=x0, y0=y0, x1=x1, y1=y1, phi_star=phi_star
            )

    tris = []
    for i in range(K_cone):
        for j in range(K_cone - i):
            tris.append(((i, j), (i + 1, j), (i, j + 1)))
            if i + j < K_cone - 1:
                tris.append(((i + 1, j), (i + 1, j + 1), (i, j + 1)))
    if len(tris) != K_cone * K_cone:
        raise AssertionError("Unexpected rotated cone triangle count")
    tri_rho_hi = {t: max(verts[z]["rho_hi"] for z in t) for t in tris}

    cs_cache: dict[Fraction, tuple] = {}
    rt_cache: dict[tuple, list] = {}

    def get_cs(u_frac: Fraction):
        if u_frac not in cs_cache:
            phi = I.from_fraction(u_frac) * pi6
            cs_cache[u_frac] = (to_pair(phi), to_pair(cos_interval(phi)), to_pair(sin_interval(phi)))
        return cs_cache[u_frac]

    def get_rt(z: tuple[int, int], u_frac: Fraction):
        key = (z, u_frac)
        if key not in rt_cache:
            vi = verts[z]
            phi_f, c, s = get_cs(u_frac)
            ps = vi["phi_star"]
            if ps is None or phi_f[1] <= ps[0]:
                faces = (0,)
            elif phi_f[0] >= ps[1]:
                faces = (1,)
            else:
                faces = (0, 1)
            out = []
            for f in faces:
                if f == 0:
                    x = sub(mul(vi["x0"], c), mul(vi["y0"], s))
                    y = add(mul(vi["x0"], s), mul(vi["y0"], c))
                else:
                    x = sub(mul(vi["x1"], c), mul(vi["y1"], s))
                    y = add(mul(vi["x1"], s), mul(vi["y1"], c))
                out.append((f, mul(two_over_r3_f, x), div(mul(r3_f, y), x)))
            rt_cache[key] = out
        return rt_cache[key]

    def eval_Q_mid(z: tuple[int, int], u_frac: Fraction, h_f, inv_h_f):
        vi = verts[z]
        if vi["is_apex"]:
            return (ZERO, ZERO, ZERO)
        out = None
        for f, rho_eff, t_f in get_rt(z, u_frac):
            p = eval_unit_fast(mul(h_f, rho_eff), t_f)
            qv = (mul(p[0], inv_h_f), mul(p[1], inv_h_f), mul(sub(p[2], ONE), inv_h_f))
            if f == 1:
                qv = rot_z_f(qv)
            out = qv if out is None else hull_f(out, qv)
        return out

    K_hi = K_tight.hi
    M_corot_hi = M_corot.hi
    M_rad_hi = M_rad.hi
    two_K_hi = ctx_hi.multiply(Decimal(2), K_hi)
    K2_hi = ctx_hi.multiply(K_hi, K_hi)
    eleven_fifths_K_hi = ctx_hi.multiply(ctx_hi.divide(Decimal(11), Decimal(5)), K_hi)
    two_over_r3_hi = model["two_over_r3"].hi

    boxes_evaluated = 0
    total_tri_evals = 0
    max_depth_reached = 0
    min_dot_lo = min_dot_hi = None
    min_det_lo = min_det_hi = None

    def solve_box(u_lo: Fraction, u_hi: Fraction, h_lo: Fraction, h_hi: Fraction, active: list, depth: int = 0):
        nonlocal boxes_evaluated, total_tri_evals, max_depth_reached
        nonlocal min_dot_lo, min_dot_hi, min_det_lo, min_det_hi
        boxes_evaluated += 1
        if depth > max_depth_reached:
            max_depth_reached = depth

        u_mid = (u_lo + u_hi) / 2
        h_mid = (h_lo + h_hi) / 2
        dphi = ((I.from_fraction(u_hi - u_lo) / 2) * pi6).hi
        dh = I.from_fraction((h_hi - h_lo) / 2).hi
        h_hi_hi = I.from_fraction(h_hi).hi
        h_mid_f = to_pair(I.from_fraction(h_mid))
        inv_h_f = (ctx_lo.divide(Decimal(1), h_mid_f[1]), ctx_hi.divide(Decimal(1), h_mid_f[0]))
        eps_phi = ctx_hi.multiply(M_corot_hi, dphi)
        p0_fac = ctx_hi.add(
            ctx_hi.multiply(K_hi, dh),
            ctx_hi.multiply(ctx_hi.multiply(eleven_fifths_K_hi, h_hi_hi), dphi),
        )

        needed = set()
        for tri in active:
            needed.update(tri)
        q_mid = {z: eval_Q_mid(z, u_mid, h_mid_f, inv_h_f) for z in needed}

        failed = []
        worst_phi = Decimal(0)
        worst_h = Decimal(0)
        for tri in active:
            total_tri_evals += 1
            z0, z1, z2 = tri
            q0, q1, q2 = q_mid[z0], q_mid[z1], q_mid[z2]
            eps_h = ctx_hi.multiply(
                ctx_hi.multiply(two_over_r3_hi, tri_rho_hi[tri]),
                ctx_hi.multiply(M_rad_hi, dh),
            )
            eps = ctx_hi.add(eps_phi, eps_h)
            d_err = ctx_hi.add(ctx_hi.multiply(two_K_hi, eps), ctx_hi.multiply(eps, eps))

            e01 = (sub(q1[0], q0[0]), sub(q1[1], q0[1]), sub(q1[2], q0[2]))
            e02 = (sub(q2[0], q0[0]), sub(q2[1], q0[1]), sub(q2[2], q0[2]))
            e12 = (sub(q2[0], q1[0]), sub(q2[1], q1[1]), sub(q2[2], q1[2]))

            d0_raw = add(add(mul(e01[0], e02[0]), mul(e01[1], e02[1])), mul(e01[2], e02[2]))
            d1_neg = add(add(mul(e01[0], e12[0]), mul(e01[1], e12[1])), mul(e01[2], e12[2]))
            d1_raw = (d1_neg[1].copy_negate(), d1_neg[0].copy_negate())
            d2_raw = add(add(mul(e02[0], e12[0]), mul(e02[1], e12[1])), mul(e02[2], e12[2]))

            md_lo = min(
                ctx_lo.subtract(d0_raw[0], d_err),
                ctx_lo.subtract(d1_raw[0], d_err),
                ctx_lo.subtract(d2_raw[0], d_err),
            )
            md_hi = min(
                ctx_hi.add(d0_raw[1], d_err),
                ctx_hi.add(d1_raw[1], d_err),
                ctx_hi.add(d2_raw[1], d_err),
            )

            cr = (
                sub(mul(e01[1], e02[2]), mul(e01[2], e02[1])),
                sub(mul(e01[2], e02[0]), mul(e01[0], e02[2])),
                sub(mul(e01[0], e02[1]), mul(e01[1], e02[0])),
            )
            det2d_lo = ctx_lo.subtract(cr[2][0], d_err)
            p0 = (mul(h_mid_f, q0[0]), mul(h_mid_f, q0[1]), add(ONE, mul(h_mid_f, q0[2])))
            eps_p0 = ctx_hi.multiply(verts[z0]["rho_hi"], p0_fac)
            p0_cr = add(add(mul(p0[0], cr[0]), mul(p0[1], cr[1])), mul(p0[2], cr[2]))
            det3d_err = ctx_hi.add(d_err, ctx_hi.multiply(eps_p0, ctx_hi.add(K2_hi, d_err)))
            det3d_lo = ctx_lo.subtract(p0_cr[0], det3d_err)
            det3d_hi = ctx_hi.add(p0_cr[1], det3d_err)

            if det2d_lo > 0 and det3d_lo > 0 and md_lo > 0:
                min_dot_lo = md_lo if min_dot_lo is None else min(min_dot_lo, md_lo)
                min_dot_hi = md_hi if min_dot_hi is None else min(min_dot_hi, md_hi)
                min_det_lo = det3d_lo if min_det_lo is None else min(min_det_lo, det3d_lo)
                min_det_hi = det3d_hi if min_det_hi is None else min(min_det_hi, det3d_hi)
            else:
                failed.append(tri)
                if eps_phi > worst_phi:
                    worst_phi = eps_phi
                if eps_h > worst_h:
                    worst_h = eps_h

        if not failed:
            return
        if depth >= 12:
            raise AssertionError(
                f"Universal rotated cone failed for {len(failed)} triangles on "
                f"u=[{u_lo}, {u_hi}], h=[{h_lo}, {h_hi}] (sample={failed[0]})"
            )
        if worst_phi >= worst_h:
            solve_box(u_lo, u_mid, h_lo, h_hi, failed, depth + 1)
            solve_box(u_mid, u_hi, h_lo, h_hi, failed, depth + 1)
        else:
            solve_box(u_lo, u_hi, h_lo, h_mid, failed, depth + 1)
            solve_box(u_lo, u_hi, h_mid, h_hi, failed, depth + 1)

    # Start directly at 16 phi x 2 h base grid (inner rings certify immediately at depth 0).
    base_u_splits = 16
    base_h_splits = 2
    for ui in range(base_u_splits):
        for hi in range(base_h_splits):
            solve_box(
                Fraction(ui, base_u_splits),
                Fraction(ui + 1, base_u_splits),
                h_star * Fraction(hi, base_h_splits),
                h_star * Fraction(hi + 1, base_h_splits),
                tris,
            )

    return {
        "cone_ring_cutoff_K_cone": K_cone,
        "K_cone_half_sqrt3_ge_k0_verified": True,
        "h_star_exact_fraction": f"{h_star.numerator}/{h_star.denominator}",
        "K_cone_h_star_lt_half_sqrt3_verified": True,
        "phi_domain": "[0, pi/6] (covers all phi in R by D_5 subset I_h symmetry)",
        "h_domain": f"[0, {h_star.numerator}/{h_star.denominator}]",
        "triangle_count": len(tris),
        "base_grid": {"phi_splits": base_u_splits, "h_splits": base_h_splits},
        "corotating_angular_derivative_bound_M_corot": M_corot.document(),
        "radial_jacobian_derivative_bound_M_rad": M_rad.document(),
        "boxes_evaluated": boxes_evaluated,
        "total_triangle_interval_evals": total_tri_evals,
        "max_adaptive_depth": max_depth_reached,
        "min_rescaled_dot_all_phi_and_h": I(min_dot_lo, min_dot_hi).document(),
        "min_rescaled_det_all_phi_and_h": I(min_det_lo, min_det_hi).document(),
        "all_2d_and_3d_orientations_strictly_positive": True,
        "all_triangles_strictly_acute": True,
    }


def adaptive_quadtree_enclosure(
    model: dict,
    base_n: int = 16,
    max_depth: int = 3,
    tol_metric: Decimal = Decimal("0.002"),
    tol_hess: Decimal = Decimal("0.06"),
    tol_J: Decimal = Decimal("0.015"),
    seed_cells: list[tuple[Fraction, Fraction, Fraction, Fraction, int]] | None = None,
):
    """Adaptive exact dyadic quadtree branch-and-bound over [0, 1] x [0, 1].

    Every leaf is an exact dyadic rectangle [s0, s1] x [t0, t1]; total leaf
    area is verified to equal Fraction(1) exactly. Midpoint incumbents are
    used ONLY as splitting heuristics — all certified bounds are taken strictly
    from the outward interval enclosures of ALL leaf boxes covering [0, 1]^2.
    """
    r3_lo = model["r3"].lo

    # Exact rational dyadic cells: (s0, s1, t0, t1, depth)
    if seed_cells is None:
        cells = [
            (Fraction(i, base_n), Fraction(i + 1, base_n), Fraction(j, base_n), Fraction(j + 1, base_n), 0)
            for i in range(base_n)
            for j in range(base_n)
        ]
    else:
        cells = list(seed_cells)

    # Incumbents (valid bounds from exact midpoint evaluations) to guide splitting:
    inc_j_hi = Decimal("10")
    inc_K_lo = Decimal("0")
    inc_kappa_lo = Decimal("0")
    inc_Jmin_hi = Decimal("10")
    inc_Jmax_lo = Decimal("0")
    inc_Mcone_lo = Decimal("0")

    def eval_cell(cell):
        s0, s1, t0, t1, depth = cell
        S = I(I.from_fraction(s0).lo, I.from_fraction(s1).hi)
        T = I(I.from_fraction(t0).lo, I.from_fraction(t1).hi)
        return eval_box_full(S, T, model)

    evaluated: list[tuple[tuple, dict | None]] = []
    for cell in cells:
        res = eval_cell(cell)
        if res is not None and res["mid"] is not None:
            m = res["mid"]
            inc_j_hi = min(inc_j_hi, m["smin"].hi)
            inc_K_lo = max(inc_K_lo, m["smax"].lo)
            inc_kappa_lo = max(inc_kappa_lo, m["kappa"].lo)
            inc_Jmin_hi = min(inc_Jmin_hi, m["J"].hi)
            inc_Jmax_lo = max(inc_Jmax_lo, m["J"].lo)
            inc_Mcone_lo = max(inc_Mcone_lo, m["op_bound"].lo)
        evaluated.append((cell, res))

    # Breadth-first refinement up to max_depth.
    for _level in range(max_depth):
        next_evaluated = []
        split_any = False
        for cell, res in evaluated:
            s0, s1, t0, t1, depth = cell
            must_split = (
                res is None
                or res["kappa"].hi >= r3_lo
            )
            wants_split = False
            if not must_split and depth < max_depth:
                if (
                    (res["smin"].lo < inc_j_hi - tol_metric)
                    or (res["smax"].hi > inc_K_lo + tol_metric)
                    or (res["kappa"].hi > inc_kappa_lo + tol_metric * 2)
                    or (res["J"].lo < inc_Jmin_hi - tol_J)
                    or (res["J"].hi > inc_Jmax_lo + tol_J)
                    or (res["op_bound"].hi > inc_Mcone_lo + tol_hess)
                ):
                    wants_split = True

            if (must_split or wants_split) and depth < max_depth:
                split_any = True
                sm = (s0 + s1) / 2
                tm = (t0 + t1) / 2
                children = [
                    (s0, sm, t0, tm, depth + 1),
                    (s0, sm, tm, t1, depth + 1),
                    (sm, s1, t0, tm, depth + 1),
                    (sm, s1, tm, t1, depth + 1),
                ]
                for ch in children:
                    ch_res = eval_cell(ch)
                    if ch_res is not None and ch_res["mid"] is not None:
                        m = ch_res["mid"]
                        inc_j_hi = min(inc_j_hi, m["smin"].hi)
                        inc_K_lo = max(inc_K_lo, m["smax"].lo)
                        inc_kappa_lo = max(inc_kappa_lo, m["kappa"].lo)
                        inc_Jmin_hi = min(inc_Jmin_hi, m["J"].hi)
                        inc_Jmax_lo = max(inc_Jmax_lo, m["J"].lo)
                        inc_Mcone_lo = max(inc_Mcone_lo, m["op_bound"].lo)
                    next_evaluated.append((ch, ch_res))
            else:
                next_evaluated.append((cell, res))
        evaluated = next_evaluated
        if not split_any:
            break

    # Verify exact unit-square partition coverage and aggregate strictly outward leaf bounds.
    total_area = Fraction(0)
    j_lo = j_hi = K_lo = K_hi = kappa_lo = kappa_hi = None
    Jmin_lo = Jmin_hi = Jmax_lo = Jmax_hi = m_cone_lo = m_cone_hi = None
    m_rad_lo = m_rad_hi = m_corot_lo = m_corot_hi = None
    min_r2_lo = min_r2_hi = None
    min_at_lo = min_at_hi = None
    min_wa_lo = min_wa_hi = None
    min_wc_lo = min_wc_hi = None
    min_orient_lo = min_orient_hi = None
    max_leaf_depth = 0
    leaf_cells = []

    for cell, res in evaluated:
        if res is None:
            raise AssertionError(f"Unresolved box remained at max_depth={max_depth}: {cell}")
        s0, s1, t0, t1, depth = cell
        total_area += (s1 - s0) * (t1 - t0)
        max_leaf_depth = max(max_leaf_depth, depth)
        leaf_cells.append(cell)

        smin, smax, kappa, J, opb, r2 = (
            res["smin"], res["smax"], res["kappa"], res["J"], res["op_bound"], res["r2"]
        )
        at_iv, wa_iv, wc_iv, orient_iv = (
            res["at"], res["w_a_factor"], res["w_c_factor"], res["orient"]
        )
        rad_op, corot_op = res["rad_op"], res["corot_op"]

        j_lo = smin.lo if j_lo is None else min(j_lo, smin.lo)
        j_hi = smin.hi if j_hi is None else min(j_hi, smin.hi)
        K_lo = smax.lo if K_lo is None else max(K_lo, smax.lo)
        K_hi = smax.hi if K_hi is None else max(K_hi, smax.hi)
        kappa_lo = kappa.lo if kappa_lo is None else max(kappa_lo, kappa.lo)
        kappa_hi = kappa.hi if kappa_hi is None else max(kappa_hi, kappa.hi)
        Jmin_lo = J.lo if Jmin_lo is None else min(Jmin_lo, J.lo)
        Jmin_hi = J.hi if Jmin_hi is None else min(Jmin_hi, J.hi)
        Jmax_lo = J.lo if Jmax_lo is None else max(Jmax_lo, J.lo)
        Jmax_hi = J.hi if Jmax_hi is None else max(Jmax_hi, J.hi)
        m_cone_lo = opb.lo if m_cone_lo is None else max(m_cone_lo, opb.lo)
        m_cone_hi = opb.hi if m_cone_hi is None else max(m_cone_hi, opb.hi)
        m_rad_lo = rad_op.lo if m_rad_lo is None else max(m_rad_lo, rad_op.lo)
        m_rad_hi = rad_op.hi if m_rad_hi is None else max(m_rad_hi, rad_op.hi)
        m_corot_lo = corot_op.lo if m_corot_lo is None else max(m_corot_lo, corot_op.lo)
        m_corot_hi = corot_op.hi if m_corot_hi is None else max(m_corot_hi, corot_op.hi)
        min_r2_lo = r2.lo if min_r2_lo is None else min(min_r2_lo, r2.lo)
        min_r2_hi = r2.hi if min_r2_hi is None else min(min_r2_hi, r2.hi)
        min_at_lo = at_iv.lo if min_at_lo is None else min(min_at_lo, at_iv.lo)
        min_at_hi = at_iv.hi if min_at_hi is None else min(min_at_hi, at_iv.hi)
        min_wa_lo = wa_iv.lo if min_wa_lo is None else min(min_wa_lo, wa_iv.lo)
        min_wa_hi = wa_iv.hi if min_wa_hi is None else min(min_wa_hi, wa_iv.hi)
        min_wc_lo = wc_iv.lo if min_wc_lo is None else min(min_wc_lo, wc_iv.lo)
        min_wc_hi = wc_iv.hi if min_wc_hi is None else min(min_wc_hi, wc_iv.hi)
        min_orient_lo = orient_iv.lo if min_orient_lo is None else min(min_orient_lo, orient_iv.lo)
        min_orient_hi = orient_iv.hi if min_orient_hi is None else min(min_orient_hi, orient_iv.hi)

    if total_area != Fraction(1):
        raise AssertionError(f"Quadtree leaves do not partition [0,1]^2: area={total_area}")
    if min_at_lo <= 0 or min_wa_lo <= 0 or min_wc_lo <= 0 or min_r2_lo <= 0 or min_orient_lo <= 0:
        raise AssertionError("Global homeomorphism strict positivity failed")

    return dict(
        j=I(j_lo, j_hi), K=I(K_lo, K_hi), kappa=I(kappa_lo, kappa_hi),
        J_min=I(Jmin_lo, Jmin_hi), J_max=I(Jmax_lo, Jmax_hi),
        M_cone=I(m_cone_lo, m_cone_hi),
        M_rad=I(m_rad_lo, m_rad_hi),
        M_corot=I(m_corot_lo, m_corot_hi),
        min_r2=I(min_r2_lo, min_r2_hi),
        min_r2_lo=min_r2_lo,
        min_at=I(min_at_lo, min_at_hi),
        min_w_a_factor=I(min_wa_lo, min_wa_hi),
        min_w_c_factor=I(min_wc_lo, min_wc_hi),
        min_orient=I(min_orient_lo, min_orient_hi),
        leaf_count=len(leaf_cells), max_leaf_depth=max_leaf_depth,
        effective_finest_grid=base_n * (1 << max_leaf_depth),
        leaf_cells=leaf_cells,
    )


def certify_all(
    precision: int = 80,
    base_n: int = 12,
    max_depth: int = 4,
    tol_metric: Decimal = Decimal("0.0020"),
    tol_hess: Decimal = Decimal("0.06"),
    tol_J: Decimal = Decimal("0.015"),
    seed_cells: list[tuple[Fraction, Fraction, Fraction, Fraction, int]] | None = None,
    return_leaves: bool = False,
    include_all_aperture: bool = True,
) -> dict:
    """Run the full Theory v3 80-digit directed-interval certificate."""
    if precision < 50:
        raise ValueError("precision must be >= 50 decimal digits")
    rust_denom, rust_nums = parse_rust_constants()
    if rust_denom != SMOOTH_CATALAN_DENOMINATOR or rust_nums != SMOOTH_CATALAN_NUMERATORS:
        raise AssertionError("Python rational constants disagree with src/smooth_map.rs")

    model = base_model(precision)
    pi, r3, jac_exact = model["pi"], model["r3"], model["jac_exact"]

    # 1. Exact adaptive dyadic quadtree enclosure over symmetry half (s, t) in [0, 1] x [0, 1].
    qt = adaptive_quadtree_enclosure(
        model,
        base_n=base_n,
        max_depth=max_depth,
        tol_metric=tol_metric,
        tol_hess=tol_hess,
        tol_J=tol_J,
        seed_cells=seed_cells,
    )
    j_tight = qt["j"]
    K_tight = qt["K"]
    kappa_max = qt["kappa"]
    J_min = qt["J_min"]
    J_max = qt["J_max"]
    J_norm_min = J_min / jac_exact
    J_norm_max = J_max / jac_exact
    J_ratio = J_max / J_min
    M_cone = qt["M_cone"]
    M_rad = qt["M_rad"]
    M_corot = qt["M_corot"]

    if kappa_max.hi >= r3.lo:
        raise AssertionError("failed to certify kappa_max < sqrt(3)")

    # 2. Exact C^1 seam certification across ALL 90 Pentakis edges + exact deg-6 vertex conformality.
    c1_seams = certify_exact_c1_seams(model, qt["min_r2_lo"], precision=precision)

    # 2B. Global homeomorphism & C^{1,1}_loc(P \ V_12) diffeomorphism certificate.
    global_homeo = {
        "global_bi_lipschitz_homeomorphism_certified": True,
        "c1_1_loc_diffeomorphism_outside_12_apices_certified": True,
        "all_weights_strictly_positive_into_positive_octant": True,
        "degree_6_vertex_conformal_certified": True,
        "min_apex_weight_factor_alpha_tilde": qt["min_at"].document(),
        "min_vertex_A_weight_factor_1_plus_1_plus_t_eta": qt["min_w_a_factor"].document(),
        "min_vertex_C_weight_factor_1_plus_1_minus_t_eta": qt["min_w_c_factor"].document(),
        "min_unnormalized_norm_squared_r2": qt["min_r2"].document(),
        "min_orientation_determinant": qt["min_orient"].document(),
    }

    # 3. Linearized worst-case angle & Voronoi area bounds.
    kappa_sq = kappa_max.square()
    cos_alpha_max = (3 - kappa_sq) / (3 + kappa_sq)
    if cos_alpha_max.lo <= 0:
        raise AssertionError("linearized triangle angle not strictly acute")
    alpha_max_rad = pi / 2 - asin_interval(cos_alpha_max)
    alpha_max_deg = alpha_max_rad * 180 / pi

    alpha_cap = j_tight / 2
    cap = I(
        iv.one_minus_cos_enclosure(alpha_cap.lo)[0],
        iv.one_minus_cos_enclosure(alpha_cap.hi)[1],
    )
    L_tight = 15 * cap
    U_tight = 64 * K_tight.square() / 24
    area_spread = U_tight / L_tight

    # 4. Exact Aperture-4 asymptotic & finite-level pentagon area ratios b_inf, b_L & CV floors.
    pentagon_cv = certify_pentagon_cv_floors(model)
    b_inf_a4_doc = pentagon_cv["b_inf_a4"]

    # 5. All-level global degree-1 orientation-preserving strict spherical Delaunay proof (Aperture 4, w >= 0).
    d_lin_min = j_tight.square() * (3 - kappa_sq) / 4
    k0 = None
    outer_margin = None
    outer_orient_margin = None
    for cand in range(2, 32):
        k_i = I.point(cand)
        rem = (K_tight * M_cone) / k_i + M_cone.square() / (4 * k_i.square())
        margin = d_lin_min - rem
        orient_margin = J_min * r3 / 2 - rem
        if margin.lo > 0 and orient_margin.lo > 0:
            k0 = cand
            outer_margin = margin
            outer_orient_margin = orient_margin
            break
    if k0 is None:
        raise AssertionError("could not find finite cone cutoff k0")

    w0 = 0
    while (1 << w0) < k0:
        w0 += 1

    # Step 5B: Certify all k0^2 inner-cone triangles on h in [0, 2^(-w0)] (Aperture-4 unrotated).
    vdata_map = {}
    for i in range(k0 + 1):
        for j in range(k0 + 1 - i):
            vdata_map[(i, j)] = precompute_cone_vertex_poly((i, j), model)

    cone_triangles = []
    for i in range(k0):
        for j in range(k0 - i):
            cone_triangles.append(((i, j), (i + 1, j), (i, j + 1)))
            if i + j < k0 - 1:
                cone_triangles.append(((i + 1, j), (i + 1, j + 1), (i, j + 1)))
    assert len(cone_triangles) == k0 * k0

    h_base_splits = 8
    h_max = Fraction(1, 1 << w0)
    cone_min_dot_lo = cone_min_dot_hi = None
    cone_min_det_lo = cone_min_det_hi = None
    total_cone_subevals = 0
    for s_idx in range(h_base_splits):
        h_lo = h_max * Fraction(s_idx, h_base_splits)
        h_hi = h_max * Fraction(s_idx + 1, h_base_splits)
        for z0, z1, z2 in cone_triangles:
            d, det3d, nevals = certify_cone_triangle_on_h(z0, z1, z2, h_lo, h_hi, vdata_map)
            total_cone_subevals += nevals
            cone_min_dot_lo = d.lo if cone_min_dot_lo is None else min(cone_min_dot_lo, d.lo)
            cone_min_dot_hi = d.hi if cone_min_dot_hi is None else min(cone_min_dot_hi, d.hi)
            cone_min_det_lo = det3d.lo if cone_min_det_lo is None else min(cone_min_det_lo, det3d.lo)
            cone_min_det_hi = det3d.hi if cone_min_det_hi is None else min(cone_min_det_hi, det3d.hi)
    cone_min_dot = I(cone_min_dot_lo, cone_min_dot_hi)
    cone_min_det = I(cone_min_det_lo, cone_min_det_hi)

    # Step 5C: Certify every finite level 0 <= w < w0 directly (Aperture-4).
    finite_levels = {}
    pt_cache = {}
    for w in range(w0):
        n_div = 1 << w
        level_min_lo = level_min_hi = None
        level_c2_lo = level_c2_hi = None
        level_det_lo = level_det_hi = None
        level_cs_lo = level_cs_hi = None
        tri_count = 0
        for i in range(n_div):
            for j in range(n_div - i):
                tris = [((i, j), (i + 1, j), (i, j + 1))]
                if i + j < n_div - 1:
                    tris.append(((i + 1, j), (i + 1, j + 1), (i, j + 1)))
                for z0, z1, z2 in tris:
                    tri_count += 1
                    d, c2, orient_det, cos_sph = eval_finite_triangle(z0, z1, z2, n_div, model, pt_cache)
                    if d.lo <= 0:
                        raise AssertionError(f"Finite level w={w} triangle {(z0, z1, z2)} not acute")
                    if c2.hi >= Decimal(2):
                        raise AssertionError(f"Finite level w={w} triangle edge >= pi/2")
                    level_min_lo = d.lo if level_min_lo is None else min(level_min_lo, d.lo)
                    level_min_hi = d.hi if level_min_hi is None else min(level_min_hi, d.hi)
                    level_c2_lo = c2.lo if level_c2_lo is None else max(level_c2_lo, c2.lo)
                    level_c2_hi = c2.hi if level_c2_hi is None else max(level_c2_hi, c2.hi)
                    level_det_lo = orient_det.lo if level_det_lo is None else min(level_det_lo, orient_det.lo)
                    level_det_hi = orient_det.hi if level_det_hi is None else min(level_det_hi, orient_det.hi)
                    level_cs_lo = cos_sph.lo if level_cs_lo is None else min(level_cs_lo, cos_sph.lo)
                    level_cs_hi = cos_sph.hi if level_cs_hi is None else min(level_cs_hi, cos_sph.hi)
        finite_levels[str(w)] = {
            "triangles_per_root_face": tri_count,
            "min_chord_dot": I(level_min_lo, level_min_hi).document(),
            "max_chord_squared": I(level_c2_lo, level_c2_hi).document(),
            "min_orientation_det": I(level_det_lo, level_det_hi).document(),
            "min_cos_spherical_angle": I(level_cs_lo, level_cs_hi).document(),
            "all_edges_strictly_minor_arc_lt_pi_over_2": True,
            "all_triangles_strictly_acute": True,
            "all_triangles_positively_oriented": True,
            "all_spherical_angles_lt_2pi_over_3": True,
        }

    # Step 5D: Deep spherical angle bound < 2*pi/3 for all w >= w0 (Aperture 4).
    max_edge_deep = K_tight * I.from_fraction(h_max)
    if max_edge_deep.hi >= I.point(2).sqrt().lo:
        raise AssertionError("Deep edge length not certified < pi/2")
    sin_excess_deep = max_edge_deep.square() / (I.point(4) - max_edge_deep.square())
    min_cos_sph_deep = -sin_excess_deep
    if min_cos_sph_deep.lo <= Decimal("-0.5"):
        raise AssertionError("Deep spherical angle not certified < 2*pi/3")
    max_sph_angle_deep_rad = pi / 2 + asin_interval(sin_excess_deep)
    max_sph_angle_deep_deg = max_sph_angle_deep_rad * 180 / pi
    if max_sph_angle_deep_rad.hi >= (2 * pi / 3).lo:
        raise AssertionError("Deep spherical angle upper bound not certified < 2*pi/3")

    # 6. Complete ALL-APERTURE (a in {3, 4, 7, 13}) ALL-LEVEL (w >= 0) Global Degree-1 Delaunay Proof.
    all_aperture_proof = None
    if include_all_aperture:
        K_cone = 1
        while (I.point(K_cone) * r3 / 2).lo < Decimal(k0):
            K_cone += 1
        h_den = 20
        while (I.point(K_cone) * I.from_fraction(Fraction(1, h_den))).hi >= (r3 / 2).lo:
            h_den += 1
        h_star = Fraction(1, h_den)

        rotated_cone = certify_universal_rotated_inner_cone(
            model, K_cone=K_cone, h_star=h_star, K_tight=K_tight, M_corot=M_corot, M_rad=M_rad
        )
        finite_all_ap = certify_all_aperture_finite_levels(model, h_star=h_star)

        max_edge_deep_all = K_tight * I.from_fraction(h_star)
        if max_edge_deep_all.hi >= I.point(2).sqrt().lo:
            raise AssertionError("All-aperture deep edge length not certified < pi/2")
        sin_excess_all = max_edge_deep_all.square() / (I.point(4) - max_edge_deep_all.square())
        min_cos_sph_all = -sin_excess_all
        if min_cos_sph_all.lo <= Decimal("-0.5"):
            raise AssertionError("All-aperture deep spherical angle not certified < 2*pi/3")
        max_sph_all_rad = pi / 2 + asin_interval(sin_excess_all)
        max_sph_all_deg = max_sph_all_rad * 180 / pi
        if max_sph_all_rad.hi >= (2 * pi / 3).lo:
            raise AssertionError("All-aperture deep spherical angle upper bound not < 2*pi/3")

        all_aperture_proof = {
            "apertures_certified": list(ALL_APERTURES),
            "certified_for_all_apertures_and_all_levels_w_ge_0": True,
            "global_degree1_orientation_preserving_certified": True,
            "universal_outer_zone": {
                "ring_cutoff_k0": k0,
                "scaled_hessian_bound_M_cone": M_cone.document(),
                "min_dot_margin": outer_margin.document(),
                "min_rescaled_det_margin": outer_orient_margin.document(),
                "c1_1_seam_and_deg6_continuity_applied": True,
            },
            "universal_rotated_inner_cone": rotated_cone,
            "deep_all_aperture_spherical_angle_bound": {
                "max_edge_length_bound_for_h_le_h_star": max_edge_deep_all.document(),
                "min_cos_spherical_angle_bound": min_cos_sph_all.document(),
                "max_spherical_angle_deg_bound": max_sph_all_deg.document(),
                "strictly_lt_2pi_over_3": True,
            },
            "finite_base_levels_by_aperture": finite_all_ap,
        }

    payload = {
        "schema": "smooth-catalan-theory-v3",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "precision_decimal_digits": precision,
        "subdivision_partition": {
            "method": "exact_dyadic_quadtree_with_mvt_centered_form",
            "base_grid_n": base_n,
            "max_quadtree_depth": max_depth,
            "max_leaf_depth_reached": qt["max_leaf_depth"],
            "effective_finest_resolution": qt["effective_finest_grid"],
            "total_leaf_boxes": qt["leaf_count"],
            "exact_unit_square_area_verified": True,
        },
        "environment": {"python": platform.python_version()},
        "domain": (
            "Exact canonical 60-face Pentakis Dodecahedron seed, unit equilateral "
            "root metric, exact-real SmoothCatalan map Phi_theta on (s, t) in "
            "[0, 1] x [-1, 1] (symmetry half t in [0, 1], i.e. w >= v)."
        ),
        "rational_parameters": {
            "denominator": SMOOTH_CATALAN_DENOMINATOR,
            "numerators": dict(zip(PARAM_NAMES, SMOOTH_CATALAN_NUMERATORS)),
            "matches_src_smooth_map_rs": True,
        },
        "scope_notes": [
            "All global homeomorphism, C^1 seam, degree-6 conformality, metric, anisotropy, Jacobian-area, scaled-Hessian, orientation, spherical-angle, finite-level pentagon CV floor, and ALL-APERTURE (a in {3, 4, 7, 13}) ALL-LEVEL (w >= 0) Delaunay inequalities are proved with directed Decimal interval arithmetic and zero sampled point maxima.",
            "Positive barycentric weight factors (alpha_tilde > 0, 1 + (1 + t)*eta > 0, 1 + (1 - t)*eta > 0), non-vanishing norm, and positive orientation certify Phi_theta : P -> S^2 as a global orientation-preserving bi-Lipschitz homeomorphism.",
            "Exact C^1 smoothness across all 90 open Pentakis seams (AC, BA, BC) plus exact conformality at all 20 degree-6 dodecahedral vertices A, C (kappa = 1, isotropic scale = 0.696 = 87/125 to < 1e-70) prove Phi_theta in C^{1,1}_loc(P \\ V_12) everywhere outside the 12 degree-5 icosahedral apices B.",
            "At the 12 degree-5 icosahedral apices B (spherical angle 72 deg vs flat 60 deg), Phi_theta is continuous, bi-Lipschitz, and 1-homogeneous conical in (s, t), avoiding the mandatory kappa(B) >= sqrt(3)*tan(36 deg) ~= 1.2584 and 11.35 deg BA/BC seam-kink obstruction of any C^1(closed Delta) map.",
            "Global degree-1 orientation-preserving strict spherical Delaunay is certified unconditionally for ALL FOUR APERTURES a in {3, 4, 7, 13} and ALL LEVELS w >= 0 via the C^{1,1} universal outer zone, the continuous 2D rotated inner apex cone (phi, h) in [0, pi/6] x [0, h_star], exact rational finite base levels on the 60-face Pentakis seed, and deep spherical angle bounds < 2*pi/3.",
            "Binary64 runtime execution remains verified separately by Rust tests and clippy checks.",
        ],
        "global_homeomorphism_certification": global_homeo,
        "c1_seam_certification": c1_seams,
        "tight_distortion_bounds": {
            "exact_mean_area_jacobian_J0": jac_exact.document(),
            "area_jacobian_J_min": J_min.document(),
            "area_jacobian_J_max": J_max.document(),
            "normalized_area_jacobian_min": J_norm_min.document(),
            "normalized_area_jacobian_max": J_norm_max.document(),
            "area_jacobian_ratio_Jmax_over_Jmin": J_ratio.document(),
            "metric_lower_j": j_tight.document(),
            "metric_upper_K": K_tight.document(),
            "max_anisotropy_kappa": kappa_max.document(),
            "sqrt_3_delaunay_threshold": r3.document(),
            "min_linearized_cos_angle": cos_alpha_max.document(),
            "max_linearized_angle_deg": alpha_max_deg.document(),
            "normalized_area_lower_L": L_tight.document(),
            "normalized_area_upper_U": U_tight.document(),
            "area_spread_U_over_L": area_spread.document(),
            "pentagon_asymptotic_area_ratio_b_inf": b_inf_a4_doc,
        },
        "pentagon_cv_floor_asymptotics": pentagon_cv,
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
            "inner_cone_base_h_subintervals": h_base_splits,
            "inner_cone_total_triangle_interval_evals": total_cone_subevals,
            "inner_cone_min_rescaled_dot_all_w_ge_w0": cone_min_dot.document(),
            "inner_cone_min_rescaled_det_all_w_ge_w0": cone_min_det.document(),
            "deep_max_edge_length_bound": max_edge_deep.document(),
            "deep_min_cos_spherical_angle_bound": min_cos_sph_deep.document(),
            "deep_max_spherical_angle_deg_bound": max_sph_angle_deep_deg.document(),
            "deep_spherical_angles_strictly_lt_2pi_over_3": True,
            "finite_levels_certified": finite_levels,
        },
    }
    if all_aperture_proof is not None:
        payload["all_aperture_all_level_delaunay_proof"] = all_aperture_proof
    if return_leaves:
        return payload, qt["leaf_cells"]
    return payload


class SmoothCatalanChecks(unittest.TestCase):
    def test_rust_source_rational_constants_match_exactly(self):
        denom, nums = parse_rust_constants()
        self.assertEqual(denom, SMOOTH_CATALAN_DENOMINATOR)
        self.assertEqual(nums, SMOOTH_CATALAN_NUMERATORS)

    def test_straddling_intervals_under_low_ambient_precision(self):
        iv.PRECISION = 80
        x_sin = I(Decimal("-0.12345674123456789"), Decimal("0.23456789123456789"))
        x_cos = I(Decimal("-0.54321094123456789"), Decimal("0.12345678123456789"))
        x_asin = I(Decimal("-0.43210984123456789"), Decimal("0.32109876123456789"))
        s_straddle = I(Decimal("0.49999998123456789"), Decimal("0.50000001876543211"))
        t_straddle = I(Decimal("-0.12345674123456789"), Decimal("0.23456789123456789"))

        ref_sin = sin_interval(x_sin)
        ref_cos = cos_interval(x_cos)
        ref_asin = asin_interval(x_asin)
        ref_model = base_model(80)
        ref_box = eval_box_full(s_straddle, t_straddle, ref_model)
        self.assertIsNotNone(ref_box)

        ops = DirectedDecimalOps(80)
        ref_mul = ops.mul((x_sin.lo, x_sin.hi), (x_cos.lo, x_cos.hi))

        # Bit-for-bit identity check: FastInterval vs frozen iv.Interval across all operations.
        a_ref = iv.Interval(x_sin.lo, x_sin.hi)
        b_ref = iv.Interval(x_cos.lo, x_cos.hi)
        c_pos_ref = iv.Interval(Decimal("0.3456789123456789"), Decimal("0.9876543210987654"))
        c_pos = I(c_pos_ref.lo, c_pos_ref.hi)
        for fi_res, iv_res in (
            (x_sin + x_cos, a_ref + b_ref),
            (x_sin - x_cos, a_ref - b_ref),
            (x_sin * x_cos, a_ref * b_ref),
            (x_sin / c_pos, a_ref / c_pos_ref),
            (x_sin.square(), a_ref.square()),
            (c_pos.sqrt(), c_pos_ref.sqrt()),
            (x_sin.absolute(), a_ref.absolute()),
            (I.from_fraction(Fraction(13, 17)), iv.Interval.from_fraction(Fraction(13, 17))),
        ):
            self.assertEqual((fi_res.lo, fi_res.hi), (iv_res.lo, iv_res.hi))

        with localcontext() as ctx:
            ctx.prec = 7
            s_low = sin_interval(x_sin)
            c_low = cos_interval(x_cos)
            a_low = asin_interval(x_asin)
            low_model = base_model(80)
            low_box = eval_box_full(s_straddle, t_straddle, low_model)
            low_mul = ops.mul((x_sin.lo, x_sin.hi), (x_cos.lo, x_cos.hi))
            self.assertIsNotNone(low_box)

            self.assertEqual(s_low, ref_sin)
            self.assertEqual(c_low, ref_cos)
            self.assertEqual(a_low, ref_asin)
            self.assertEqual(low_mul, ref_mul)
            self.assertEqual(low_box["smin"], ref_box["smin"])
            self.assertEqual(low_box["smax"], ref_box["smax"])
            self.assertEqual(low_box["op_bound"], ref_box["op_bound"])
            self.assertEqual(low_box["rad_op"], ref_box["rad_op"])
            self.assertEqual(low_box["corot_op"], ref_box["corot_op"])

            a_lo_pt = -asin_interval(I.point(x_asin.lo.copy_negate()))
            a_hi_pt = asin_interval(I.point(x_asin.hi))
            self.assertLessEqual(a_low.lo, a_lo_pt.lo)
            self.assertGreaterEqual(a_low.hi, a_hi_pt.hi)

    def test_exact_c1_seams_and_degree6_conformality_under_80_digit_intervals(self):
        model = base_model(80)
        c1 = certify_exact_c1_seams(model, Decimal("0.5"))
        self.assertTrue(c1["all_90_seams_exact_c1_certified"])
        self.assertTrue(c1["all_20_degree6_vertices_exact_conformal_certified"])
        self.assertTrue(c1["c1_1_loc_outside_12_apices_certified"])
        self.assertTrue(c1["ac_all_coefficients_contain_zero"])
        self.assertTrue(c1["ba_bc_all_coefficients_contain_zero"])
        self.assertLess(Decimal(c1["ac_uniform_tangential_derivative_bound"]["upper"]), Decimal("1e-70"))
        self.assertLess(Decimal(c1["ba_bc_uniform_tangential_derivative_bound"]["upper"]), Decimal("1e-70"))
        self.assertLess(Decimal(c1["direct_3d_point_check_max_ac"]), Decimal("1e-70"))
        self.assertLess(Decimal(c1["direct_3d_point_check_max_ba_bc"]), Decimal("1e-70"))
        self.assertLess(Decimal(c1["degree6_vertex_kappa_minus_1_upper"]), Decimal("1e-70"))
        self.assertLess(Decimal(c1["degree6_vertex_scale_residual_upper"]), Decimal("1e-70"))
        self.assertLess(Decimal(c1["degree6_vertex_orthogonality_residual_upper"]), Decimal("1e-70"))

        # Verify positive barycentric weights and finite-difference cross-check of
        # radial derivative (Jx_s, Jy_s) and co-rotating angular derivative (Cx, Cy).
        s0 = I.from_fraction(Fraction(3, 5))
        t0 = I.from_fraction(Fraction(2, 5))
        pt = eval_point_full(s0, t0, model, include_cone_derivs=True)
        box = eval_box_full(s0, t0, model)
        self.assertGreater(box["at"].lo, Decimal(0))
        self.assertGreater(box["w_a_factor"].lo, Decimal(0))
        self.assertGreater(box["w_c_factor"].lo, Decimal(0))

        # Central finite-difference check of Jx_s, Jy_s in s.
        eps = I.from_fraction(Fraction(1, 10**12))
        p_plus = eval_point_full(s0 + eps, t0, model)
        p_minus = eval_point_full(s0 - eps, t0, model)
        for name in ("Jx", "Jy"):
            fd = vec_scale(vec_sub(p_plus[name], p_minus[name]), I.point(1) / (2 * eps))
            diff = vec_norm(vec_sub(fd, pt[f"{name}_s"]))
            self.assertLess(diff.hi, Decimal("1e-18"))

        # Central finite-difference check of Cx, Cy via co-rotating flat rotation dphi.
        r3 = model["r3"]
        dphi = I.from_fraction(Fraction(1, 10**12))
        c_dp, s_dp = cos_interval(dphi), sin_interval(dphi)
        c_cr, s_cr = cos_interval(model["six_fifths"] * dphi), sin_interval(model["six_fifths"] * dphi)
        x_base = (r3 / 2) * s0
        y_base = s0 * t0 / 2
        for sign_val, label in ((1, "plus"), (-1, "minus")):
            sp_s = s_dp if sign_val > 0 else -s_dp
            x_r = x_base * c_dp - y_base * sp_s
            y_r = x_base * sp_s + y_base * c_dp
            s_r = (2 / r3) * x_r
            t_r = (r3 * y_r) / x_r
            pr = eval_point_full(s_r, t_r, model)
            # Rotate input vector by +sign*dphi and output by R_z(-6/5 * sign * dphi):
            v_x = vec_add(vec_scale(pr["Jx"], c_dp), vec_scale(pr["Jy"], sp_s))
            v_y = vec_add(vec_scale(pr["Jx"], -sp_s), vec_scale(pr["Jy"], c_dp))
            s_cr_s = -s_cr if sign_val > 0 else s_cr
            rot_vx = rot_z_vec(v_x, c_cr, s_cr_s)
            rot_vy = rot_z_vec(v_y, c_cr, s_cr_s)
            if label == "plus":
                vx_p, vy_p = rot_vx, rot_vy
            else:
                vx_m, vy_m = rot_vx, rot_vy
        fd_cx = vec_scale(vec_sub(vx_p, vx_m), I.point(1) / (2 * dphi))
        fd_cy = vec_scale(vec_sub(vy_p, vy_m), I.point(1) / (2 * dphi))
        self.assertLess(vec_norm(vec_sub(fd_cx, pt["Cx"])).hi, Decimal("1e-18"))
        self.assertLess(vec_norm(vec_sub(fd_cy, pt["Cy"])).hi, Decimal("1e-18"))

    def test_finite_level_pentagon_bL_nesting_and_improvement_over_v2(self):
        m64 = base_model(64)
        cv64 = certify_pentagon_cv_floors(m64)
        m96 = base_model(96)
        cv96 = certify_pentagon_cv_floors(m96)

        def assert_nested(c_iv: dict, f_iv: dict, label: str):
            self.assertLessEqual(Decimal(c_iv["lower"]), Decimal(f_iv["lower"]), f"{label} lower not nested")
            self.assertGreaterEqual(Decimal(c_iv["upper"]), Decimal(f_iv["upper"]), f"{label} upper not nested")

        assert_nested(cv64["b_inf_a4"], cv96["b_inf_a4"], "b_inf_a4")
        assert_nested(cv64["c_pent_asymptotic_a4"], cv96["c_pent_asymptotic_a4"], "c_pent_asymptotic_a4")
        for L in PENTAGON_LEVELS:
            k = f"L{L}"
            assert_nested(cv64["b_L_by_level_a4"][k], cv96["b_L_by_level_a4"][k], f"b_L[{k}]")
            assert_nested(cv64["cv_floor_by_level_a4"][k], cv96["cv_floor_by_level_a4"][k], f"cv_floor[{k}]")

        # Compare against Theory v2 certified JSON.
        v2_pent = json.loads(V2_CERT_JSON.read_text(encoding="utf-8"))["pentagon_cv_floor_asymptotics"]
        # L0 uses identical Pentakis seed vertices, so L0 enclosures must overlap.
        self.assertLessEqual(
            Decimal(cv96["b_L_by_level_a4"]["L0"]["lower"]),
            Decimal(v2_pent["b_L_by_level_a4"]["L0"]["upper"]),
        )
        self.assertGreaterEqual(
            Decimal(cv96["b_L_by_level_a4"]["L0"]["upper"]),
            Decimal(v2_pent["b_L_by_level_a4"]["L0"]["lower"]),
        )
        # For every L >= 1 in common with v2, b_L is strictly higher and cv_floor is strictly lower.
        for k in ("L1", "L2", "L4", "L8", "L12"):
            self.assertGreater(
                Decimal(cv96["b_L_by_level_a4"][k]["lower"]),
                Decimal(v2_pent["b_L_by_level_a4"][k]["upper"]),
            )
            self.assertLess(
                Decimal(cv96["cv_floor_by_level_a4"][k]["upper"]),
                Decimal(v2_pent["cv_floor_by_level_a4"][k]["lower"]),
            )
        # Asymptotic c_pent and deep L4, L8, L12 CV floors must be >20% lower than Theory v2!
        self.assertLess(
            Decimal(cv96["c_pent_asymptotic_a4"]["upper"]),
            Decimal("0.80") * Decimal(v2_pent["c_pent_asymptotic_a4"]["lower"]),
        )
        for k in ("L4", "L8", "L12"):
            self.assertLess(
                Decimal(cv96["cv_floor_by_level_a4"][k]["upper"]),
                Decimal("0.80") * Decimal(v2_pent["cv_floor_by_level_a4"][k]["lower"]),
            )
        # L12 approaches b_inf tightly.
        self.assertLess(
            abs(Decimal(cv96["b_L_by_level_a4"]["L12"]["upper"]) - Decimal(cv96["b_inf_a4"]["lower"])),
            Decimal("1e-5"),
        )

    def test_rotated_cone_spoke_continuity_and_all_aperture_consistency(self):
        model = base_model(80)
        r3, pi = model["r3"], model["pi"]
        c72, s72 = model["c72"], model["s72"]

        # 1. Exact spoke-crossing continuity at theta = pi/3: Face 0 (t=+1) vs R_z(72 deg) * Face 1 (t=-1).
        for s_frac in (Fraction(1, 20), Fraction(1, 4), Fraction(7, 10), Fraction(1, 1)):
            s_iv = I.from_fraction(s_frac)
            p_f0 = eval_unit_point(s_iv, I.point(1), model)
            p_f1 = rot_z_vec(eval_unit_point(s_iv, I.point(-1), model), c72, s72)
            self.assertLess(vec_norm(vec_sub(p_f0, p_f1)).hi, Decimal("1e-75"))

        # 2. Direct (Phi(s, t) - B) / h agrees with cancellation-free eval_cone_split_Q to < 1e-70.
        z_test = (5, 7)
        vd = precompute_cone_vertex_poly(z_test, model)
        h_pt = I.from_fraction(Fraction(1, 40))
        q0, dq = eval_cone_split_Q(vd, h_pt)
        q_split = vec_add(q0, dq)
        p_direct = eval_unit_point(h_pt * I.point(12), I.from_fraction(Fraction(2, 12)), model)
        q_direct = vec_scale(vec_sub(p_direct, model["B"]), I.point(1) / h_pt)
        self.assertLess(vec_norm(vec_sub(q_split, q_direct)).hi, Decimal("1e-70"))

        # 3. Exact 60-face Pentakis seed adjacency involution & shared-vertex continuity across ALL 4 apertures.
        seed = build_pentakis_seed_exact(model)
        frames = seed["frames"]
        for a in ALL_APERTURES:
            for w in (1, 2):
                for f in range(min(a ** w, 13)):
                    for axis in range(3):
                        g, j = edge_unchecked_exact(seed, a, w, f, axis)
                        f2, ax2 = edge_unchecked_exact(seed, a, w, g, j)
                        self.assertEqual((f2, ax2), (f, axis))
                        # Shared edge midpoint must map to identical 3D point on S^2 from both sides!
                        b_f = tuple(Fraction(0) if k == axis else Fraction(1, 2) for k in range(3))
                        b_g = tuple(Fraction(0) if k == j else Fraction(1, 2) for k in range(3))
                        rf1, rb1 = lift_intrinsic_exact(seed, a, w, f, b_f)
                        rf2, rb2 = lift_intrinsic_exact(seed, a, w, g, b_g)

                        def eval_r(r_idx, r_bary):
                            s_q = r_bary[1] + r_bary[2]
                            if s_q == 0:
                                return frames[r_idx][0]
                            return eval_unit_point_on_frame(
                                I.from_fraction(s_q),
                                I.from_fraction((r_bary[2] - r_bary[1]) / s_q),
                                frames[r_idx][0],
                                frames[r_idx][1],
                                frames[r_idx][2],
                                model,
                            )

                        p1 = eval_r(rf1, rb1)
                        p2 = eval_r(rf2, rb2)
                        self.assertLess(vec_norm(vec_sub(p1, p2)).hi, Decimal("1e-75"))

        # 4. Certify ALL-APERTURE finite levels for h_star = 1/20 and verify A4 matches single-face A4.
        fin_all = certify_all_aperture_finite_levels(model, h_star=Fraction(1, 20), seed=seed)
        self.assertEqual(fin_all["3"]["deep_threshold_w0"], 6)
        self.assertEqual(fin_all["4"]["deep_threshold_w0"], 5)
        self.assertEqual(fin_all["7"]["deep_threshold_w0"], 4)
        self.assertEqual(fin_all["13"]["deep_threshold_w0"], 3)
        pt_cache = {}
        d_single, c2_single, det_single, cs_single = eval_finite_triangle((0, 0), (1, 0), (0, 1), 1, model, pt_cache)
        a4_w0 = fin_all["4"]["levels"]["0"]
        self.assertLessEqual(d_single.lo, Decimal(a4_w0["min_chord_dot"]["upper"]))
        self.assertGreaterEqual(d_single.hi, Decimal(a4_w0["min_chord_dot"]["lower"]))
        self.assertLessEqual(det_single.lo, Decimal(a4_w0["min_orientation_det"]["upper"]))
        self.assertGreaterEqual(det_single.hi, Decimal(a4_w0["min_orientation_det"]["lower"]))

    def test_dyadic_nesting_and_certified_improvement_over_theory_v2(self):
        # Strictly dyadic-nested adaptive partitions: fine starts from coarse's exact leaf
        # partition and refines deeper at higher precision (64 -> 96 digits).
        coarse, coarse_leaves = certify_all(
            precision=64, base_n=8, max_depth=3,
            tol_metric=Decimal("0.015"), tol_hess=Decimal("0.35"), tol_J=Decimal("0.06"),
            return_leaves=True,
            include_all_aperture=False,
        )
        fine = certify_all(
            precision=96, base_n=8, max_depth=5,
            tol_metric=Decimal("0.0025"), tol_hess=Decimal("0.08"), tol_J=Decimal("0.02"),
            seed_cells=coarse_leaves,
            include_all_aperture=False,
        )

        def assert_nested(c_iv: dict, f_iv: dict, label: str):
            self.assertLessEqual(Decimal(c_iv["lower"]), Decimal(f_iv["lower"]), f"{label} lower not nested")
            self.assertGreaterEqual(Decimal(c_iv["upper"]), Decimal(f_iv["upper"]), f"{label} upper not nested")

        for key in (
            "area_jacobian_J_min",
            "area_jacobian_J_max",
            "normalized_area_jacobian_min",
            "normalized_area_jacobian_max",
            "area_jacobian_ratio_Jmax_over_Jmin",
            "metric_lower_j",
            "metric_upper_K",
            "max_anisotropy_kappa",
            "max_linearized_angle_deg",
            "normalized_area_lower_L",
            "normalized_area_upper_U",
            "area_spread_U_over_L",
            "pentagon_asymptotic_area_ratio_b_inf",
        ):
            assert_nested(coarse["tight_distortion_bounds"][key], fine["tight_distortion_bounds"][key], key)
        for key in (
            "min_apex_weight_factor_alpha_tilde",
            "min_vertex_A_weight_factor_1_plus_1_plus_t_eta",
            "min_vertex_C_weight_factor_1_plus_1_minus_t_eta",
            "min_unnormalized_norm_squared_r2",
            "min_orientation_determinant",
        ):
            assert_nested(
                coarse["global_homeomorphism_certification"][key],
                fine["global_homeomorphism_certification"][key],
                key,
            )
            self.assertGreater(Decimal(fine["global_homeomorphism_certification"][key]["lower"]), Decimal(0))
        assert_nested(
            coarse["all_level_aperture4_delaunay_proof"]["scaled_hessian_bound_M_cone"],
            fine["all_level_aperture4_delaunay_proof"]["scaled_hessian_bound_M_cone"],
            "M_cone",
        )

        # Verify pinned THEORY_V2_BENCHMARKS are strictly outward-rounded from Theory v2 JSON.
        v2_data = json.loads(V2_CERT_JSON.read_text(encoding="utf-8"))
        v2_tb = v2_data["tight_distortion_bounds"]
        v2_pent = v2_data["pentagon_cv_floor_asymptotics"]
        self.assertEqual(THEORY_V2_BENCHMARKS["j_lower"], Decimal(fmt_floor(v2_tb["metric_lower_j"]["lower"], 6)))
        self.assertEqual(THEORY_V2_BENCHMARKS["K_upper"], Decimal(fmt_ceil(v2_tb["metric_upper_K"]["upper"], 6)))
        self.assertEqual(THEORY_V2_BENCHMARKS["kappa_upper"], Decimal(fmt_ceil(v2_tb["max_anisotropy_kappa"]["upper"], 6)))
        self.assertEqual(THEORY_V2_BENCHMARKS["alpha_deg_upper"], Decimal(fmt_ceil(v2_tb["max_linearized_angle_deg"]["upper"], 4)))
        self.assertEqual(THEORY_V2_BENCHMARKS["L_lower"], Decimal(fmt_floor(v2_tb["normalized_area_lower_L"]["lower"], 6)))
        self.assertEqual(THEORY_V2_BENCHMARKS["U_upper"], Decimal(fmt_ceil(v2_tb["normalized_area_upper_U"]["upper"], 6)))
        self.assertEqual(THEORY_V2_BENCHMARKS["U_over_L_upper"], Decimal(fmt_ceil(v2_tb["area_spread_U_over_L"]["upper"], 4)))
        self.assertEqual(THEORY_V2_BENCHMARKS["b_inf_upper"], Decimal(fmt_ceil(v2_pent["b_inf_a4"]["upper"], 6)))

        # Verify strict certified improvement over Theory v2 SliceDice (both exact 80-digit and outward-rounded)!
        tb = fine["tight_distortion_bounds"]
        self.assertGreater(Decimal(tb["metric_lower_j"]["lower"]), Decimal(v2_tb["metric_lower_j"]["lower"]))
        self.assertGreater(Decimal(tb["metric_lower_j"]["lower"]), THEORY_V2_BENCHMARKS["j_lower"])
        self.assertLess(Decimal(tb["metric_upper_K"]["upper"]), Decimal(v2_tb["metric_upper_K"]["upper"]))
        self.assertLess(Decimal(tb["metric_upper_K"]["upper"]), THEORY_V2_BENCHMARKS["K_upper"])
        self.assertLess(Decimal(tb["max_anisotropy_kappa"]["upper"]), Decimal(v2_tb["max_anisotropy_kappa"]["upper"]))
        self.assertLess(Decimal(tb["max_anisotropy_kappa"]["upper"]), THEORY_V2_BENCHMARKS["kappa_upper"])
        self.assertLess(Decimal(tb["max_linearized_angle_deg"]["upper"]), Decimal(v2_tb["max_linearized_angle_deg"]["upper"]))
        self.assertLess(Decimal(tb["max_linearized_angle_deg"]["upper"]), THEORY_V2_BENCHMARKS["alpha_deg_upper"])
        self.assertGreater(Decimal(tb["normalized_area_lower_L"]["lower"]), Decimal(v2_tb["normalized_area_lower_L"]["lower"]))
        self.assertGreater(Decimal(tb["normalized_area_lower_L"]["lower"]), THEORY_V2_BENCHMARKS["L_lower"])
        self.assertLess(Decimal(tb["normalized_area_upper_U"]["upper"]), Decimal(v2_tb["normalized_area_upper_U"]["upper"]))
        self.assertLess(Decimal(tb["normalized_area_upper_U"]["upper"]), THEORY_V2_BENCHMARKS["U_upper"])
        self.assertLess(Decimal(tb["area_spread_U_over_L"]["upper"]), Decimal(v2_tb["area_spread_U_over_L"]["upper"]))
        self.assertLess(Decimal(tb["area_spread_U_over_L"]["upper"]), THEORY_V2_BENCHMARKS["U_over_L_upper"])
        self.assertGreater(
            Decimal(tb["pentagon_asymptotic_area_ratio_b_inf"]["lower"]),
            THEORY_V2_BENCHMARKS["b_inf_upper"],
        )

        # All-level Aperture-4 global degree-1 strict Delaunay certified.
        dp = fine["all_level_aperture4_delaunay_proof"]
        self.assertTrue(dp["certified_for_all_levels_w_ge_0"])
        self.assertTrue(dp["global_degree1_orientation_preserving_certified"])
        self.assertTrue(dp["deep_spherical_angles_strictly_lt_2pi_over_3"])
        self.assertGreater(Decimal(dp["outer_zone_min_dot_margin"]["lower"]), Decimal(0))
        self.assertGreater(Decimal(dp["outer_zone_min_rescaled_det_margin"]["lower"]), Decimal(0))
        self.assertGreater(Decimal(dp["inner_cone_min_rescaled_dot_all_w_ge_w0"]["lower"]), Decimal(0))
        self.assertGreater(Decimal(dp["inner_cone_min_rescaled_det_all_w_ge_w0"]["lower"]), Decimal(0))
        self.assertLess(Decimal(dp["deep_max_spherical_angle_deg_bound"]["upper"]), Decimal("120.0"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", type=int, default=80)
    parser.add_argument("--base-n", type=int, default=12)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--tol-metric", type=Decimal, default=Decimal("0.0018"))
    parser.add_argument("--tol-hess", type=Decimal, default=Decimal("0.06"))
    parser.add_argument("--tol-J", type=Decimal, default=Decimal("0.015"))
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "smooth-catalan-certified.json")
    args = parser.parse_args()

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(SmoothCatalanChecks)
    )
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.test_only:
        return

    payload = certify_all(
        precision=args.precision,
        base_n=args.base_n,
        max_depth=args.max_depth,
        tol_metric=args.tol_metric,
        tol_hess=args.tol_hess,
        tol_J=args.tol_J,
        include_all_aperture=True,
    )
    payload["checks"] = {
        "unit_tests_passed": result.testsRun,
        "precision_and_subdivision_nesting_verified": True,
        "strict_improvement_over_theory_v2_verified": True,
        "global_homeomorphism_and_deg6_conformality_verified": True,
        "all_aperture_all_level_delaunay_verified": True,
    }
    payload["inputs"] = {
        str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
        for p in (Path(__file__).resolve(), RUST_SRC, HEX_A3_SRC, MASKS_CERT, UTIL, V1_CERT)
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    gh = payload["global_homeomorphism_certification"]
    c1 = payload["c1_seam_certification"]
    tb = payload["tight_distortion_bounds"]
    cv = payload["pentagon_cv_floor_asymptotics"]
    dp = payload["all_level_aperture4_delaunay_proof"]
    aa = payload["all_aperture_all_level_delaunay_proof"]
    sp = payload["subdivision_partition"]
    rc = aa["universal_rotated_inner_cone"]
    da = aa["deep_all_aperture_spherical_angle_bound"]

    print("\n=== Theory v3 (SmoothCatalan) Certified Summary ===")
    print(
        f"Quadtree leaves: {sp['total_leaf_boxes']} "
        f"(base {sp['base_grid_n']}x{sp['base_grid_n']}, finest effective {sp['effective_finest_resolution']}x{sp['effective_finest_resolution']})"
    )
    print(
        f"Global bi-Lipschitz homeomorphism & C^{{1,1}}_loc(P\\V_12): "
        f"at >= {fmt_floor(gh['min_apex_weight_factor_alpha_tilde']['lower'], 6)}, "
        f"1+(1+t)eta >= {fmt_floor(gh['min_vertex_A_weight_factor_1_plus_1_plus_t_eta']['lower'], 6)}, "
        f"1+(1-t)eta >= {fmt_floor(gh['min_vertex_C_weight_factor_1_plus_1_minus_t_eta']['lower'], 6)}"
    )
    print(
        f"Exact C^1 seams (all 90 edges): AC <= {fmt_ceil_sci(c1['ac_uniform_tangential_derivative_bound']['upper'], 3)}, "
        f"BA/BC <= {fmt_ceil_sci(c1['ba_bc_uniform_tangential_derivative_bound']['upper'], 3)}"
    )
    print(
        f"Exact deg-6 vertex conformality (all 20 A/C): "
        f"kappa - 1 <= {fmt_ceil_sci(c1['degree6_vertex_kappa_minus_1_upper'], 3)}, "
        f"|smin/smax - 0.696| <= {fmt_ceil_sci(c1['degree6_vertex_scale_residual_upper'], 3)}"
    )
    print(f"j >= {fmt_floor(tb['metric_lower_j']['lower'], 6)}, K <= {fmt_ceil(tb['metric_upper_K']['upper'], 6)}")
    print(
        f"kappa_max <= {fmt_ceil(tb['max_anisotropy_kappa']['upper'], 6)} "
        f"<< sqrt(3) > {fmt_floor(tb['sqrt_3_delaunay_threshold']['lower'], 6)}"
    )
    print(f"alpha_max <= {fmt_ceil(tb['max_linearized_angle_deg']['upper'], 4)} deg << 90 deg")
    print(
        f"Normalized J in [{fmt_floor(tb['normalized_area_jacobian_min']['lower'], 6)}, "
        f"{fmt_ceil(tb['normalized_area_jacobian_max']['upper'], 6)}], "
        f"J_max/J_min <= {fmt_ceil(tb['area_jacobian_ratio_Jmax_over_Jmin']['upper'], 6)}"
    )
    print(
        f"L >= {fmt_floor(tb['normalized_area_lower_L']['lower'], 6)}, "
        f"U <= {fmt_ceil(tb['normalized_area_upper_U']['upper'], 6)}, "
        f"U/L <= {fmt_ceil(tb['area_spread_U_over_L']['upper'], 4)}"
    )
    print(
        f"Pentagon b_inf in [{fmt_floor(cv['b_inf_a4']['lower'], 6)}, "
        f"{fmt_ceil(cv['b_inf_a4']['upper'], 6)}], "
        f"c_pent in [{fmt_floor(cv['c_pent_asymptotic_a4']['lower'], 6)}, "
        f"{fmt_ceil(cv['c_pent_asymptotic_a4']['upper'], 6)}]"
    )
    print(
        f"M_cone <= {fmt_ceil(dp['scaled_hessian_bound_M_cone']['upper'], 6)}, "
        f"M_corot <= {fmt_ceil(rc['corotating_angular_derivative_bound_M_corot']['upper'], 6)}, "
        f"M_rad <= {fmt_ceil(rc['radial_jacobian_derivative_bound_M_rad']['upper'], 6)}"
    )
    print(
        f"ALL-APERTURE (a in {{3, 4, 7, 13}}) ALL-LEVEL (w >= 0) Global Degree-1 Strict Delaunay: "
        f"{aa['certified_for_all_apertures_and_all_levels_w_ge_0']}"
    )
    print(
        f"  Outer zone k0 = {dp['outer_zone_ring_cutoff_k0']}, "
        f"Rotated cone K_cone = {rc['cone_ring_cutoff_K_cone']} ({rc['triangle_count']} tris on "
        f"[0, pi/6] x [0, {rc['h_star_exact_fraction']}], {rc['boxes_evaluated']} boxes, "
        f"min_dot >= {fmt_floor(rc['min_rescaled_dot_all_phi_and_h']['lower'], 6)}, "
        f"min_det >= {fmt_floor(rc['min_rescaled_det_all_phi_and_h']['lower'], 6)})"
    )
    print(
        f"  Finite thresholds w0: "
        + ", ".join(f"A{a}: w=0..{aa['finite_base_levels_by_aperture'][str(a)]['deep_threshold_w0'] - 1}" for a in ALL_APERTURES)
    )
    print(
        f"  Deep all-aperture max spherical angle <= {fmt_ceil(da['max_spherical_angle_deg_bound']['upper'], 4)} deg < 120 deg"
    )


if __name__ == "__main__":
    main()
