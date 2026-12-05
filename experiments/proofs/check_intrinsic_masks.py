#!/usr/bin/env python3
"""Exact finite certificate for the intrinsic refinement masks.

Run with Python 3.10+ from any working directory; standard library only.
This reconstructs the small Rust mask/adjacency rules in rational arithmetic.
It parses A13's integer tables and pins both source files by SHA-256. It is
not a Rust parser, an f64 error proof, or a proof of spherical Delaunayness.
The accompanying local-theory section supplies the geometric induction.
"""

from __future__ import annotations

import ast
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
SOURCE_HASHES = {
    "src/hex_geometry.rs": "f0d8bcd9cc5d4c945a52c11cb2afc4e8bf4973eaaad15f98e9fab97e94841e22",
    "src/hex_a3.rs": "728a56a7209bc8da7204574ffb78976375a216201b20044264ada215b41a1423",
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def integer_table(source, name):
    match = re.search(r"const " + re.escape(name) + r"\s*:[^=]*=\s*(\[.*?\]);", source, re.S)
    require(match is not None, f"missing Rust table {name}")
    return tuple(tuple(row) for row in ast.literal_eval(match.group(1)))


def divide(v, denominator):
    return tuple(Q(x, denominator) for x in v)


def unit(i):
    return tuple(Q(int(i == j)) for j in range(3))


def cyclic(v, e):
    return tuple(v[(i - e) % 3] for i in range(3))


def masks(a, weights, center):
    if a == 3:
        return [(unit(e), cyclic(divide((2, 2, -1), 3), e), divide((1, 1, 1), 3)) for e in range(3)]
    if a == 4:
        ab, bc, ca = (divide(v, 2) for v in ((1, 1, 0), (0, 1, 1), (1, 0, 1)))
        return [(unit(0), ab, ca), (ab, unit(1), bc), (ca, bc, unit(2)), (ab, bc, ca)]
    if a == 7:
        out = []
        for e in range(3):
            fa, fb, ga = (cyclic(divide(v, 7), e) for v in ((4, 1, 2), (2, 4, 1), (5, 3, -1)))
            out.extend([(unit(e), ga, fa), (fa, ga, fb)])
        return out + [tuple(divide(v, 7) for v in ((1, 2, 4), (4, 1, 2), (2, 4, 1)))]
    out = [tuple(divide(weights[i], 13) for i in row) for row in center]
    for e in range(3):
        fa, fm, fb, ga, gm = (cyclic(divide(v, 13), e) for v in
                             ((9, 1, 3), (6, 5, 2), (3, 9, 1), (10, 4, -1), (7, 8, -2)))
        out.extend([(unit(e), ga, fa), (fa, ga, fm), (fm, gm, fb)])
    return out


def reflect(v, source_axis, target_axis):
    """Coordinate continuation from source to its oriented adjacent chart."""
    out = [Q(0)] * 3
    out[target_axis] = -v[source_axis]
    out[(target_axis + 1) % 3] = v[(source_axis + 2) % 3] + v[source_axis]
    out[(target_axis + 2) % 3] = v[(source_axis + 1) % 3] + v[source_axis]
    return tuple(out)


def clip_halfspace(poly, axis):
    out = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        if p[axis] >= 0:
            out.append(p)
        if (p[axis] < 0 < q[axis]) or (q[axis] < 0 < p[axis]):
            t = p[axis] / (p[axis] - q[axis])
            out.append(tuple(x + t * (y - x) for x, y in zip(p, q)))
    return out


def relative_area(poly):
    """Area / parent area in the (b1,b2) affine chart."""
    return abs(sum(p[1] * q[2] - q[1] * p[2] for p, q in zip(poly, poly[1:] + poly[:1])))


def clipped_area(triangle):
    poly = list(triangle)
    for axis in range(3):
        poly = clip_halfspace(poly, axis)
    return relative_area(poly)


def center_edge(center, a, b):
    for local, row in enumerate(center):
        for axis in range(3):
            if {row[(axis + 1) % 3], row[(axis + 2) % 3]} == {a, b}:
                return local, axis
    raise AssertionError("missing aperture-13 center edge")


def adjacent(a, local, axis, j, center, perm):
    """(old crossed edge or None, new local index, reciprocal new slot).

    j is the reciprocal slot of the old edge actually crossed. Every return
    uses at most one old neighbor, so checking all j=0,1,2 is exhaustive.
    """
    if a == 3:
        e = local
        if axis == 1:
            return (e + 1) % 3, (j + 1) % 3, 2
        return (e + 2) % 3, (j + (1 if axis == 0 else 2)) % 3, 0 if axis == 0 else 1
    if a == 4:
        if local == 3:
            corner = (axis + 2) % 3
            return None, corner, corner
        if axis == local:
            return None, 3, (local + 1) % 3
        corner = (j + (2 if local == (axis + 1) % 3 else 1)) % 3
        return axis, corner, j
    if a == 7:
        if local == 6:
            return None, 2 * axis + 1, 1
        e = local // 2
        if local % 2 == 0:
            if axis == 0:
                return None, 2 * e + 1, 2
            if axis == 1:
                return (e + 1) % 3, 2 * ((j + 1) % 3), 2
            return (e + 2) % 3, 2 * ((j + 2) % 3), 1
        if axis == 0:
            return (e + 2) % 3, 2 * ((j + 1) % 3) + 1, 0
        if axis == 1:
            return None, 6, e
        return None, 2 * e, 0
    if local < 4:
        row = center[local]
        a0, b0 = row[(axis + 1) % 3], row[(axis + 2) % 3]
        for other, vertices in enumerate(center):
            if other != local:
                for k in range(3):
                    if {vertices[(k + 1) % 3], vertices[(k + 2) % 3]} == {a0, b0}:
                        return None, other, k
        for e, p in enumerate(perm):
            for t, x, y in ((1, p[0], p[3]), (2, p[3], p[5])):
                if {x, y} == {a0, b0}:
                    return None, 4 + 3 * e + t, 1
        raise AssertionError("unpaired aperture-13 center edge")
    e, t = divmod(local - 4, 3)
    if t == 0:
        if axis == 0:
            return None, local + 1, 2
        if axis == 1:
            return (e + 1) % 3, 4 + 3 * ((j + 1) % 3), 2
        return (e + 2) % 3, 4 + 3 * ((j + 2) % 3), 1
    if axis == 0:
        return (e + 2) % 3, 4 + 3 * ((j + 1) % 3) + (2 if t == 1 else 1), 0
    if axis == 1:
        c, k = center_edge(center, perm[e][0 if t == 1 else 3], perm[e][3 if t == 1 else 5])
        return None, c, k
    if t == 1:
        return None, local - 1, 0
    return (e + 2) % 3, 4 + 3 * ((j + 1) % 3) + 2, 2


def expected_corners(a, local, j, weights, center, perm):
    """Birth-site ownership specified by vertices_unchecked / vertices_four."""
    if a == 3:
        e = local
        c = divide((1, 1, 1), 3)
        return unit(e), reflect(c, j, (e + 2) % 3), c
    if a == 4:
        return masks(a, weights, center)[local]  # midpoint identity is checked below
    if a == 7:
        birth = [divide(v, 7) for v in ((1, 2, 4), (4, 1, 2), (2, 4, 1))]
        if local == 6:
            return tuple(birth)
        e = local // 2
        fa, fb = birth[(e + 1) % 3], birth[(e + 2) % 3]
        ga = reflect(birth[j], j, (e + 2) % 3)
        return (unit(e), ga, fa) if local % 2 == 0 else (fa, ga, fb)
    birth = [divide(row, 13) for row in weights]
    if local < 4:
        return tuple(birth[label] for label in center[local])
    e, t = divmod(local - 4, 3)
    fa, fm, fb = (birth[perm[e][label]] for label in (0, 3, 5))
    ga = reflect(birth[perm[(j + 1) % 3][5]], j, (e + 2) % 3)
    gm = reflect(birth[perm[(j + 1) % 3][3]], j, (e + 2) % 3)
    return ((unit(e), ga, fa), (fa, ga, fm), (fm, gm, fb))[t]


def main():
    for name, expected in SOURCE_HASHES.items():
        actual = sha256((ROOT / name).read_bytes()).hexdigest()
        require(actual == expected, f"SOURCE DRIFT {name}: expected {expected}, got {actual}; review reconstruction before updating pin")
        print(f"source {name}: {actual}")
    source = (ROOT / "src/hex_a3.rs").read_text(encoding="utf-8")
    weights, center, perm = (integer_table(source, name) for name in ("A13_WEIGHTS", "A13_CENTER", "A13_PERM"))
    expected_own = {3: Q(1, 2), 4: Q(1), 7: Q(11, 14), 13: Q(11, 13)}
    expected_incoming = {3: Q(1, 6), 4: Q(0), 7: Q(1, 14), 13: Q(2, 39)}
    expected_count = {3: 6, 4: 4, 7: 13, 13: 22}
    adjacency_count = birth_count = 0
    for a in (3, 4, 7, 13):
        ms = masks(a, weights, center)
        require(len(ms) == a, "wrong number of masks")
        for local, triangle in enumerate(ms):
            for v in triangle:
                require(sum(v) == 1, "non-affine corner")
                # alpha*z lies in Z[omega], omega^2=omega-1.
                x, y = v[1], v[2]
                if a == 4:
                    pair = (2*x, 2*y)
                else:
                    h = {3: 1, 7: 2, 13: 3}[a]
                    pair = (h*x-y, x+(h+1)*y)
                require(all(t.denominator == 1 for t in pair), "corner outside refined lattice")
            dx = triangle[1][1] - triangle[0][1]
            dy = triangle[1][2] - triangle[0][2]
            ex = triangle[2][1] - triangle[0][1]
            ey = triangle[2][2] - triangle[0][2]
            require((ex, ey) == (-dy, dx+dy), "non-equilateral/orientation-reversing mask")
            require(dx*dx + dx*dy + dy*dy == Q(1, a), "wrong edge scale")
            require(dx*ey-dy*ex == Q(1, a), "wrong oriented area")
            negative = [i for i in range(3) if any(v[i] < 0 for v in triangle)]
            require(len(negative) <= 1, "more than one crossed parent edge")
            if negative:
                i = negative[0]
                require(all(v[k]+v[i] >= 0 for v in triangle for k in range(3) if k != i), "one fold does not return to a parent simplex")
            for j in range(3):
                require(triangle == expected_corners(a, local, j, weights, center, perm), "birth/retained ownership mismatch")
                birth_count += 3
                for axis in range(3):
                    old_edge, other, k = adjacent(a, local, axis, j, center, perm)
                    neighbor = ms[other] if old_edge is None else tuple(reflect(v, j, old_edge) for v in ms[other])
                    require(triangle[(axis+1)%3] == neighbor[(k+2)%3] and triangle[(axis+2)%3] == neighbor[(k+1)%3], f"adjacency mismatch a={a} local={local} axis={axis} reciprocal={j}")
                    adjacency_count += 1
        # The A4 midpoint is independent of which incident face supplies it.
        if a == 4:
            for i in range(3):
                mid = tuple(Q(0) if k == i else Q(1, 2) for k in range(3))
                for j in range(3):
                    other = tuple(Q(0) if k == j else Q(1, 2) for k in range(3))
                    require(reflect(other, j, i) == mid, "midpoint owner mismatch")
        own = sum(clipped_area(m) for m in ms)
        require(own == expected_own[a], "wrong native clipped area")
        candidates = [tuple(sorted(m)) for m in ms if clipped_area(m)]
        incoming = []
        for i in range(3):
            totals = []
            for j in range(3):
                developed = [tuple(reflect(v, j, i) for v in m) for m in ms]
                entering = [m for m in developed if clipped_area(m)]
                require(len(entering) == len({tuple(sorted(m)) for m in entering}), "duplicate incoming elementary triangle")
                totals.append(sum(clipped_area(m) for m in entering))
                # Every possible reciprocal labeling gives the same set.
                if j == 0:
                    reference = {tuple(sorted(m)) for m in entering}
                    candidates.extend(reference)
                require({tuple(sorted(m)) for m in entering} == reference, "reciprocal labeling changes tiling")
            require(totals == [expected_incoming[a]]*3, "wrong incoming clipped area")
            incoming.append(totals[0])
        require(len(candidates) == len(set(candidates)) == expected_count[a], "duplicate elementary triangle")
        require(own + sum(incoming) == 1, "parent face is not completely tiled")
        print(f"A{a}: {a} exact oriented similarities; one-crossing OK; own={own}, per-edge incoming={incoming[0]}; {len(candidates)} distinct clipped lattice triangles; area=1; all adjacency/birth identities OK")
    print(f"PASS: {sum((3,4,7,13))} masks, {adjacency_count} oriented adjacency cases, {birth_count} birth-corner identities; no floating-point arithmetic")


if __name__ == "__main__":
    main()
