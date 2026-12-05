"""Host-only validated AMR topology, multigrid bridge, and lazy PyTorch CUDA operators.

This module enforces strict host/GPU import isolation: importing
`AmrFiniteVolumeTopology`, `AmrTransferPair`, `build_amr_transfer`, or
`build_amr_multigrid` NEVER imports `torch` or `tinygrad`. Accessing
`TorchAmrFiniteVolumeOperator` lazily loads PyTorch via PEP 562 `__getattr__`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ._npz import read_safe_npz
from .multigrid import (
    ConservativeMultigrid,
    GalerkinCoarsener,
    SparseFiniteVolumeLevel,
    TransferPair,
)

SCHEMA = "catalan-amr-finite-volume-v1"
UNITS = {
    "areas": "steradians",
    "edgeDistances": "radians",
    "dualLengths": "radians",
    "conductances": "dimensionless",
}
AREA_TOLERANCE = 1e-9
VORONOI_TOLERANCE = 1e-9
MIN_VALENCE = 3
MAX_VALENCE = 255
MAX_LTS_TIER = 12
MAX_LTS_MACRO_STEPS = 10_000
_MAX_METADATA_BYTES = 1_048_576
_REQUIRED_FIELDS = {
    "schema",
    "sites",
    "cellLevels",
    "areas",
    "offsets",
    "neighbors",
    "edgeDistances",
    "dualLengths",
    "conductances",
    "radiusMeters",
    "maxStableUnitStep",
    "ltsTiers",
    "lawsonFlips",
    "minDelaunayMargin",
}
_OPTIONAL_FIELDS = {"degrees", "areaClosureError", "maxOrthogonalityError", "units"}
_CACHE_ARRAYS = (
    "sites",
    "cellLevels",
    "areas",
    "offsets",
    "neighbors",
    "edgeDistances",
    "dualLengths",
    "conductances",
    "ltsTiers",
)

_TORCH_OPERATOR_CLS = None


def _check_int(value, low: int, high: int, name: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid {name}")
    return value


def _check_pos_float(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _check_nonneg_float(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def _reject_bool_or_str(value, name: str) -> None:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must contain numeric values")
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (bool, str, bytes)):
                raise ValueError(f"{name} must contain numeric values")
            if isinstance(item, (list, tuple)):
                _reject_bool_or_str(item, name)


def _float_array(value, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    if isinstance(value, np.ndarray):
        raw = value
    else:
        _reject_bool_or_str(value, name)
        raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain numeric values")
    if raw.shape != expected_shape:
        raise ValueError(f"invalid shape for {name}")
    try:
        arr = raw.astype(np.float64, copy=False)
    except OverflowError as exc:
        raise ValueError(f"overflow converting {name} to float64") from exc
    if not np.isfinite(arr).all():
        raise ValueError(f"nonfinite values in {name}")
    return arr


def _int_array(value, expected_len: int, name: str, dtype=np.int64) -> np.ndarray:
    info = np.iinfo(dtype)
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.shape != (expected_len,):
            raise ValueError(f"invalid shape for {name}")
        if value.dtype.kind not in "iu":
            raise ValueError(f"{name} must be integer values")
        if value.size > 0:
            vmin = int(value.min())
            vmax = int(value.max())
            if vmin < info.min or vmax > info.max:
                raise ValueError(f"{name} values out of range for {np.dtype(dtype).name}")
        return value.astype(dtype, copy=True)
    if not isinstance(value, (list, tuple)) or len(value) != expected_len:
        raise ValueError(f"invalid length for {name}")
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must contain integer values")
        iv = int(v)
        if iv < info.min or iv > info.max:
            raise ValueError(f"{name} values out of range for {np.dtype(dtype).name}")
    try:
        return np.asarray(value, dtype=dtype)
    except OverflowError as exc:
        raise ValueError(f"{name} values overflow {np.dtype(dtype).name}") from exc


def _normalize_rows(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _spherical_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * np.arctan2(np.linalg.norm(b - a, axis=-1), np.linalg.norm(b + a, axis=-1))


def _circumcenter_tangent(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Cancellation-free spherical circumcenter matching `src/hex_metric.rs::circumcenter`."""
    u = b - a
    v = c - a
    e = u - a * float(np.dot(a, u))
    e = e / float(np.linalg.norm(e))
    f = np.cross(a, e)
    f = f / float(np.linalg.norm(f))
    u1, u2 = float(np.dot(u, e)), float(np.dot(u, f))
    v1, v2 = float(np.dot(v, e)), float(np.dot(v, f))
    det = u1 * v2 - u2 * v1
    if det < 0.0:
        u, v = v, u
        u1, u2, v1, v2 = v1, v2, u1, u2
        det = -det
    if not math.isfinite(det) or det <= 0.0:
        raise ValueError("degenerate spherical triangle for circumcenter")
    r = 0.5 * float(np.dot(u, u))
    s = 0.5 * float(np.dot(v, v))
    x = (r * v2 - s * u2) / det
    y = (u1 * s - v1 * r) / det
    cc = a + x * e + y * f
    return cc / float(np.linalg.norm(cc))


def _tangent_basis(origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = int(np.argmin(np.abs(origin)))
    basis = np.zeros(3, dtype=np.float64)
    basis[axis] = 1.0
    e1 = basis - origin * float(np.dot(origin, basis))
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(origin, e1)
    return e1, e2


def _sutherland_hodgman_3d(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Exact 3D great-circle Sutherland-Hodgman intersection of two CCW convex spherical polygons."""
    output = np.asarray(subject, dtype=np.float64)
    clip_arr = np.asarray(clip, dtype=np.float64)
    n_clip = len(clip_arr)
    eps = 1e-14
    for i in range(n_clip):
        if len(output) < 3:
            return np.empty((0, 3), dtype=np.float64)
        a = clip_arr[i]
        b = clip_arr[(i + 1) % n_clip]
        n = np.cross(a, b)
        nn = float(np.linalg.norm(n))
        if nn < 1e-15:
            continue
        n /= nn
        dots = output @ n
        if np.all(dots >= -eps):
            continue
        if np.all(dots <= eps):
            return np.empty((0, 3), dtype=np.float64)

        new_pts: list[np.ndarray] = []
        m = len(output)
        for j in range(m):
            p = output[j]
            q = output[(j + 1) % m]
            dp = float(dots[j])
            dq = float(dots[(j + 1) % m])
            p_in = dp >= -eps
            q_in = dq >= -eps
            if p_in and q_in:
                new_pts.append(q)
            elif p_in and not q_in:
                denom = dp - dq
                if abs(denom) > 1e-15:
                    inter = p + (dp / denom) * (q - p)
                    inorm = float(np.linalg.norm(inter))
                    if inorm > 1e-15:
                        new_pts.append(inter / inorm)
            elif (not p_in) and q_in:
                denom = dq - dp
                if abs(denom) > 1e-15:
                    inter = q + (dq / denom) * (p - q)
                    inorm = float(np.linalg.norm(inter))
                    if inorm > 1e-15:
                        new_pts.append(inter / inorm)
                new_pts.append(q)
        if len(new_pts) < 3:
            return np.empty((0, 3), dtype=np.float64)
        output = np.asarray(new_pts, dtype=np.float64)
    return output


def _spherical_polygon_area_3d(verts: np.ndarray) -> float:
    """Exact van Oosterom-Strackee spherical solid angle of a convex spherical polygon on S^2."""
    m = len(verts)
    if m < 3:
        return 0.0
    v0 = verts[0]
    area = 0.0
    for i in range(1, m - 1):
        a = verts[i]
        b = verts[i + 1]
        num = float(np.dot(v0, np.cross(a, b)))
        den = 1.0 + float(np.dot(v0, a)) + float(np.dot(v0, b)) + float(np.dot(a, b))
        area += 2.0 * math.atan2(num, den)
    return abs(area)


def _spherical_polygon_intersection_area(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    inter = _sutherland_hodgman_3d(poly_a, poly_b)
    return _spherical_polygon_area_3d(inter)


def _voronoi_areas_and_dual_lengths(
    sites: np.ndarray,
    offsets: np.ndarray,
    neighbors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Cell areas `[N]` and per-CSR-entry dual lengths `[nnz]` of the polygons `voronoi_polygons()` builds.

    Vectorised form of `AmrFiniteVolumeTopology.voronoi_polygons` followed by
    `_spherical_polygon_area_3d` per cell and the arc between consecutive polygon vertices per face.
    """
    n = len(sites)
    deg = np.diff(offsets)
    nnz = len(neighbors)
    row = np.repeat(np.arange(n, dtype=np.int64), deg)

    # Tangent basis per cell, as `_tangent_basis`.
    axis = np.argmin(np.abs(sites), axis=1)
    basis = np.zeros_like(sites)
    basis[np.arange(n), axis] = 1.0
    e1 = basis - sites * np.einsum("ij,ij->i", sites, basis)[:, None]
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(sites, e1)

    # Sort each row's neighbors CCW around the cell site.
    rel = sites[neighbors] - sites[row]
    ang = np.arctan2(np.einsum("ij,ij->i", rel, e2[row]), np.einsum("ij,ij->i", rel, e1[row]))
    order = np.lexsort((ang, row))
    nbr_ccw = neighbors[order]
    start = offsets[:-1][row]
    pos = np.arange(nnz, dtype=np.int64) - start
    nxt = start + (pos + 1) % deg[row]
    prv = start + (pos - 1) % deg[row]

    # Polygon vertex k = circumcenter(site, nbr_k, nbr_{k+1}), as `_circumcenter_tangent`.
    a = sites[row]
    u = sites[nbr_ccw] - a
    v = sites[nbr_ccw[nxt]] - a
    e = u - a * np.einsum("ij,ij->i", a, u)[:, None]
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    f = np.cross(a, e)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    u1, u2 = np.einsum("ij,ij->i", u, e), np.einsum("ij,ij->i", u, f)
    v1, v2 = np.einsum("ij,ij->i", v, e), np.einsum("ij,ij->i", v, f)
    det = u1 * v2 - u2 * v1
    neg = det < 0.0
    u, v = np.where(neg[:, None], v, u), np.where(neg[:, None], u, v)
    u1, u2, v1, v2 = np.where(neg, v1, u1), np.where(neg, v2, u2), np.where(neg, u1, v1), np.where(neg, u2, v2)
    det = np.abs(det)
    if not np.isfinite(det).all() or np.any(det <= 0.0):
        raise ValueError("degenerate spherical triangle for circumcenter")
    r = 0.5 * np.einsum("ij,ij->i", u, u)
    s = 0.5 * np.einsum("ij,ij->i", v, v)
    x = (r * v2 - s * u2) / det
    y = (u1 * s - v1 * r) / det
    ring = a + x[:, None] * e + y[:, None] * f
    ring /= np.linalg.norm(ring, axis=1, keepdims=True)

    # Fan from each polygon's first vertex, as `_spherical_polygon_area_3d`.
    v0 = ring[start]
    rb = ring[nxt]
    num = np.einsum("ij,ij->i", v0, np.cross(ring, rb))
    den = 1.0 + np.einsum("ij,ij->i", v0, ring) + np.einsum("ij,ij->i", v0, rb) + np.einsum("ij,ij->i", ring, rb)
    fan = (pos >= 1) & (pos <= deg[row] - 2)
    areas = np.abs(np.bincount(row, weights=np.where(fan, 2.0 * np.arctan2(num, den), 0.0), minlength=n))

    # The face shared with neighbor k joins polygon vertices k - 1 and k.
    dual_lengths = np.empty(nnz, dtype=np.float64)
    dual_lengths[order] = _spherical_angle(ring[prv], ring)
    return areas, dual_lengths


class AmrFiniteVolumeTopology:
    """Host-only validated variable-valence CSR spherical AMR finite-volume topology."""

    def __init__(self):
        raise TypeError("construct via from_document / from_json / load")

    @property
    def cell_count(self) -> int:
        return int(len(self.areas))

    @property
    def edge_count(self) -> int:
        return int(len(self.neighbors))

    @property
    def max_degree(self) -> int:
        return int(np.max(self.degrees))

    @classmethod
    def from_document(
        cls,
        document: dict,
        *,
        max_cells: int = 1_000_000,
        max_edges: int = 12_000_000,
        strict: bool = True,
    ) -> "AmrFiniteVolumeTopology":
        """Validate a `catalan-amr-finite-volume-v1` document.

        With `strict=True` (default) the cell areas and dual lengths must also agree, to `1e-9`
        relative, with the spherical Voronoi polygons that `voronoi_polygons()` rebuilds from `sites`
        and the CSR neighbors. `strict=False` keeps the previous checks only.
        """
        max_cells = _check_int(max_cells, 1, 2**31 - 1, "max_cells")
        max_edges = _check_int(max_edges, 1, 2**31 - 1, "max_edges")
        if not isinstance(strict, bool):
            raise ValueError("strict must be a bool")
        if not isinstance(document, dict):
            raise ValueError("AMR document must be a JSON object")
        keys = set(document.keys())
        if not _REQUIRED_FIELDS.issubset(keys) or not keys.issubset(_REQUIRED_FIELDS | _OPTIONAL_FIELDS):
            raise ValueError("unsupported AMR finite-volume document fields")
        if document["schema"] != SCHEMA:
            raise ValueError(f"unsupported AMR schema: {document['schema']!r}")
        if "units" in document and document["units"] != UNITS:
            raise ValueError("unsupported AMR unit contract")

        raw_areas = document["areas"]
        if not isinstance(raw_areas, (list, tuple, np.ndarray)) or not 4 <= len(raw_areas) <= max_cells:
            raise ValueError("invalid or over-budget AMR cell count")
        n = len(raw_areas)

        sites = _float_array(document["sites"], (n, 3), "sites")
        norms = np.linalg.norm(sites, axis=1)
        if np.any(np.abs(norms - 1.0) > 1e-9):
            raise ValueError("AMR sites must lie on the unit sphere")

        cell_levels = _int_array(document["cellLevels"], n, "cellLevels", dtype=np.int32)
        if np.any(cell_levels < 0) or np.any(cell_levels > 30):
            raise ValueError("AMR cellLevels out of range [0, 30]")

        areas = _float_array(raw_areas, (n,), "areas")
        if np.any(areas <= 0.0) or np.any(areas > 4.0 * math.pi):
            raise ValueError("AMR cell areas must be positive steradians")
        area_rel_err = abs(float(np.sum(areas)) / (4.0 * math.pi) - 1.0)
        if area_rel_err > AREA_TOLERANCE:
            raise ValueError(f"AMR cell areas do not close to 4*pi (rel err {area_rel_err:.3e})")

        offsets = _int_array(document["offsets"], n + 1, "offsets", dtype=np.int64)
        if offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]):
            raise ValueError("CSR offsets must start at 0 and be non-decreasing")
        nnz = int(offsets[-1])
        if nnz == 0 or nnz > max_edges:
            raise ValueError("invalid or over-budget AMR CSR edge count")

        raw_deg = np.diff(offsets)
        if np.any(raw_deg < MIN_VALENCE) or np.any(raw_deg > MAX_VALENCE):
            raise ValueError(f"AMR cell degrees must lie in [{MIN_VALENCE}, {MAX_VALENCE}]")
        degrees = raw_deg.astype(np.uint8)
        if "degrees" in document:
            doc_deg = _int_array(document["degrees"], n, "degrees", dtype=np.uint8)
            if not np.array_equal(doc_deg, degrees):
                raise ValueError("declared degrees disagree with CSR offsets")

        neighbors = _int_array(document["neighbors"], nnz, "neighbors", dtype=np.int64)
        if np.any(neighbors < 0) or np.any(neighbors >= n):
            raise ValueError("CSR neighbor index out of bounds")

        distances = _float_array(document["edgeDistances"], (nnz,), "edgeDistances")
        dual_lengths = _float_array(document["dualLengths"], (nnz,), "dualLengths")
        conductances = _float_array(document["conductances"], (nnz,), "conductances")
        for name, arr in (
            ("edgeDistances", distances),
            ("dualLengths", dual_lengths),
            ("conductances", conductances),
        ):
            if np.any(arr <= 0.0):
                raise ValueError(f"{name} must be strictly positive")
        if np.any(distances >= math.pi) or np.any(dual_lengths >= math.pi):
            raise ValueError("AMR edge lengths/distances must be minor great-circle arcs")

        row_ids = np.repeat(np.arange(n, dtype=np.int64), raw_deg)
        sites_u = sites / norms[:, None]
        expected_dist = _spherical_angle(sites_u[row_ids], sites_u[neighbors])
        if not np.allclose(distances, expected_dist, rtol=1e-7, atol=1e-8):
            raise ValueError("edgeDistances disagree with geodesic angle between sites")

        expected_cond = dual_lengths / distances
        if not np.allclose(conductances, expected_cond, rtol=32.0 * np.finfo(np.float64).eps, atol=0.0):
            raise ValueError("conductances disagree with dualLengths / edgeDistances")

        # Validate per-row uniqueness, no self-loops, and exact reciprocal edge symmetry.
        row_maps: list[dict[int, int]] = []
        for i in range(n):
            a0, a1 = int(offsets[i]), int(offsets[i + 1])
            row = neighbors[a0:a1]
            if np.any(row == i):
                raise ValueError("AMR CSR contains self-loop")
            row_map = {}
            for k in range(a0, a1):
                j = int(neighbors[k])
                if j in row_map:
                    raise ValueError("AMR CSR contains duplicate neighbor in row")
                row_map[j] = k
            row_maps.append(row_map)

        for i in range(n):
            for j, k_ij in row_maps[i].items():
                k_ji = row_maps[j].get(i)
                if k_ji is None:
                    raise ValueError(f"missing reciprocal AMR edge ({j}, {i})")
                if (
                    distances[k_ij] != distances[k_ji]
                    or dual_lengths[k_ij] != dual_lengths[k_ji]
                    or conductances[k_ij] != conductances[k_ji]
                ):
                    raise ValueError(f"reciprocal edge geometry mismatch on ({i}, {j})")

        if strict:
            calc_areas, calc_dual = _voronoi_areas_and_dual_lengths(sites, offsets, neighbors)
            area_err = float(np.max(np.abs(calc_areas - areas) / areas))
            if not area_err <= VORONOI_TOLERANCE:
                raise ValueError(
                    f"AMR cell areas disagree with the Voronoi polygons of the sites (max rel err {area_err:.3e})"
                )
            dual_err = float(np.max(np.abs(calc_dual - dual_lengths) / dual_lengths))
            if not dual_err <= VORONOI_TOLERANCE:
                raise ValueError(
                    f"AMR dualLengths disagree with the Voronoi polygons of the sites (max rel err {dual_err:.3e})"
                )

        lts_tiers = _int_array(document["ltsTiers"], n, "ltsTiers", dtype=np.uint8)
        if np.any(lts_tiers > MAX_LTS_TIER):
            raise ValueError(f"ltsTiers must be <= {MAX_LTS_TIER}")
        tier_diff = np.abs(lts_tiers[row_ids].astype(np.int32) - lts_tiers[neighbors].astype(np.int32))
        if np.any(tier_diff > 1):
            raise ValueError("ltsTiers violates |tier[i] - tier[j]| <= 1 smoothness invariant")

        radius_meters = _check_pos_float(document["radiusMeters"], "radiusMeters")
        if not math.isfinite(radius_meters * radius_meters):
            raise ValueError("invalid squared radiusMeters")
        declared_step = _check_pos_float(document["maxStableUnitStep"], "maxStableUnitStep")
        row_sums = np.add.reduceat(conductances, offsets[:-1])
        calc_step = float(np.min(areas / row_sums))
        if not math.isclose(declared_step, calc_step, rel_tol=256.0 * np.finfo(np.float64).eps, abs_tol=0.0):
            raise ValueError("maxStableUnitStep disagrees with AMR CSR conductances")

        lawson_flips = _check_int(document["lawsonFlips"], 0, 2**62, "lawsonFlips")
        min_margin = _check_pos_float(document["minDelaunayMargin"], "minDelaunayMargin")
        area_closure_error = (
            _check_nonneg_float(document["areaClosureError"], "areaClosureError")
            if "areaClosureError" in document
            else abs(float(np.sum(areas)) - 4.0 * math.pi)
        )
        max_orthogonality_error = (
            _check_nonneg_float(document["maxOrthogonalityError"], "maxOrthogonalityError")
            if "maxOrthogonalityError" in document
            else None
        )

        obj = object.__new__(cls)
        obj.schema = SCHEMA
        obj.sites = sites.copy()
        obj.cell_levels = cell_levels.copy()
        obj.areas = areas.copy()
        obj.offsets = offsets.copy()
        obj.neighbors = neighbors.copy()
        obj.degrees = degrees.copy()
        obj.edge_distances = distances.copy()
        obj.dual_lengths = dual_lengths.copy()
        obj.conductances = conductances.copy()
        obj.lts_tiers = lts_tiers.copy()
        obj.radius_meters = radius_meters
        # Keep the document's own bound once it agrees with ours; our summation order can land one ulp
        # lower, which would make `diffuse` reject the step the document declares.
        obj.max_stable_unit_step = declared_step
        obj.lawson_flips = lawson_flips
        obj.min_delaunay_margin = min_margin
        obj.area_closure_error = area_closure_error
        obj.max_orthogonality_error = max_orthogonality_error
        for arr in (
            obj.sites,
            obj.cell_levels,
            obj.areas,
            obj.offsets,
            obj.neighbors,
            obj.degrees,
            obj.edge_distances,
            obj.dual_lengths,
            obj.conductances,
            obj.lts_tiers,
        ):
            arr.setflags(write=False)
        return obj

    @classmethod
    def from_json(cls, path: str | Path, **limits) -> "AmrFiniteVolumeTopology":
        return cls.from_document(json.loads(Path(path).read_text(encoding="utf-8")), **limits)

    def to_document(self) -> dict:
        doc = {
            "schema": SCHEMA,
            "sites": self.sites.tolist(),
            "cellLevels": self.cell_levels.tolist(),
            "areas": self.areas.tolist(),
            "offsets": self.offsets.tolist(),
            "neighbors": self.neighbors.tolist(),
            "degrees": self.degrees.tolist(),
            "edgeDistances": self.edge_distances.tolist(),
            "dualLengths": self.dual_lengths.tolist(),
            "conductances": self.conductances.tolist(),
            "radiusMeters": self.radius_meters,
            "maxStableUnitStep": self.max_stable_unit_step,
            "ltsTiers": self.lts_tiers.tolist(),
            "lawsonFlips": self.lawson_flips,
            "minDelaunayMargin": self.min_delaunay_margin,
            "areaClosureError": self.area_closure_error,
            "units": dict(UNITS),
        }
        if self.max_orthogonality_error is not None:
            doc["maxOrthogonalityError"] = self.max_orthogonality_error
        return doc

    def save(self, path: str | Path) -> None:
        meta = {
            "schema": SCHEMA,
            "cellCount": self.cell_count,
            "edgeCount": self.edge_count,
            "radiusMeters": self.radius_meters,
            "maxStableUnitStep": self.max_stable_unit_step,
            "lawsonFlips": self.lawson_flips,
            "minDelaunayMargin": self.min_delaunay_margin,
            "areaClosureError": self.area_closure_error,
            "units": dict(UNITS),
        }
        if self.max_orthogonality_error is not None:
            meta["maxOrthogonalityError"] = self.max_orthogonality_error
        with Path(path).open("wb") as dst:
            np.savez_compressed(
                dst,
                metadata=np.array(json.dumps(meta, allow_nan=False)),
                sites=self.sites,
                cellLevels=self.cell_levels,
                areas=self.areas,
                offsets=self.offsets,
                neighbors=self.neighbors,
                edgeDistances=self.edge_distances,
                dualLengths=self.dual_lengths,
                conductances=self.conductances,
                ltsTiers=self.lts_tiers,
            )

    @classmethod
    def load(cls, path: str | Path, **limits) -> "AmrFiniteVolumeTopology":
        max_cells = _check_int(limits.get("max_cells", 1_000_000), 1, 2**31 - 1, "max_cells")
        max_edges = _check_int(limits.get("max_edges", 12_000_000), 1, 2**31 - 1, "max_edges")
        expected_members = {"metadata.npy", *(name + ".npy" for name in _CACHE_ARRAYS)}
        holder: dict[str, dict] = {}

        def _build_specs(meta_arr: np.ndarray) -> dict[str, dict]:
            try:
                meta = json.loads(meta_arr.item())
            except (ValueError, TypeError) as exc:
                raise ValueError("invalid cached AMR metadata JSON") from exc
            if not isinstance(meta, dict):
                raise ValueError("cached AMR metadata must be a JSON object")
            n = _check_int(meta.get("cellCount"), 4, max_cells, "cached cellCount")
            nnz = _check_int(meta.get("edgeCount"), 1, max_edges, "cached edgeCount")
            required_meta = (
                "schema",
                "radiusMeters",
                "maxStableUnitStep",
                "lawsonFlips",
                "minDelaunayMargin",
            )
            for key in required_meta:
                if key not in meta:
                    raise ValueError(f"missing cached AMR metadata field: {key}")
            holder["meta"] = meta
            return {
                "sites": {"shape": (n, 3), "kinds": "f", "itemsize": 8},
                "cellLevels": {"shape": (n,), "kinds": "iu", "itemsize": 4},
                "areas": {"shape": (n,), "kinds": "f", "itemsize": 8},
                "offsets": {"shape": (n + 1,), "kinds": "iu", "itemsize": 8},
                "neighbors": {"shape": (nnz,), "kinds": "iu", "itemsize": 8},
                "edgeDistances": {"shape": (nnz,), "kinds": "f", "itemsize": 8},
                "dualLengths": {"shape": (nnz,), "kinds": "f", "itemsize": 8},
                "conductances": {"shape": (nnz,), "kinds": "f", "itemsize": 8},
                "ltsTiers": {"shape": (n,), "kinds": "u", "itemsize": 1},
            }

        arrays = read_safe_npz(
            path,
            expected_members=expected_members,
            array_specs=_build_specs,
            metadata_member="metadata.npy",
            max_metadata_bytes=_MAX_METADATA_BYTES,
        )
        meta = holder["meta"]
        doc = {
            "schema": meta.get("schema"),
            "radiusMeters": meta.get("radiusMeters"),
            "maxStableUnitStep": meta.get("maxStableUnitStep"),
            "lawsonFlips": meta.get("lawsonFlips"),
            "minDelaunayMargin": meta.get("minDelaunayMargin"),
            "units": meta.get("units", dict(UNITS)),
            **{name: arrays[name] for name in _CACHE_ARRAYS},
        }
        if "areaClosureError" in meta:
            doc["areaClosureError"] = meta.get("areaClosureError")
        if "maxOrthogonalityError" in meta:
            doc["maxOrthogonalityError"] = meta.get("maxOrthogonalityError")
        return cls.from_document(doc, max_cells=max_cells, max_edges=max_edges, strict=limits.get("strict", True))

    def max_stable_step(self, units: str = "unit-sphere") -> float:
        if units not in ("unit-sphere", "physical"):
            raise ValueError("units must be 'unit-sphere' or 'physical'")
        scale = self.radius_meters**2 if units == "physical" else 1.0
        return self.max_stable_unit_step * scale

    def to_sparse_level(self, units: str = "unit-sphere") -> SparseFiniteVolumeLevel:
        """Convert directly into a `SparseFiniteVolumeLevel` for `ConservativeMultigrid`."""
        if units not in ("unit-sphere", "physical"):
            raise ValueError("units must be 'unit-sphere' or 'physical'")
        radius = self.radius_meters if units == "physical" else 1.0
        return SparseFiniteVolumeLevel(
            self.areas.copy(),
            self.offsets.copy(),
            self.neighbors.copy(),
            self.conductances.copy(),
            radius=radius,
        )

    def to_padded_tables(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return padded `[N, max_degree]` gather tables `(nbrs, mask, dists, lens, conds)`."""
        n = self.cell_count
        w = self.max_degree
        nbrs = np.zeros((n, w), dtype=np.int64)
        mask = np.zeros((n, w), dtype=bool)
        dists = np.zeros((n, w), dtype=np.float64)
        lens = np.zeros((n, w), dtype=np.float64)
        conds = np.zeros((n, w), dtype=np.float64)
        for i in range(n):
            a0, a1 = int(self.offsets[i]), int(self.offsets[i + 1])
            d = a1 - a0
            nbrs[i, :d] = self.neighbors[a0:a1]
            mask[i, :d] = True
            dists[i, :d] = self.edge_distances[a0:a1]
            lens[i, :d] = self.dual_lengths[a0:a1]
            conds[i, :d] = self.conductances[a0:a1]
        return nbrs, mask, dists, lens, conds

    def undirected_edges(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return canonical undirected edges `(u, v, conductance)` with `u < v`."""
        row_ids = np.repeat(np.arange(self.cell_count, dtype=np.int64), self.degrees)
        keep = row_ids < self.neighbors
        return row_ids[keep].copy(), self.neighbors[keep].copy(), self.conductances[keep].copy()

    def voronoi_polygons(self) -> list[np.ndarray]:
        """Reconstruct exact CCW spherical Voronoi polygon vertices around every site."""
        polys: list[np.ndarray] = []
        for i in range(self.cell_count):
            a0, a1 = int(self.offsets[i]), int(self.offsets[i + 1])
            xi = self.sites[i]
            nbrs = self.neighbors[a0:a1]
            # Sort neighbors CCW around xi in tangent plane so consecutive pairs form primal triangles.
            e1, e2 = _tangent_basis(xi)
            rel = self.sites[nbrs] - xi[None, :]
            ang = np.arctan2(rel @ e2, rel @ e1)
            order = np.argsort(ang)
            nbrs_ccw = nbrs[order]
            deg = len(nbrs_ccw)
            ring = np.empty((deg, 3), dtype=np.float64)
            for k in range(deg):
                u = self.sites[int(nbrs_ccw[k])]
                v = self.sites[int(nbrs_ccw[(k + 1) % deg])]
                ring[k] = _circumcenter_tangent(xi, u, v)
            polys.append(ring)
        return polys

    def laplacian(self, u: np.ndarray, *, units: str = "unit-sphere") -> np.ndarray:
        return self.to_sparse_level(units=units).laplacian(u)

    def diffuse(self, u: np.ndarray, dt: float, *, units: str = "unit-sphere") -> np.ndarray:
        if type(dt) not in (int, float) or not math.isfinite(dt) or dt < 0.0 or dt > self.max_stable_step(units):
            raise ValueError("dt must lie in [0, max_stable_step]")
        u_arr = np.asarray(u, dtype=np.float64)
        return u_arr + dt * self.laplacian(u_arr, units=units)


class AmrTransferPair(TransferPair):
    """Exact mass-adjoint area-conservative `(R, P)` transfer between arbitrary spherical AMR meshes."""

    def __init__(
        self,
        coarse_areas: np.ndarray,
        fine_areas: np.ndarray,
        r_offsets: np.ndarray,
        r_indices: np.ndarray,
        overlap_areas: np.ndarray,
    ):
        self.geometry = None
        c_areas = np.asarray(coarse_areas, dtype=np.float64)
        f_areas = np.asarray(fine_areas, dtype=np.float64)
        if c_areas.ndim != 1 or len(c_areas) < 1 or not np.isfinite(c_areas).all() or np.any(c_areas <= 0.0):
            raise ValueError("coarse_areas must be a non-empty 1D array of positive finite steradians")
        if f_areas.ndim != 1 or len(f_areas) < 1 or not np.isfinite(f_areas).all() or np.any(f_areas <= 0.0):
            raise ValueError("fine_areas must be a non-empty 1D array of positive finite steradians")
        self.coarse_areas = c_areas.copy()
        self.fine_areas = f_areas.copy()
        self.coarse_count = len(self.coarse_areas)
        self.fine_count = len(self.fine_areas)

        self.r_offsets = _int_array(r_offsets, self.coarse_count + 1, "r_offsets", dtype=np.int64)
        if self.r_offsets[0] != 0:
            raise ValueError("r_offsets must start at 0")
        r_counts = np.diff(self.r_offsets)
        if np.any(r_counts <= 0):
            raise ValueError("AMR transfer restriction rows must be non-empty")
        nnz = int(self.r_offsets[-1])
        self.r_indices = _int_array(r_indices, nnz, "r_indices", dtype=np.int64)
        if np.any(self.r_indices < 0) or np.any(self.r_indices >= self.fine_count):
            raise ValueError("r_indices out of bounds")
        overlaps = _float_array(overlap_areas, (nnz,), "overlap_areas").copy()
        if np.any(overlaps <= 0.0):
            raise ValueError("overlap_areas must be strictly positive")

        row_ids = np.repeat(np.arange(self.coarse_count, dtype=np.int64), r_counts)
        self.r_values = overlaps / self.coarse_areas[row_ids]
        row_sums = np.add.reduceat(self.r_values, self.r_offsets[:-1])
        if not np.allclose(row_sums, 1.0, rtol=0.0, atol=AREA_TOLERANCE):
            raise ValueError(
                f"AMR transfer restriction rows failed area closure (max err {float(np.max(np.abs(row_sums - 1.0))):.3e})"
            )

        # P = M_f^{-1} R^T M_c guarantees M_c R == (M_f P)^T identically!
        order = np.argsort(self.r_indices, kind="stable")
        p_rows = self.r_indices[order]
        p_cols = row_ids[order]
        p_ov = overlaps[order]
        counts = np.bincount(p_rows, minlength=self.fine_count)
        if np.any(counts <= 0):
            raise ValueError("AMR transfer prolongation rows must be non-empty")
        self.p_offsets = np.empty(self.fine_count + 1, dtype=np.int64)
        self.p_offsets[0] = 0
        np.cumsum(counts, out=self.p_offsets[1:])
        self.p_indices = p_cols
        self.p_values = p_ov / self.fine_areas[p_rows]
        col_sums = np.add.reduceat(self.p_values, self.p_offsets[:-1])
        if not np.allclose(col_sums, 1.0, rtol=0.0, atol=AREA_TOLERANCE):
            raise ValueError(
                f"AMR transfer prolongation rows failed area closure (max err {float(np.max(np.abs(col_sums - 1.0))):.3e})"
            )


def build_amr_transfer(
    coarse: AmrFiniteVolumeTopology,
    fine: AmrFiniteVolumeTopology,
) -> AmrTransferPair:
    """Compute exact area-conservative `(R, P)` between two AMR topologies via 3D great-circle clipping."""
    if not isinstance(coarse, AmrFiniteVolumeTopology) or not isinstance(fine, AmrFiniteVolumeTopology):
        raise TypeError("AmrFiniteVolumeTopology instances required")
    c_polys = coarse.voronoi_polygons()
    f_polys = fine.voronoi_polygons()
    nc, nf = coarse.cell_count, fine.cell_count

    c_radii = np.array([float(np.max(_spherical_angle(coarse.sites[i][None, :], c_polys[i]))) for i in range(nc)])
    f_radii = np.array([float(np.max(_spherical_angle(fine.sites[j][None, :], f_polys[j]))) for j in range(nf)])

    r_offsets = np.zeros(nc + 1, dtype=np.int64)
    r_indices: list[int] = []
    overlaps: list[float] = []
    for i in range(nc):
        ang = _spherical_angle(fine.sites, coarse.sites[i][None, :])
        cands = np.flatnonzero(ang <= c_radii[i] + f_radii + 1e-6)
        pi = c_polys[i]
        for j in cands.tolist():
            ov = _spherical_polygon_intersection_area(pi, f_polys[j])
            if ov > 1e-14 * min(coarse.areas[i], fine.areas[j]):
                r_indices.append(j)
                overlaps.append(ov)
        r_offsets[i + 1] = len(r_indices)

    return AmrTransferPair(
        coarse.areas,
        fine.areas,
        r_offsets,
        np.asarray(r_indices, dtype=np.int64),
        np.asarray(overlaps, dtype=np.float64),
    )


def build_amr_multigrid(
    fine_topo: AmrFiniteVolumeTopology,
    coarse_topos: list[AmrFiniteVolumeTopology],
    *,
    transfers: list[TransferPair] | None = None,
    units: str = "unit-sphere",
    omega: float = 0.72,
    pre_smooth: int = 3,
    post_smooth: int = 3,
    galerkin: bool = True,
) -> ConservativeMultigrid:
    """Construct a `ConservativeMultigrid` V-cycle hierarchy directly for AMR meshes.

    `coarse_topos` is ordered finest-to-coarsest (`[amr_mid, ..., uniform_coarse]`).
    Returns a genuine `ConservativeMultigrid` instance compatible with both host
    NumPy solves and `catalan_dggs_gpu.torch_ops.TorchConservativeMultigrid` on CUDA.
    """
    if not isinstance(fine_topo, AmrFiniteVolumeTopology):
        raise TypeError("fine_topo must be AmrFiniteVolumeTopology")
    if not isinstance(coarse_topos, (list, tuple)) or not coarse_topos:
        raise ValueError("at least one coarse topology required")
    for idx, topo in enumerate(coarse_topos):
        if not isinstance(topo, AmrFiniteVolumeTopology):
            raise TypeError(f"coarse_topos[{idx}] must be AmrFiniteVolumeTopology")
    if units not in ("unit-sphere", "physical"):
        raise ValueError("units must be 'unit-sphere' or 'physical'")
    if type(omega) not in (int, float) or not math.isfinite(omega) or not 0.0 < float(omega) < 2.0:
        raise ValueError("omega must be finite and lie in (0, 2)")
    pre_smooth = _check_int(pre_smooth, 0, 1000, "pre_smooth")
    post_smooth = _check_int(post_smooth, 0, 1000, "post_smooth")
    if pre_smooth + post_smooth < 1:
        raise ValueError("pre_smooth + post_smooth must be >= 1")
    hierarchy = [fine_topo, *coarse_topos]
    if transfers is None:
        tr_list: list[TransferPair] = [
            build_amr_transfer(hierarchy[k + 1], hierarchy[k]) for k in range(len(hierarchy) - 1)
        ]
    else:
        if not isinstance(transfers, (list, tuple)) or len(transfers) != len(coarse_topos):
            raise ValueError("transfers length must match len(coarse_topos)")
        tr_list = list(transfers)
        for k, tr in enumerate(tr_list):
            if not isinstance(tr, TransferPair):
                raise TypeError(f"transfers[{k}] must be TransferPair")
            if tr.fine_count != hierarchy[k].cell_count or tr.coarse_count != hierarchy[k + 1].cell_count:
                raise ValueError(
                    f"transfers[{k}] shape ({tr.coarse_count}, {tr.fine_count}) "
                    f"does not match level counts ({hierarchy[k + 1].cell_count}, {hierarchy[k].cell_count})"
                )
            if not np.allclose(tr.fine_areas, hierarchy[k].areas, rtol=1e-9, atol=0.0) or not np.allclose(
                tr.coarse_areas, hierarchy[k + 1].areas, rtol=1e-9, atol=0.0
            ):
                raise ValueError(f"transfers[{k}] cell areas disagree with AMR hierarchy levels")

    levels = [fine_topo.to_sparse_level(units=units)]
    if galerkin:
        for tr in tr_list:
            levels.append(GalerkinCoarsener.coarsen_stiffness(levels[-1], tr))
    else:
        for topo in coarse_topos:
            levels.append(topo.to_sparse_level(units=units))

    mg = object.__new__(ConservativeMultigrid)
    mg.transfers = tr_list
    mg.omega = float(omega)
    mg.pre_smooth = pre_smooth
    mg.post_smooth = post_smooth
    mg.levels = levels
    mg._coarse_stiffness = levels[-1].dense_stiffness()
    mg._coarse_areas = levels[-1].areas
    return mg


def _build_torch_amr_operator_cls():
    """Lazily define `TorchAmrFiniteVolumeOperator(torch.nn.Module)` on first access."""
    import torch
    import torch.nn as nn

    def _resolve_device(device) -> torch.device:
        if device is None:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if isinstance(device, torch.device):
            return device
        if isinstance(device, str) and device.upper() == "CUDA":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if isinstance(device, str) and device.upper() == "CPU":
            return torch.device("cpu")
        return torch.device(device)

    def _resolve_dtype(dtype) -> torch.dtype:
        if dtype is None:
            return torch.float32
        if isinstance(dtype, torch.dtype):
            if not dtype.is_floating_point or dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
                raise ValueError(f"unsupported torch floating dtype: {dtype!r}")
            return dtype
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float64": torch.float64,
            "fp64": torch.float64,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
        }
        if isinstance(dtype, str) and dtype.lower() in mapping:
            return mapping[dtype.lower()]
        raise ValueError(f"unsupported torch dtype: {dtype!r}")

    class TorchAmrFiniteVolumeOperator(nn.Module):
        """Variable-degree PyTorch CUDA/CPU AMR finite-volume operator.

        Supports mean-area FP16/BF16/FP32/FP64 normalization, exact mass conservation,
        negative semi-definite Dirichlet energy, edge-tiered conservative LTS,
        autograd differentiation, and CUDA Graph capture/replay.
        """

        def __init__(
            self,
            topology: AmrFiniteVolumeTopology,
            *,
            units: str = "unit-sphere",
            device="cuda",
            dtype=None,
        ):
            super().__init__()
            if not isinstance(topology, AmrFiniteVolumeTopology):
                raise TypeError("validated AmrFiniteVolumeTopology required")
            if units not in ("unit-sphere", "physical"):
                raise ValueError("units must be 'unit-sphere' or 'physical'")
            dev = _resolve_device(device)
            dt = _resolve_dtype(dtype)

            self.topology = topology
            self.units = units
            self.cell_count = topology.cell_count
            self.max_degree = topology.max_degree
            self.max_stable_step = topology.max_stable_step(units)
            radius = topology.radius_meters if units == "physical" else 1.0
            self._r2 = radius * radius

            nbrs, mask, dists, lens, conds = topology.to_padded_tables()
            areas = topology.areas
            mean_area = float(np.mean(areas))
            self._mean_area_r2 = mean_area * self._r2
            self._laplacian_scale = 1.0 / self._mean_area_r2

            lap_norm = np.zeros_like(conds)
            lap_norm[mask] = conds[mask] * (mean_area / np.broadcast_to(areas[:, None], mask.shape)[mask])
            inv_rel_areas = mean_area / areas

            self.register_buffer("neighbor_indices", torch.as_tensor(nbrs, dtype=torch.long, device=dev))
            self.register_buffer("edge_mask", torch.as_tensor(mask, dtype=torch.bool, device=dev))
            self.register_buffer("lap_norm_coeff", torch.as_tensor(lap_norm, dtype=dt, device=dev))
            self.register_buffer("areas", torch.as_tensor(areas.copy(), dtype=dt, device=dev))
            self.register_buffer("inv_rel_areas", torch.as_tensor(inv_rel_areas, dtype=dt, device=dev))

            # Precompute undirected edge groups per LTS tier for CUDA-Graph-friendly conservative LTS.
            eu, ev, ec = topology.undirected_edges()
            tiers = topology.lts_tiers
            self._max_tier = int(np.max(tiers))
            edge_tiers = np.maximum(tiers[eu], tiers[ev])
            self._tier_nonempty: list[bool] = []
            for k in range(self._max_tier + 1):
                sel = np.flatnonzero(edge_tiers == k)
                self._tier_nonempty.append(len(sel) > 0)
                self.register_buffer(f"_lts_u_{k}", torch.as_tensor(eu[sel], dtype=torch.long, device=dev))
                self.register_buffer(f"_lts_v_{k}", torch.as_tensor(ev[sel], dtype=torch.long, device=dev))
                self.register_buffer(f"_lts_c_{k}", torch.as_tensor(ec[sel], dtype=dt, device=dev))

            # Precompute per-cell stability limits for macro sub-step sizing.
            row_sums = np.add.reduceat(topology.conductances, topology.offsets[:-1])
            self._tau_cells = (areas * self._r2) / row_sums
            self._cell_tiers = tiers.copy()

        def _validate_x(self, x: torch.Tensor) -> None:
            if x.ndim != 3 or x.shape[1] != self.cell_count:
                raise ValueError("x must have shape [batch, cells, channels]")
            if x.device != self.lap_norm_coeff.device or x.dtype != self.lap_norm_coeff.dtype:
                raise ValueError("x device/dtype must match module buffers")

        def laplacian(self, x: torch.Tensor) -> torch.Tensor:
            """Apply AMR finite-volume Laplacian to `x` of shape `[B, N, C]`."""
            self._validate_x(x)
            nbrs = x[:, self.neighbor_indices, :]
            zero = torch.zeros((), dtype=x.dtype, device=x.device)
            diff = torch.where(self.edge_mask[None, :, :, None], nbrs - x.unsqueeze(2), zero)
            return (diff * self.lap_norm_coeff[None, :, :, None]).sum(dim=2) * self._laplacian_scale

        def diffuse(self, x: torch.Tensor, dt: float) -> torch.Tensor:
            """Advance one explicit CFL-bounded diffusion step on `x` `[B, N, C]`."""
            if type(dt) not in (int, float) or not math.isfinite(dt) or dt < 0.0 or dt > self.max_stable_step:
                raise ValueError("dt must lie in [0, max_stable_step]")
            self._validate_x(x)
            nbrs = x[:, self.neighbor_indices, :]
            zero = torch.zeros((), dtype=x.dtype, device=x.device)
            diff = torch.where(self.edge_mask[None, :, :, None], nbrs - x.unsqueeze(2), zero)
            alpha = dt / self._mean_area_r2
            return x + alpha * (diff * self.lap_norm_coeff[None, :, :, None]).sum(dim=2)

        def lts_step(
            self,
            x: torch.Tensor,
            macro_dt: float,
            *,
            cfl_safety: float = 0.7,
            max_macro_steps: int = MAX_LTS_MACRO_STEPS,
        ) -> torch.Tensor:
            """Conservative edge-tiered Local Time Stepping on GPU (autograd & CUDA-Graph safe)."""
            self._validate_x(x)
            if type(macro_dt) not in (int, float) or not math.isfinite(macro_dt) or macro_dt < 0.0:
                raise ValueError("macro_dt must be finite and nonnegative")
            if type(cfl_safety) not in (int, float) or not math.isfinite(cfl_safety) or cfl_safety <= 0.0 or cfl_safety > 1.0:
                raise ValueError("cfl_safety must lie in (0, 1]")
            max_macro_steps = _check_int(max_macro_steps, 1, 1_000_000, "max_macro_steps")
            if macro_dt == 0.0:
                return x.clone()

            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                req = float(np.max((macro_dt / (2.0 ** self._cell_tiers)) / (cfl_safety * self._tau_cells)))
            if not math.isfinite(req):
                raise ValueError("macro_dt requires a non-finite number of LTS macro steps")
            n_macro = max(1, int(math.ceil(req)))
            if n_macro > max_macro_steps:
                raise ValueError(
                    f"macro_dt requires {n_macro} LTS macro steps, exceeding max_macro_steps={max_macro_steps}"
                )
            dt_macro = macro_dt / n_macro
            n_sub = 1 << self._max_tier
            if n_macro * n_sub > 1_000_000:
                raise ValueError(
                    f"LTS requires {n_macro * n_sub} total substeps, exceeding cap 1000000"
                )

            state = x
            inv_rel_a = self.inv_rel_areas[None, :, None]
            for _ in range(n_macro):
                for s in range(n_sub):
                    dm = torch.zeros_like(state)
                    for k in range(self._max_tier + 1):
                        if not self._tier_nonempty[k]:
                            continue
                        stride = 1 << (self._max_tier - k)
                        if (s & (stride - 1)) != 0:
                            continue
                        eu = getattr(self, f"_lts_u_{k}")
                        ev = getattr(self, f"_lts_v_{k}")
                        ec = getattr(self, f"_lts_c_{k}")
                        dt_k = dt_macro / float(1 << k)
                        alpha_k = dt_k / self._mean_area_r2
                        flux = (alpha_k * ec)[None, :, None] * (state[:, ev, :] - state[:, eu, :])
                        dm = dm.index_add(1, eu, flux)
                        dm = dm.index_add(1, ev, -flux)
                    state = state + dm * inv_rel_a
            return state

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.laplacian(x)

    # Importable identity (`catalan_dggs_gpu.amr.TorchAmrFiniteVolumeOperator`, resolved lazily by the
    # module `__getattr__`) so that pickle and `torch.save(module)` can find the class.
    TorchAmrFiniteVolumeOperator.__qualname__ = "TorchAmrFiniteVolumeOperator"
    return TorchAmrFiniteVolumeOperator


def __getattr__(name: str):
    global _TORCH_OPERATOR_CLS
    if name == "TorchAmrFiniteVolumeOperator":
        if _TORCH_OPERATOR_CLS is None:
            _TORCH_OPERATOR_CLS = _build_torch_amr_operator_cls()
        return _TORCH_OPERATOR_CLS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SCHEMA",
    "AmrFiniteVolumeTopology",
    "AmrTransferPair",
    "build_amr_transfer",
    "build_amr_multigrid",
    "TorchAmrFiniteVolumeOperator",
]
