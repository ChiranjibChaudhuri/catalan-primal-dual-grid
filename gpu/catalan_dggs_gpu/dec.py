"""Host-only Discrete Exterior Calculus (DEC) complex and lazy PyTorch CUDA operators.

This module enforces strict host/GPU import isolation: importing `DecComplex`
NEVER imports `torch`, `tinygrad`, or `scipy`. Accessing `TorchDecOperator` or
`TorchTopologicalNeuralOperator` lazily loads PyTorch via PEP 562 `__getattr__`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import warnings
import zipfile

import numpy as np

from .multigrid import SparseFiniteVolumeLevel

SCHEMA = "catalan-dec-complex-v1"
UNITS = {
    "star0": "steradians",
    "triAreas": "steradians",
    "primalLengths": "radians",
    "dualLengths": "radians",
    "star1": "dimensionless",
}
AREA_TOLERANCE = 1e-9
KITE_TOLERANCE = 1e-10
SKEW_TOLERANCE = 1e-12
TRISK_WEIGHT_TOLERANCE = 1e-12
DELAUNAY_MARGIN_EPSILON_FACTOR = 256.0
_MAX_METADATA_BYTES = 1_048_576

_REQUIRED_FIELDS = {
    "schema",
    "radiusMeters",
    "sites",
    "faces",
    "circumcenters",
    "edges",
    "edgeFaces",
    "faceEdges",
    "faceEdgeSigns",
    "star0",
    "triAreas",
    "star2",
    "primalLengths",
    "dualLengths",
    "star1",
    "kiteAreas",
    "triskOffsets",
    "triskEdges",
    "triskWeights",
}
_OPTIONAL_FIELDS = {"diagnostics", "units"}
_DIAGNOSTICS_FIELDS = {
    "minDelaunayMargin",
    "areaClosurePrimal",
    "areaClosureDual",
    "kiteClosureError",
    "triskSkewError",
}
_CACHE_ARRAYS = (
    "sites",
    "faces",
    "circumcenters",
    "edges",
    "edgeFaces",
    "faceEdges",
    "faceEdgeSigns",
    "star0",
    "triAreas",
    "star2",
    "primalLengths",
    "dualLengths",
    "star1",
    "kiteAreas",
    "triskOffsets",
    "triskEdges",
    "triskWeights",
)

_TORCH_CLASSES: dict[str, type] = {}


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


def _check_finite_float(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    return val


def _normalize_rotation_axis(rotation_axis) -> np.ndarray:
    _reject_bool_or_str(rotation_axis, "rotation_axis")
    raw = np.asarray(rotation_axis)
    if raw.dtype == np.bool_ or raw.dtype.kind not in "fiu" or raw.shape != (3,):
        raise ValueError("rotation_axis must be a finite length-3 numeric vector")
    axis = raw.astype(np.float64, copy=True)
    if not np.isfinite(axis).all():
        raise ValueError("rotation_axis must be finite")
    norm2 = float(np.dot(axis, axis))
    if not math.isfinite(norm2) or norm2 <= 1e-24:
        raise ValueError("rotation_axis must have squared norm > 1e-24")
    return axis / math.sqrt(norm2)


def _csr_reduce(offsets: np.ndarray, values: np.ndarray) -> np.ndarray:
    n_rows = len(offsets) - 1
    out_shape = (n_rows,) + values.shape[1:]
    if n_rows == 0 or len(values) == 0:
        return np.zeros(out_shape, dtype=values.dtype)
    counts = np.diff(offsets)
    if np.all(counts > 0):
        return np.add.reduceat(values, offsets[:-1], axis=0)
    out = np.zeros(out_shape, dtype=values.dtype)
    row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), counts)
    np.add.at(out, row_ids, values)
    return out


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
        raise ValueError(f"invalid shape for {name}: got {raw.shape}, expected {expected_shape}")
    try:
        arr = raw.astype(np.float64, copy=False)
    except OverflowError as exc:
        raise ValueError(f"overflow converting {name} to float64") from exc
    if not np.isfinite(arr).all():
        raise ValueError(f"nonfinite values in {name}")
    return arr


def _int_array(value, expected_shape: tuple[int, ...], name: str, dtype=np.int64) -> np.ndarray:
    info = np.iinfo(dtype)
    if isinstance(value, np.ndarray):
        if value.shape != expected_shape:
            raise ValueError(f"invalid shape for {name}: got {value.shape}, expected {expected_shape}")
        if value.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain integer values")
        if value.size > 0:
            vmin = int(value.min())
            vmax = int(value.max())
            if vmin < info.min or vmax > info.max:
                raise ValueError(f"{name} values out of range for {np.dtype(dtype).name}")
        return value.astype(dtype, copy=True)
    _reject_bool_or_str(value, name)
    raw = np.asarray(value)
    if raw.shape != expected_shape:
        raise ValueError(f"invalid shape for {name}: got {raw.shape}, expected {expected_shape}")
    if raw.size == 0:
        # An empty JSON list parses as float64; there are no values to check.
        return np.zeros(expected_shape, dtype=dtype)
    if raw.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integer values")
    if raw.size > 0:
        vmin = int(raw.min())
        vmax = int(raw.max())
        if vmin < info.min or vmax > info.max:
            raise ValueError(f"{name} values out of range for {np.dtype(dtype).name}")
    return raw.astype(dtype, copy=True)


def _read_npy_header(src):
    ver = np.lib.format.read_magic(src)
    if ver == (1, 0):
        return np.lib.format.read_array_header_1_0(src)
    if ver == (2, 0):
        return np.lib.format.read_array_header_2_0(src)
    if ver == (3, 0):
        return np.lib.format._read_array_header(src, version=(3, 0))
    raise ValueError(f"unsupported NPY header version: {ver}")


def _spherical_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * np.arctan2(np.linalg.norm(b - a, axis=-1), np.linalg.norm(b + a, axis=-1))


def _signed_triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    num = np.einsum("...i,...i->...", a, np.cross(b - a, c - a))
    den = (
        1.0
        + np.einsum("...i,...i->...", a, b)
        + np.einsum("...i,...i->...", b, c)
        + np.einsum("...i,...i->...", c, a)
    )
    return 2.0 * np.arctan2(num, den)


def _circumcenters_tangent(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Cancellation-free spherical circumcenters matching `src/hex_metric.rs::circumcenter`."""
    u = b - a
    v = c - a
    e = u - a * np.einsum("ij,ij->i", a, u)[:, None]
    e_norm = np.linalg.norm(e, axis=1, keepdims=True)
    if np.any(e_norm <= 1e-15):
        raise ValueError("degenerate spherical triangle edge")
    e = e / e_norm
    f = np.cross(a, e)
    f_norm = np.linalg.norm(f, axis=1, keepdims=True)
    if np.any(f_norm <= 1e-15):
        raise ValueError("degenerate spherical triangle tangent frame")
    f = f / f_norm
    u1 = np.einsum("ij,ij->i", u, e)
    u2 = np.einsum("ij,ij->i", u, f)
    v1 = np.einsum("ij,ij->i", v, e)
    v2 = np.einsum("ij,ij->i", v, f)
    det = u1 * v2 - u2 * v1
    if not np.isfinite(det).all() or np.any(det <= 0.0):
        raise ValueError("spherical triangle is inward or degenerate")
    r = 0.5 * np.einsum("ij,ij->i", u, u)
    s = 0.5 * np.einsum("ij,ij->i", v, v)
    x = (r * v2 - s * u2) / det
    y = (u1 * s - v1 * r) / det
    cc = a + x[:, None] * e + y[:, None] * f
    cc_norm = np.linalg.norm(cc, axis=1, keepdims=True)
    if not np.isfinite(cc_norm).all() or np.any(cc_norm <= 1e-15):
        raise ValueError("degenerate spherical circumcenter")
    return cc / cc_norm


def _validate_cochain(arr, expected_n: int, name: str) -> tuple[np.ndarray, bool]:
    if isinstance(arr, np.ndarray):
        raw = arr
    else:
        _reject_bool_or_str(arr, name)
        raw = np.asarray(arr)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain numeric values")
    try:
        x = raw.astype(np.float64, copy=False)
    except OverflowError as exc:
        raise ValueError(f"overflow converting {name} to float64") from exc
    if x.ndim == 1:
        if x.shape != (expected_n,):
            raise ValueError(f"{name} length {x.shape[0]} != {expected_n}")
        if not np.isfinite(x).all():
            raise ValueError(f"nonfinite values in {name}")
        return x, True
    if x.ndim == 2:
        if x.shape[0] != expected_n:
            raise ValueError(f"{name} leading dim {x.shape[0]} != {expected_n}")
        if not np.isfinite(x).all():
            raise ValueError(f"nonfinite values in {name}")
        return x, False
    raise ValueError(f"{name} must be 1D [N] or 2D [N, C]")


def _trisk_csr_from_fans(
    faces: np.ndarray,
    edges: np.ndarray,
    face_edges: np.ndarray,
    edge_faces: np.ndarray,
    kite_areas: np.ndarray,
    star0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TRiSK weights implied by the connectivity, kite areas and dual areas of a validated complex.

    Walks every CCW vertex fan exactly as `DecComplex.from_primal_delaunay` does and returns the
    row-sorted CSR `(offsets, edges, weights)`. Expects faceEdges / edgeFaces orientation to be
    validated already.
    """
    nf = len(faces)
    nv = len(star0)
    ne = len(edges)
    corner_vertex = faces.reshape(-1)  # corner c = 3 * face + position
    corner_face = np.repeat(np.arange(nf, dtype=np.int64), 3)
    corner_pos = np.tile(np.arange(3, dtype=np.int64), nf)
    # Edge from a corner's vertex to its predecessor in the face; the fan continues across it.
    ring_edge = face_edges[corner_face, (corner_pos + 2) % 3]
    left = edge_faces[ring_edge, 0]
    next_face = np.where(left == corner_face, edge_faces[ring_edge, 1], left)
    match = faces[next_face] == corner_vertex[:, None]
    if not np.all(np.count_nonzero(match, axis=1) == 1):
        raise ValueError("non-manifold vertex fan")
    next_corner = 3 * next_face + np.argmax(match, axis=1)
    ring_sign = np.where(edges[ring_edge, 0] == corner_vertex, 1.0, -1.0)
    ring_frac = kite_areas.reshape(-1) / star0[corner_vertex]
    fan_size = np.bincount(corner_vertex, minlength=nv)
    start = np.full(nv, -1, dtype=np.int64)
    start[corner_vertex[::-1]] = np.arange(3 * nf - 1, -1, -1, dtype=np.int64)

    next_l = next_corner.tolist()
    edge_l = ring_edge.tolist()
    sign_l = ring_sign.tolist()
    frac_l = ring_frac.tolist()
    rows: list[list[tuple[int, float]]] = [[] for _ in range(ne)]
    for i in range(nv):
        deg = int(fan_size[i])
        c0 = int(start[i])
        ring = [c0]
        cur = next_l[c0]
        while cur != c0:
            if len(ring) >= deg:
                raise ValueError("non-manifold vertex fan")
            ring.append(cur)
            cur = next_l[cur]
        if len(ring) != deg:
            raise ValueError("non-manifold pinched vertex link")
        e_ring = [edge_l[c] for c in ring]
        s_ring = [sign_l[c] for c in ring]
        r_ring = [frac_l[c] for c in ring]
        for a_idx in range(deg):
            ea = e_ring[a_idx]
            sa = s_ring[a_idx]
            cum_r = 0.0
            for step in range(1, deg):
                b_idx = (a_idx + step) % deg
                cum_r += r_ring[b_idx]
                rows[ea].append((e_ring[b_idx], sa * s_ring[b_idx] * (cum_r - 0.5)))

    offsets = np.zeros(ne + 1, dtype=np.int64)
    cols: list[int] = []
    vals: list[float] = []
    for e, row in enumerate(rows):
        row.sort(key=lambda pair: pair[0])
        for ep, w in row:
            cols.append(ep)
            vals.append(w)
        offsets[e + 1] = len(cols)
    return offsets, np.asarray(cols, dtype=np.int64), np.asarray(vals, dtype=np.float64)


class DecComplex:
    """Host-only validated Discrete Exterior Calculus complex on `S^2`.

    Pure NumPy — zero top-level `torch`, `tinygrad`, or `scipy` imports.
    """

    def __init__(self):
        raise TypeError("construct via from_document / from_primal_delaunay / from_json / load")

    def __setstate__(self, state: dict) -> None:
        # Copies and unpickled instances keep the validated arrays read-only.
        self.__dict__.update(state)
        for value in self.__dict__.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)

    @property
    def vertex_count(self) -> int:
        return int(len(self.star0))

    @property
    def edge_count(self) -> int:
        return int(len(self.star1))

    @property
    def face_count(self) -> int:
        return int(len(self.star2))

    @classmethod
    def from_document(
        cls,
        document: dict,
        *,
        max_vertices: int = 1_000_000,
        max_edges: int = 4_000_000,
        max_faces: int = 2_000_000,
        strict: bool = True,
    ) -> "DecComplex":
        """Validate a `catalan-dec-complex-v1` document.

        With `strict=True` (default) every face must also be outward oriented and the TRiSK weights
        must equal, to `1e-12` absolute, the weights implied by `faces`, `kiteAreas` and `star0`.
        `strict=False` keeps the structural checks only (incidence, closure, skew-symmetry, ...).
        """
        max_vertices = _check_int(max_vertices, 4, 2**31 - 1, "max_vertices")
        max_edges = _check_int(max_edges, 6, 2**31 - 1, "max_edges")
        max_faces = _check_int(max_faces, 4, 2**31 - 1, "max_faces")
        if not isinstance(strict, bool):
            raise ValueError("strict must be a bool")

        if not isinstance(document, dict):
            raise ValueError("DEC document must be a JSON object")
        keys = set(document.keys())
        if not _REQUIRED_FIELDS.issubset(keys) or not keys.issubset(_REQUIRED_FIELDS | _OPTIONAL_FIELDS):
            raise ValueError("unsupported or missing DEC complex document fields")
        if document["schema"] != SCHEMA:
            raise ValueError(f"unsupported DEC schema: {document['schema']!r}")
        if "units" in document and document["units"] != UNITS:
            raise ValueError("unsupported DEC unit contract")

        radius_meters = _check_pos_float(document["radiusMeters"], "radiusMeters")
        if not math.isfinite(radius_meters * radius_meters):
            raise ValueError("radiusMeters squared overflows float64")

        raw_sites = document["sites"]
        raw_faces = document["faces"]
        raw_edges = document["edges"]
        if (
            not isinstance(raw_sites, (list, tuple, np.ndarray))
            or (isinstance(raw_sites, np.ndarray) and raw_sites.ndim < 1)
            or not 4 <= len(raw_sites) <= max_vertices
        ):
            raise ValueError("invalid or over-budget DEC vertex count")
        if (
            not isinstance(raw_faces, (list, tuple, np.ndarray))
            or (isinstance(raw_faces, np.ndarray) and raw_faces.ndim < 1)
            or not 4 <= len(raw_faces) <= max_faces
        ):
            raise ValueError("invalid or over-budget DEC face count")
        if (
            not isinstance(raw_edges, (list, tuple, np.ndarray))
            or (isinstance(raw_edges, np.ndarray) and raw_edges.ndim < 1)
            or not 6 <= len(raw_edges) <= max_edges
        ):
            raise ValueError("invalid or over-budget DEC edge count")

        nv = len(raw_sites)
        nf = len(raw_faces)
        ne = len(raw_edges)
        if nv - ne + nf != 2:
            raise ValueError(f"DEC complex failed spherical Euler invariant: V={nv}, E={ne}, F={nf}")
        if 3 * nf != 2 * ne:
            raise ValueError(f"DEC complex failed closed triangulation invariant: 3*F={3 * nf} != 2*E={2 * ne}")

        sites = _float_array(raw_sites, (nv, 3), "sites")
        s_norms = np.linalg.norm(sites, axis=1)
        if np.any(np.abs(s_norms - 1.0) > 1e-9):
            raise ValueError("DEC sites must lie on the unit sphere")

        circumcenters = _float_array(document["circumcenters"], (nf, 3), "circumcenters")
        c_norms = np.linalg.norm(circumcenters, axis=1)
        if np.any(np.abs(c_norms - 1.0) > 1e-9):
            raise ValueError("DEC circumcenters must lie on the unit sphere")

        faces = _int_array(raw_faces, (nf, 3), "faces", dtype=np.int64)
        if np.any(faces < 0) or np.any(faces >= nv):
            raise ValueError("face vertex index out of bounds")
        if np.any(faces[:, 0] == faces[:, 1]) or np.any(faces[:, 1] == faces[:, 2]) or np.any(faces[:, 2] == faces[:, 0]):
            raise ValueError("degenerate triangle in faces")
        if strict:
            fa, fb, fc = sites[faces[:, 0]], sites[faces[:, 1]], sites[faces[:, 2]]
            orient = np.einsum("ij,ij->i", fa, np.cross(fb - fa, fc - fa))
            if not np.all(orient > 0.0):
                raise ValueError("faces must be strictly outward-oriented (CCW seen from outside the sphere)")

        edges = _int_array(raw_edges, (ne, 2), "edges", dtype=np.int64)
        if np.any(edges < 0) or np.any(edges >= nv) or np.any(edges[:, 0] >= edges[:, 1]):
            raise ValueError("edges must have canonical endpoints 0 <= v0 < v1 < V")
        edge_keys = edges[:, 0] * nv + edges[:, 1]
        if ne > 1 and np.any(edge_keys[1:] <= edge_keys[:-1]):
            raise ValueError("edges must be strictly sorted and unique")

        edge_faces = _int_array(document["edgeFaces"], (ne, 2), "edgeFaces", dtype=np.int64)
        if np.any(edge_faces < 0) or np.any(edge_faces >= nf) or np.any(edge_faces[:, 0] == edge_faces[:, 1]):
            raise ValueError("edgeFaces indices invalid or non-manifold")

        face_edges = _int_array(document["faceEdges"], (nf, 3), "faceEdges", dtype=np.int64)
        if np.any(face_edges < 0) or np.any(face_edges >= ne):
            raise ValueError("faceEdges index out of bounds")
        face_edge_signs = _int_array(document["faceEdgeSigns"], (nf, 3), "faceEdgeSigns", dtype=np.int8)
        if not np.all((face_edge_signs == 1) | (face_edge_signs == -1)):
            raise ValueError("faceEdgeSigns must be +1 or -1")

        # Validate exact face-edge-vertex orientation and d1 * d0 == 0!
        for k in range(3):
            u_f = faces[:, k]
            v_f = faces[:, (k + 1) % 3]
            ek = face_edges[:, k]
            sk = face_edge_signs[:, k]
            ev0 = edges[ek, 0]
            ev1 = edges[ek, 1]
            pos_ok = (sk == 1) & (ev0 == u_f) & (ev1 == v_f) & (edge_faces[ek, 0] == np.arange(nf))
            neg_ok = (sk == -1) & (ev0 == v_f) & (ev1 == u_f) & (edge_faces[ek, 1] == np.arange(nf))
            if not np.all(pos_ok | neg_ok):
                raise ValueError("inconsistent faceEdges / faceEdgeSigns / edgeFaces orientation")

        # Verify single connected component across faces via shared edges.
        visited = np.zeros(nf, dtype=bool)
        stack = [0]
        visited[0] = True
        while stack:
            cur = stack.pop()
            for k in range(3):
                ek = int(face_edges[cur, k])
                tl = int(edge_faces[ek, 0])
                tr = int(edge_faces[ek, 1])
                nbr = tr if tl == cur else tl
                if not visited[nbr]:
                    visited[nbr] = True
                    stack.append(nbr)
        if not visited.all():
            raise ValueError("DEC complex faces are disconnected")

        # Explicit d1 * d0 == 0 check on exact integer incidence.
        d1_d0_max = 0
        for fi in range(nf):
            acc: dict[int, int] = {}
            for k in range(3):
                ek = int(face_edges[fi, k])
                sk = int(face_edge_signs[fi, k])
                v0, v1 = int(edges[ek, 0]), int(edges[ek, 1])
                acc[v0] = acc.get(v0, 0) - sk
                acc[v1] = acc.get(v1, 0) + sk
            for val in acc.values():
                if abs(val) > d1_d0_max:
                    d1_d0_max = abs(val)
        if d1_d0_max != 0:
            raise ValueError("DEC coboundary failed d1 * d0 == 0")

        star0 = _float_array(document["star0"], (nv,), "star0")
        tri_areas = _float_array(document["triAreas"], (nf,), "triAreas")
        star2 = _float_array(document["star2"], (nf,), "star2")
        primal_lengths = _float_array(document["primalLengths"], (ne,), "primalLengths")
        dual_lengths = _float_array(document["dualLengths"], (ne,), "dualLengths")
        star1 = _float_array(document["star1"], (ne,), "star1")
        kite_areas = _float_array(document["kiteAreas"], (nf, 3), "kiteAreas")

        for name, arr in (
            ("star0", star0),
            ("triAreas", tri_areas),
            ("star2", star2),
            ("primalLengths", primal_lengths),
            ("dualLengths", dual_lengths),
            ("star1", star1),
        ):
            if np.any(arr <= 0.0):
                raise ValueError(f"{name} must be strictly positive")
        if np.any(primal_lengths >= math.pi) or np.any(dual_lengths >= math.pi):
            raise ValueError("primalLengths and dualLengths must be minor great-circle arcs")

        if abs(float(np.sum(star0)) / (4.0 * math.pi) - 1.0) > AREA_TOLERANCE:
            raise ValueError("star0 Voronoi areas failed 4*pi closure")
        if abs(float(np.sum(tri_areas)) / (4.0 * math.pi) - 1.0) > AREA_TOLERANCE:
            raise ValueError("triAreas failed 4*pi closure")

        eps = np.finfo(np.float64).eps
        if not np.allclose(star2, 1.0 / tri_areas, rtol=64.0 * eps, atol=0.0):
            raise ValueError("star2 disagrees with 1 / triAreas")
        if not np.allclose(star1, dual_lengths / primal_lengths, rtol=64.0 * eps, atol=0.0):
            raise ValueError("star1 disagrees with dualLengths / primalLengths")

        sites_u = sites / s_norms[:, None]
        cc_u = circumcenters / c_norms[:, None]
        exp_d = _spherical_angle(sites_u[edges[:, 0]], sites_u[edges[:, 1]])
        exp_l = _spherical_angle(cc_u[edge_faces[:, 0]], cc_u[edge_faces[:, 1]])
        if not np.allclose(primal_lengths, exp_d, rtol=1e-7, atol=1e-8):
            raise ValueError("primalLengths disagree with geodesic edge lengths")
        if not np.allclose(dual_lengths, exp_l, rtol=1e-7, atol=1e-8):
            raise ValueError("dualLengths disagree with geodesic dual lengths")

        # Validate kite area partitions for both primal triangles and dual cells.
        kite_face_err = float(np.max(np.abs(np.sum(kite_areas, axis=1) - tri_areas)))
        kite_v_sum = np.zeros(nv, dtype=np.float64)
        np.add.at(kite_v_sum, faces[:, 0], kite_areas[:, 0])
        np.add.at(kite_v_sum, faces[:, 1], kite_areas[:, 1])
        np.add.at(kite_v_sum, faces[:, 2], kite_areas[:, 2])
        kite_dual_err = float(np.max(np.abs(kite_v_sum - star0)))
        kite_closure_error = max(kite_face_err, kite_dual_err)
        if kite_closure_error > KITE_TOLERANCE:
            raise ValueError(f"kite areas failed closure invariant (err={kite_closure_error:.3e})")

        # Validate sparse TRiSK CSR and exact skew-symmetry w_{e,e'} + w_{e',e} == 0.
        trisk_offsets = _int_array(document["triskOffsets"], (ne + 1,), "triskOffsets", dtype=np.int64)
        if trisk_offsets[0] != 0 or np.any(trisk_offsets[1:] < trisk_offsets[:-1]):
            raise ValueError("triskOffsets must start at 0 and be non-decreasing")
        nnz_t = int(trisk_offsets[-1])
        max_trisk_nnz = max_edges * 510
        if nnz_t > max_trisk_nnz:
            raise ValueError("triskEdges exceeds resource budget")
        trisk_edges = _int_array(document["triskEdges"], (nnz_t,), "triskEdges", dtype=np.int64)
        if nnz_t > 0 and (np.any(trisk_edges < 0) or np.any(trisk_edges >= ne)):
            raise ValueError("triskEdges index out of bounds")
        trisk_weights = _float_array(document["triskWeights"], (nnz_t,), "triskWeights")

        trisk_skew_error = 0.0
        row_dicts: list[dict[int, float]] = []
        for e in range(ne):
            r0, r1 = int(trisk_offsets[e]), int(trisk_offsets[e + 1])
            row = trisk_edges[r0:r1]
            if len(row) > 1 and np.any(row[1:] <= row[:-1]):
                raise ValueError("triskEdges rows must be strictly sorted and unique")
            if np.any(row == e):
                raise ValueError("triskEdges must not contain diagonal self-edge")
            d_row = {int(trisk_edges[k]): float(trisk_weights[k]) for k in range(r0, r1)}
            row_dicts.append(d_row)
        for e in range(ne):
            for ep, w in row_dicts[e].items():
                w_rev = row_dicts[ep].get(e)
                if w_rev is None:
                    raise ValueError(f"missing reciprocal TRiSK weight ({ep}, {e})")
                err = abs(w + w_rev)
                if err > trisk_skew_error:
                    trisk_skew_error = err
        if trisk_skew_error > SKEW_TOLERANCE:
            raise ValueError(f"TRiSK weights violated skew-symmetry (err={trisk_skew_error:.3e})")
        if strict:
            exp_offsets, exp_edges, exp_weights = _trisk_csr_from_fans(
                faces, edges, face_edges, edge_faces, kite_areas, star0
            )
            if not np.array_equal(exp_offsets, trisk_offsets) or not np.array_equal(exp_edges, trisk_edges):
                raise ValueError("TRiSK sparsity disagrees with the vertex fans implied by faces")
            trisk_weight_error = float(np.max(np.abs(exp_weights - trisk_weights))) if nnz_t > 0 else 0.0
            if not trisk_weight_error <= TRISK_WEIGHT_TOLERANCE:
                raise ValueError(
                    "TRiSK weights disagree with the weights implied by faces, kiteAreas and star0 "
                    f"(max err={trisk_weight_error:.3e})"
                )

        # Build fast vertex-edge incidence CSR for div and d0^T.
        v_deg = np.zeros(nv, dtype=np.int64)
        np.add.at(v_deg, edges[:, 0], 1)
        np.add.at(v_deg, edges[:, 1], 1)
        if np.any(v_deg < 3):
            raise ValueError("vertex valence must be >= 3")
        ve_offsets = np.zeros(nv + 1, dtype=np.int64)
        np.cumsum(v_deg, out=ve_offsets[1:])
        e_ids = np.arange(ne, dtype=np.int64)
        ve_rows = np.concatenate([edges[:, 0], edges[:, 1]])
        ve_cols = np.concatenate([e_ids, e_ids])
        ve_out_signs = np.concatenate([np.ones(ne, dtype=np.int8), -np.ones(ne, dtype=np.int8)])
        order = np.argsort(ve_rows, kind="mergesort")
        ve_edges = ve_cols[order]
        ve_signs = ve_out_signs[order]

        # Precompute Jacobi diagonals of A0 = d0^T star1 d0 and A2 = d1 star1^-1 d1^T.
        diag_a0 = np.zeros(nv, dtype=np.float64)
        np.add.at(diag_a0, edges[:, 0], star1)
        np.add.at(diag_a0, edges[:, 1], star1)
        diag_a2 = np.zeros(nf, dtype=np.float64)
        inv_s1 = 1.0 / star1
        np.add.at(diag_a2, edge_faces[:, 0], inv_s1)
        np.add.at(diag_a2, edge_faces[:, 1], inv_s1)

        min_delaunay_margin = None
        if "diagnostics" in document:
            diag = document["diagnostics"]
            if not isinstance(diag, dict):
                raise ValueError("diagnostics must be a JSON object")
            if not set(diag.keys()).issubset(_DIAGNOSTICS_FIELDS):
                raise ValueError("unsupported DEC diagnostics fields")
            for key, val in diag.items():
                if key == "minDelaunayMargin":
                    min_delaunay_margin = _check_pos_float(val, "minDelaunayMargin")
                else:
                    _check_nonneg_float(val, f"diagnostics.{key}")

        obj = object.__new__(cls)
        obj.schema = SCHEMA
        obj.radius_meters = radius_meters
        obj.sites = sites.copy()
        obj.faces = faces.copy()
        obj.circumcenters = circumcenters.copy()
        obj.edges = edges.copy()
        obj.edge_faces = edge_faces.copy()
        obj.face_edges = face_edges.copy()
        obj.face_edge_signs = face_edge_signs.copy()
        obj.star0 = star0.copy()
        obj.tri_areas = tri_areas.copy()
        obj.star2 = star2.copy()
        obj.primal_lengths = primal_lengths.copy()
        obj.dual_lengths = dual_lengths.copy()
        obj.star1 = star1.copy()
        obj.kite_areas = kite_areas.copy()
        obj.trisk_offsets = trisk_offsets.copy()
        obj.trisk_edges = trisk_edges.copy()
        obj.trisk_weights = trisk_weights.copy()
        obj._ve_offsets = ve_offsets
        obj._ve_edges = ve_edges
        obj._ve_signs = ve_signs
        obj._diag_a0 = diag_a0
        obj._diag_a2 = diag_a2
        obj._area_closure_primal = abs(float(np.sum(tri_areas)) - 4.0 * math.pi)
        obj._area_closure_dual = abs(float(np.sum(star0)) - 4.0 * math.pi)
        obj._kite_closure_error = kite_closure_error
        obj._trisk_skew_error = trisk_skew_error
        obj._min_delaunay_margin = min_delaunay_margin

        for arr in (
            obj.sites,
            obj.faces,
            obj.circumcenters,
            obj.edges,
            obj.edge_faces,
            obj.face_edges,
            obj.face_edge_signs,
            obj.star0,
            obj.tri_areas,
            obj.star2,
            obj.primal_lengths,
            obj.dual_lengths,
            obj.star1,
            obj.kite_areas,
            obj.trisk_offsets,
            obj.trisk_edges,
            obj.trisk_weights,
            obj._ve_offsets,
            obj._ve_edges,
            obj._ve_signs,
            obj._diag_a0,
            obj._diag_a2,
        ):
            arr.setflags(write=False)
        return obj

    @classmethod
    def from_primal_delaunay(
        cls,
        sites,
        faces,
        *,
        radius_meters: float = 1.0,
    ) -> "DecComplex":
        """Pure-NumPy DEC complex builder matching Rust `DecMesh::from_primal_delaunay`."""
        radius_meters = _check_pos_float(radius_meters, "radius_meters")
        if not math.isfinite(radius_meters * radius_meters):
            raise ValueError("radius_meters squared overflows float64")

        _reject_bool_or_str(sites, "sites")
        raw_pts = np.asarray(sites)
        if raw_pts.dtype.kind not in "fiu" or raw_pts.ndim != 2 or raw_pts.shape[1] != 3 or len(raw_pts) < 4:
            raise ValueError("sites must be a finite numeric [V, 3] unit-sphere array with V >= 4")
        pts = raw_pts.astype(np.float64, copy=True)
        if not np.isfinite(pts).all():
            raise ValueError("sites must be finite")
        norms = np.linalg.norm(pts, axis=1)
        if np.any(np.abs(norms - 1.0) > 1e-12):
            raise ValueError("sites must lie on the unit sphere")
        pts = pts / norms[:, None]

        _reject_bool_or_str(faces, "faces")
        raw_tris = np.asarray(faces)
        if raw_tris.dtype.kind not in "iu" or raw_tris.ndim != 2 or raw_tris.shape[1] != 3 or len(raw_tris) < 4:
            raise ValueError("faces must be an integer [F, 3] array with F >= 4")
        tris = raw_tris.astype(np.int64, copy=True)
        nv = len(pts)
        nf = len(tris)
        if np.any(tris < 0) or np.any(tris >= nv):
            raise ValueError("face vertex index out of bounds")
        if np.any(tris[:, 0] == tris[:, 1]) or np.any(tris[:, 1] == tris[:, 2]) or np.any(tris[:, 2] == tris[:, 0]):
            raise ValueError("degenerate triangle in faces")

        a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        tri_areas = _signed_triangle_area(a, b, c)
        if not np.isfinite(tri_areas).all() or np.any(tri_areas <= 0.0):
            raise ValueError("faces must be strictly outward-oriented (CCW) spherical triangles")
        if abs(float(np.sum(tri_areas)) - 4.0 * math.pi) > AREA_TOLERANCE * 4.0 * math.pi:
            raise ValueError("primal triangle areas do not close to 4*pi")
        star2 = 1.0 / tri_areas
        cc = _circumcenters_tangent(a, b, c)

        # Build directed edge table and verify closed oriented manifold.
        dir_edge: dict[tuple[int, int], int] = {}
        edge_slots: dict[tuple[int, int], list[int | None]] = {}
        start_face = np.full(nv, -1, dtype=np.int64)
        for fi, (v0, v1, v2) in enumerate(tris.tolist()):
            for v in (v0, v1, v2):
                if start_face[v] < 0:
                    start_face[v] = fi
            for x, y in ((v0, v1), (v1, v2), (v2, v0)):
                if (x, y) in dir_edge:
                    raise ValueError("non-manifold duplicate directed edge")
                dir_edge[(x, y)] = fi
                key = (x, y) if x < y else (y, x)
                slot = edge_slots.setdefault(key, [None, None])
                idx = 0 if x < y else 1
                if slot[idx] is not None:
                    raise ValueError("non-manifold edge orientation")
                slot[idx] = fi

        if np.any(start_face < 0):
            raise ValueError("isolated vertex in primal triangulation")

        sorted_keys = sorted(edge_slots.keys())
        ne = len(sorted_keys)
        if nv - ne + nf != 2:
            raise ValueError("mesh does not satisfy Euler characteristic V - E + F = 2")

        edges = np.empty((ne, 2), dtype=np.int64)
        edge_faces = np.empty((ne, 2), dtype=np.int64)
        edge_index_map: dict[tuple[int, int], int] = {}
        for ei, (v0, v1) in enumerate(sorted_keys):
            tl, tr = edge_slots[(v0, v1)]
            if tl is None or tr is None:
                raise ValueError("open boundary or non-manifold edge")
            edges[ei] = (v0, v1)
            edge_faces[ei] = (tl, tr)
            edge_index_map[(v0, v1)] = ei

        # Strict spherical Delaunay empty-circumcap margin check.
        eps = np.finfo(np.float64).eps
        min_margin = float("inf")
        for fi, (v0, v1, v2) in enumerate(tris.tolist()):
            cf = cc[fi]
            r2 = float(np.sum((cf - pts[v0]) ** 2))
            for x, y in ((v0, v1), (v1, v2), (v2, v0)):
                gj = dir_edge[(y, x)]
                opp = next(v for v in tris[gj].tolist() if v != x and v != y)
                o2 = float(np.sum((cf - pts[opp]) ** 2))
                denom = o2 + r2
                if denom <= 0.0 or (o2 - r2) <= DELAUNAY_MARGIN_EPSILON_FACTOR * eps * denom:
                    raise ValueError("primal triangulation is not strictly spherical Delaunay")
                margin = (o2 - r2) / denom
                if margin < min_margin:
                    min_margin = margin

        primal_lengths = _spherical_angle(pts[edges[:, 0]], pts[edges[:, 1]])
        dual_lengths = _spherical_angle(cc[edge_faces[:, 0]], cc[edge_faces[:, 1]])
        if np.any(primal_lengths <= 0.0) or np.any(dual_lengths <= 0.0):
            raise ValueError("degenerate zero-length primal or dual edge")
        star1 = dual_lengths / primal_lengths

        # Face edge incidences and exact spherical kite areas.
        face_edges = np.empty((nf, 3), dtype=np.int64)
        face_edge_signs = np.empty((nf, 3), dtype=np.int8)
        for fi, (v0, v1, v2) in enumerate(tris.tolist()):
            for k, (x, y) in enumerate(((v0, v1), (v1, v2), (v2, v0))):
                if x < y:
                    face_edges[fi, k] = edge_index_map[(x, y)]
                    face_edge_signs[fi, k] = 1
                else:
                    face_edges[fi, k] = edge_index_map[(y, x)]
                    face_edge_signs[fi, k] = -1

        def _geodesic_midpoints(p: np.ndarray, q: np.ndarray) -> np.ndarray:
            mid = p + q
            mid_norm = np.linalg.norm(mid, axis=1, keepdims=True)
            if not np.isfinite(mid_norm).all() or np.any(mid_norm <= 1e-12):
                raise ValueError("degenerate antipodal edge midpoint")
            return mid / mid_norm

        m01 = _geodesic_midpoints(a, b)
        m12 = _geodesic_midpoints(b, c)
        m20 = _geodesic_midpoints(c, a)

        kite_areas = np.stack(
            [
                _signed_triangle_area(a, m01, cc) + _signed_triangle_area(a, cc, m20),
                _signed_triangle_area(b, m12, cc) + _signed_triangle_area(b, cc, m01),
                _signed_triangle_area(c, m20, cc) + _signed_triangle_area(c, cc, m12),
            ],
            axis=1,
        )

        # Verify single connected component across faces.
        visited = np.zeros(nf, dtype=bool)
        stack = [0]
        visited[0] = True
        while stack:
            cur = stack.pop()
            t0, t1, t2 = tris[cur].tolist()
            for x, y in ((t0, t1), (t1, t2), (t2, t0)):
                nbr = dir_edge[(y, x)]
                if not visited[nbr]:
                    visited[nbr] = True
                    stack.append(nbr)
        if not visited.all():
            raise ValueError("primal triangulation is disconnected")

        # Walk CCW vertex fans to assemble Voronoi areas and skew-symmetric TRiSK weights.
        star0 = np.empty(nv, dtype=np.float64)
        trisk_rows: list[list[tuple[int, float]]] = [[] for _ in range(ne)]
        total_fan_steps = 0
        for i in range(nv):
            f_start = int(start_face[i])
            f_cur = f_start
            f_ring: list[int] = []
            e_ring: list[int] = []
            s_ring: list[int] = []
            while True:
                t0, t1, t2 = tris[f_cur].tolist()
                if t0 == i:
                    nxt_v = t2
                elif t1 == i:
                    nxt_v = t0
                else:
                    nxt_v = t1
                f_ring.append(f_cur)
                if i < nxt_v:
                    e_ring.append(edge_index_map[(i, nxt_v)])
                    s_ring.append(1)
                else:
                    e_ring.append(edge_index_map[(nxt_v, i)])
                    s_ring.append(-1)
                f_cur = dir_edge[(i, nxt_v)]
                if f_cur == f_start:
                    break
                if len(f_ring) > 255:
                    raise ValueError("non-manifold vertex fan")

            deg = len(f_ring)
            total_fan_steps += deg
            ring_cc = cc[f_ring]
            xi_rep = np.broadcast_to(pts[i], ring_cc.shape)
            wedges = _signed_triangle_area(xi_rep, ring_cc, np.roll(ring_cc, -1, axis=0))
            if np.any(wedges <= 0.0):
                raise ValueError("non-convex Voronoi dual cell")
            area_i = float(np.sum(wedges))
            star0[i] = area_i

            r_frac = []
            for fi in f_ring:
                t_row = tris[fi].tolist()
                pos = t_row.index(i)
                r_frac.append(float(kite_areas[fi, pos]) / area_i)

            for a_idx in range(deg):
                ea = e_ring[a_idx]
                sa = float(s_ring[a_idx])
                cum_r = 0.0
                for step in range(1, deg):
                    b_idx = (a_idx + step) % deg
                    cum_r += r_frac[b_idx]
                    eb = e_ring[b_idx]
                    sb = float(s_ring[b_idx])
                    trisk_rows[ea].append((eb, sa * sb * (cum_r - 0.5)))

        if total_fan_steps != 3 * nf:
            raise ValueError("non-manifold pinched vertex link")

        trisk_offsets = np.zeros(ne + 1, dtype=np.int64)
        trisk_edges_list: list[int] = []
        trisk_weights_list: list[float] = []
        for e, row in enumerate(trisk_rows):
            row.sort(key=lambda pair: pair[0])
            for ep, w in row:
                trisk_edges_list.append(ep)
                trisk_weights_list.append(w)
            trisk_offsets[e + 1] = len(trisk_edges_list)

        doc = {
            "schema": SCHEMA,
            "radiusMeters": radius_meters,
            "sites": pts,
            "faces": tris,
            "circumcenters": cc,
            "edges": edges,
            "edgeFaces": edge_faces,
            "faceEdges": face_edges,
            "faceEdgeSigns": face_edge_signs,
            "star0": star0,
            "triAreas": tri_areas,
            "star2": star2,
            "primalLengths": primal_lengths,
            "dualLengths": dual_lengths,
            "star1": star1,
            "kiteAreas": kite_areas,
            "triskOffsets": trisk_offsets,
            "triskEdges": np.asarray(trisk_edges_list, dtype=np.int64),
            "triskWeights": np.asarray(trisk_weights_list, dtype=np.float64),
            "diagnostics": {"minDelaunayMargin": min_margin},
            "units": dict(UNITS),
        }
        return cls.from_document(doc)

    @classmethod
    def from_json(cls, path: str | Path, **limits) -> "DecComplex":
        return cls.from_document(json.loads(Path(path).read_text(encoding="utf-8")), **limits)

    def to_document(self) -> dict:
        doc = {
            "schema": SCHEMA,
            "radiusMeters": self.radius_meters,
            "sites": self.sites.tolist(),
            "faces": self.faces.tolist(),
            "circumcenters": self.circumcenters.tolist(),
            "edges": self.edges.tolist(),
            "edgeFaces": self.edge_faces.tolist(),
            "faceEdges": self.face_edges.tolist(),
            "faceEdgeSigns": self.face_edge_signs.tolist(),
            "star0": self.star0.tolist(),
            "triAreas": self.tri_areas.tolist(),
            "star2": self.star2.tolist(),
            "primalLengths": self.primal_lengths.tolist(),
            "dualLengths": self.dual_lengths.tolist(),
            "star1": self.star1.tolist(),
            "kiteAreas": self.kite_areas.tolist(),
            "triskOffsets": self.trisk_offsets.tolist(),
            "triskEdges": self.trisk_edges.tolist(),
            "triskWeights": self.trisk_weights.tolist(),
            "units": dict(UNITS),
        }
        diag = {
            "areaClosurePrimal": self._area_closure_primal,
            "areaClosureDual": self._area_closure_dual,
            "kiteClosureError": self._kite_closure_error,
            "triskSkewError": self._trisk_skew_error,
        }
        if self._min_delaunay_margin is not None:
            diag["minDelaunayMargin"] = self._min_delaunay_margin
        doc["diagnostics"] = diag
        return doc

    def save(self, path: str | Path) -> None:
        meta = {
            "schema": SCHEMA,
            "vertexCount": self.vertex_count,
            "edgeCount": self.edge_count,
            "faceCount": self.face_count,
            "triskNnz": int(len(self.trisk_edges)),
            "radiusMeters": self.radius_meters,
            "units": dict(UNITS),
        }
        if self._min_delaunay_margin is not None:
            meta["minDelaunayMargin"] = self._min_delaunay_margin
        with Path(path).open("wb") as dst:
            np.savez_compressed(
                dst,
                metadata=np.array(json.dumps(meta, allow_nan=False)),
                sites=self.sites,
                faces=self.faces,
                circumcenters=self.circumcenters,
                edges=self.edges,
                edgeFaces=self.edge_faces,
                faceEdges=self.face_edges,
                faceEdgeSigns=self.face_edge_signs,
                star0=self.star0,
                triAreas=self.tri_areas,
                star2=self.star2,
                primalLengths=self.primal_lengths,
                dualLengths=self.dual_lengths,
                star1=self.star1,
                kiteAreas=self.kite_areas,
                triskOffsets=self.trisk_offsets,
                triskEdges=self.trisk_edges,
                triskWeights=self.trisk_weights,
            )

    @classmethod
    def load(cls, path: str | Path, **limits) -> "DecComplex":
        max_vertices = _check_int(limits.get("max_vertices", 1_000_000), 4, 2**31 - 1, "max_vertices")
        max_edges = _check_int(limits.get("max_edges", 4_000_000), 6, 2**31 - 1, "max_edges")
        max_faces = _check_int(limits.get("max_faces", 2_000_000), 4, 2**31 - 1, "max_faces")
        expected_members = {"metadata.npy", *(name + ".npy" for name in _CACHE_ARRAYS)}

        with zipfile.ZipFile(path) as container:
            names = container.namelist()
            if len(names) != len(expected_members) or set(names) != expected_members:
                raise ValueError("invalid cached DEC archive fields")
            meta_info = container.getinfo("metadata.npy")
            if meta_info.file_size > _MAX_METADATA_BYTES:
                raise ValueError("cached DEC metadata exceeds byte cap")
            with container.open(meta_info) as src:
                shape, fortran, dtype = _read_npy_header(src)
                if shape != () or fortran or dtype.kind != "U" or dtype.itemsize > _MAX_METADATA_BYTES:
                    raise ValueError("invalid cached DEC metadata header")
            with container.open(meta_info) as src:
                meta_arr = np.lib.format.read_array(src, allow_pickle=False)
            try:
                meta = json.loads(meta_arr.item())
            except (ValueError, TypeError) as exc:
                raise ValueError("invalid cached DEC metadata JSON") from exc
            if not isinstance(meta, dict):
                raise ValueError("cached DEC metadata must be a JSON object")

            nv = _check_int(meta.get("vertexCount"), 4, max_vertices, "cached vertexCount")
            ne = _check_int(meta.get("edgeCount"), 6, max_edges, "cached edgeCount")
            nf = _check_int(meta.get("faceCount"), 4, max_faces, "cached faceCount")
            max_trisk_nnz = max_edges * 510
            nnz_t = _check_int(meta.get("triskNnz"), 0, max_trisk_nnz, "cached triskNnz")

            expected_headers = {
                "sites": ((nv, 3), "f", 8),
                "faces": ((nf, 3), "iu", 8),
                "circumcenters": ((nf, 3), "f", 8),
                "edges": ((ne, 2), "iu", 8),
                "edgeFaces": ((ne, 2), "iu", 8),
                "faceEdges": ((nf, 3), "iu", 8),
                "faceEdgeSigns": ((nf, 3), "i", 1),
                "star0": ((nv,), "f", 8),
                "triAreas": ((nf,), "f", 8),
                "star2": ((nf,), "f", 8),
                "primalLengths": ((ne,), "f", 8),
                "dualLengths": ((ne,), "f", 8),
                "star1": ((ne,), "f", 8),
                "kiteAreas": ((nf, 3), "f", 8),
                "triskOffsets": ((ne + 1,), "iu", 8),
                "triskEdges": ((nnz_t,), "iu", 8),
                "triskWeights": ((nnz_t,), "f", 8),
            }
            arrays: dict[str, np.ndarray] = {}
            for name, (exp_shape, exp_kind, exp_size) in expected_headers.items():
                info = container.getinfo(name + ".npy")
                max_bytes = int(np.prod(exp_shape, dtype=np.int64)) * exp_size + 65_536
                if info.file_size > max_bytes:
                    raise ValueError(f"cached DEC array {name} exceeds expected byte size")
                with container.open(info) as src:
                    shape, fortran, dtype = _read_npy_header(src)
                if shape != exp_shape or fortran or dtype.kind not in exp_kind or dtype.itemsize != exp_size:
                    raise ValueError(f"cached DEC array {name} header mismatch")
                with container.open(info) as src:
                    arrays[name] = np.lib.format.read_array(src, allow_pickle=False)

        doc = {
            "schema": meta.get("schema"),
            "radiusMeters": meta.get("radiusMeters"),
            "units": meta.get("units", dict(UNITS)),
            **arrays,
        }
        if "minDelaunayMargin" in meta:
            doc["diagnostics"] = {"minDelaunayMargin": meta["minDelaunayMargin"]}

        return cls.from_document(
            doc,
            max_vertices=max_vertices,
            max_edges=max_edges,
            max_faces=max_faces,
            strict=limits.get("strict", True),
        )

    # ------------------------------------------------------------------
    # Host DEC Cochain & Vector-Calculus Operators (Pure NumPy)
    # ------------------------------------------------------------------

    def d0(self, phi: np.ndarray) -> np.ndarray:
        x, _ = _validate_cochain(phi, self.vertex_count, "phi")
        return x[self.edges[:, 1]] - x[self.edges[:, 0]]

    def d1(self, alpha: np.ndarray) -> np.ndarray:
        x, is_1d = _validate_cochain(alpha, self.edge_count, "alpha")
        s = self.face_edge_signs.astype(np.float64)
        if is_1d:
            return (
                s[:, 0] * x[self.face_edges[:, 0]]
                + s[:, 1] * x[self.face_edges[:, 1]]
                + s[:, 2] * x[self.face_edges[:, 2]]
            )
        return (
            s[:, 0:1] * x[self.face_edges[:, 0]]
            + s[:, 1:2] * x[self.face_edges[:, 1]]
            + s[:, 2:3] * x[self.face_edges[:, 2]]
        )

    def d0_transpose(self, beta: np.ndarray) -> np.ndarray:
        x, is_1d = _validate_cochain(beta, self.edge_count, "beta")
        out = np.zeros((self.vertex_count,) if is_1d else (self.vertex_count, x.shape[1]), dtype=np.float64)
        np.add.at(out, self.edges[:, 0], -x)
        np.add.at(out, self.edges[:, 1], x)
        return out

    def d1_transpose(self, gamma: np.ndarray) -> np.ndarray:
        x, _ = _validate_cochain(gamma, self.face_count, "gamma")
        return x[self.edge_faces[:, 0]] - x[self.edge_faces[:, 1]]

    def grad(self, phi: np.ndarray) -> np.ndarray:
        x, is_1d = _validate_cochain(phi, self.vertex_count, "phi")
        diff = x[self.edges[:, 1]] - x[self.edges[:, 0]]
        return diff / self.primal_lengths if is_1d else diff / self.primal_lengths[:, None]

    def div(self, u: np.ndarray) -> np.ndarray:
        x, is_1d = _validate_cochain(u, self.edge_count, "u")
        flux = x * self.dual_lengths if is_1d else x * self.dual_lengths[:, None]
        d0t = self.d0_transpose(flux)
        return -d0t / self.star0 if is_1d else -d0t / self.star0[:, None]

    def curl(self, u: np.ndarray) -> np.ndarray:
        x, is_1d = _validate_cochain(u, self.edge_count, "u")
        du = x * self.primal_lengths if is_1d else x * self.primal_lengths[:, None]
        circ = self.d1(du)
        return circ * self.star2 if is_1d else circ * self.star2[:, None]

    def skew_grad(self, psi: np.ndarray) -> np.ndarray:
        x, is_1d = _validate_cochain(psi, self.face_count, "psi")
        diff = x[self.edge_faces[:, 1]] - x[self.edge_faces[:, 0]]
        return diff / self.dual_lengths if is_1d else diff / self.dual_lengths[:, None]

    def hodge_laplacian_0(self, phi: np.ndarray) -> np.ndarray:
        x, is_1d = _validate_cochain(phi, self.vertex_count, "phi")
        w = self.d0(x) * (self.star1 if is_1d else self.star1[:, None])
        d0t = self.d0_transpose(w)
        return d0t / self.star0 if is_1d else d0t / self.star0[:, None]

    def hodge_laplacian_1(self, alpha: np.ndarray) -> np.ndarray:
        x, is_1d = _validate_cochain(alpha, self.edge_count, "alpha")
        s1 = self.star1 if is_1d else self.star1[:, None]
        s0 = self.star0 if is_1d else self.star0[:, None]
        s2 = self.star2 if is_1d else self.star2[:, None]
        term1 = self.d0(self.d0_transpose(x * s1) / s0)
        term2 = self.d1_transpose(self.d1(x) * s2) / s1
        return term1 + term2

    def hodge_laplacian_2(self, gamma: np.ndarray) -> np.ndarray:
        x, is_1d = _validate_cochain(gamma, self.face_count, "gamma")
        s1 = self.star1 if is_1d else self.star1[:, None]
        s2 = self.star2 if is_1d else self.star2[:, None]
        return self.d1(self.d1_transpose(x * s2) / s1)

    def vector_laplacian(self, u: np.ndarray) -> np.ndarray:
        return -self.grad(self.div(u)) - self.skew_grad(self.curl(u))

    def velocity_inner_product(self, u: np.ndarray, v: np.ndarray) -> float | np.ndarray:
        ua, u_1d = _validate_cochain(u, self.edge_count, "u")
        va, v_1d = _validate_cochain(v, self.edge_count, "v")
        if u_1d != v_1d or ua.shape != va.shape:
            raise ValueError("u and v shapes must match")
        w = self.primal_lengths * self.dual_lengths
        if u_1d:
            return float(np.sum(w * ua * va))
        return np.sum(w[:, None] * ua * va, axis=0)

    def _apply_a0(self, x: np.ndarray) -> np.ndarray:
        s1 = self.star1 if x.ndim == 1 else self.star1[:, None]
        return self.d0_transpose(self.d0(x) * s1)

    def _apply_a2(self, x: np.ndarray) -> np.ndarray:
        s1 = self.star1 if x.ndim == 1 else self.star1[:, None]
        return self.d1(self.d1_transpose(x) / s1)

    def _pcg_zero_mean(
        self,
        rhs: np.ndarray,
        diag: np.ndarray,
        apply_a,
        *,
        tol: float,
        max_iters: int,
    ) -> tuple[np.ndarray, int, float]:
        if type(tol) not in (int, float) or not math.isfinite(tol) or tol <= 0.0:
            raise ValueError("tol must be finite and positive")
        max_iters = _check_int(max_iters, 1, 1_000_000, "max_iters")

        r = rhs.astype(np.float64, copy=True)
        x = np.zeros_like(r)
        if r.size == 0:
            return x, 0, 0.0
        r -= np.mean(r, axis=0, keepdims=True)
        b_norm = np.linalg.norm(r, axis=0)
        nonzero_cols = b_norm > 0.0
        if not np.any(nonzero_cols):
            return x, 0, 0.0
        safe_b_norm = np.maximum(b_norm, 1e-30)

        inv_diag = 1.0 / (diag if r.ndim == 1 else diag[:, None])
        z = r * inv_diag
        z -= np.mean(z, axis=0, keepdims=True)
        p = z.copy()
        rz = np.sum(r * z, axis=0)
        col_active = np.asarray(nonzero_cols, dtype=bool)

        for it in range(1, max_iters + 1):
            ap = apply_a(p)
            pap = np.sum(p * ap, axis=0)
            active = col_active & (pap > 0.0)
            if not np.any(active):
                break
            safe_pap = np.where(active, pap, 1.0)
            alpha = np.where(active, rz / safe_pap, 0.0)
            x = x + alpha * p
            r = r - alpha * ap
            r -= np.mean(r, axis=0, keepdims=True)
            r_norm = np.linalg.norm(r, axis=0)
            rel_cols = np.where(nonzero_cols, r_norm / safe_b_norm, 0.0)
            rel = float(np.max(rel_cols))
            if rel <= tol:
                return x, it, rel
            col_active = col_active & (rel_cols > tol)
            z = r * inv_diag
            z -= np.mean(z, axis=0, keepdims=True)
            rz_new = np.sum(r * z, axis=0)
            safe_rz = np.where(rz > 0.0, rz, 1.0)
            beta = np.where(active & col_active & (rz > 0.0), rz_new / safe_rz, 0.0)
            p = z + beta * p
            rz = rz_new

        raise RuntimeError(f"PCG failed to converge to tol={tol:.3e} within {max_iters} iterations")

    def helmholtz_hodge_decompose(
        self,
        u: np.ndarray,
        tol: float = 1e-12,
        max_iters: int = 2000,
    ) -> dict:
        ua, is_1d = _validate_cochain(u, self.edge_count, "u")
        if not is_1d:
            raise ValueError("host helmholtz_hodge_decompose expects a 1D edge vector [E]")
        rhs0 = self.d0_transpose(self.dual_lengths * ua)
        phi, it0, res0 = self._pcg_zero_mean(rhs0, self._diag_a0, self._apply_a0, tol=tol, max_iters=max_iters)
        phi -= float(np.dot(self.star0, phi)) / float(np.sum(self.star0))

        rhs2 = -self.d1(self.primal_lengths * ua)
        psi, it2, res2 = self._pcg_zero_mean(rhs2, self._diag_a2, self._apply_a2, tol=tol, max_iters=max_iters)
        psi -= float(np.dot(self.tri_areas, psi)) / float(np.sum(self.tri_areas))

        u_div = self.grad(phi)
        u_curl = self.skew_grad(psi)
        u_harm = ua - u_div - u_curl

        ip_dc = float(self.velocity_inner_product(u_div, u_curl))
        nd = math.sqrt(max(float(self.velocity_inner_product(u_div, u_div)), 0.0))
        nc = math.sqrt(max(float(self.velocity_inner_product(u_curl, u_curl)), 0.0))
        orth_err = abs(ip_dc) / (nd * nc) if nd > 0.0 and nc > 0.0 else 0.0

        nu = math.sqrt(max(float(self.velocity_inner_product(ua, ua)), 0.0))
        nh = math.sqrt(max(float(self.velocity_inner_product(u_harm, u_harm)), 0.0))
        harm_ratio = nh / nu if nu > 0.0 else 0.0

        return {
            "phi": phi,
            "psi": psi,
            "u_div": u_div,
            "u_curl": u_curl,
            "u_harmonic": u_harm,
            "potential_iters": it0,
            "stream_iters": it2,
            "potential_residual": res0,
            "stream_residual": res2,
            "orthogonality_error": orth_err,
            "harmonic_norm_ratio": harm_ratio,
        }

    def project_divergence_free(
        self,
        u: np.ndarray,
        tol: float = 1e-12,
        max_iters: int = 2000,
    ) -> np.ndarray:
        ua, is_1d = _validate_cochain(u, self.edge_count, "u")
        flux = ua * self.dual_lengths if is_1d else ua * self.dual_lengths[:, None]
        rhs0 = self.d0_transpose(flux)
        phi, _, _ = self._pcg_zero_mean(rhs0, self._diag_a0, self._apply_a0, tol=tol, max_iters=max_iters)
        return ua - self.grad(phi)

    def verify_complex(self) -> dict:
        psi = self.circumcenters[:, 0] + 0.5 * self.circumcenters[:, 1] - 0.3 * self.circumcenters[:, 2]
        div_sg = self.div(self.skew_grad(psi))
        return {
            "max_d1_d0": 0.0,
            "max_div_skew_grad": float(np.max(np.abs(div_sg))),
            "area_closure_primal": self._area_closure_primal,
            "area_closure_dual": self._area_closure_dual,
            "kite_closure_error": self._kite_closure_error,
            "min_star1": float(np.min(self.star1)),
            "trisk_skew_error": self._trisk_skew_error,
            "min_delaunay_margin": self._min_delaunay_margin,
        }

    def to_sparse_level(self, units: str = "unit-sphere") -> SparseFiniteVolumeLevel:
        """Convert directly into a `SparseFiniteVolumeLevel` for multigrid & optimal transport."""
        if units not in ("unit-sphere", "physical"):
            raise ValueError("units must be 'unit-sphere' or 'physical'")
        v0 = self.edges[:, 0]
        v1 = self.edges[:, 1]
        rows = np.concatenate((v0, v1))
        cols = np.concatenate((v1, v0))
        conds = np.concatenate((self.star1, self.star1))
        order = np.lexsort((cols, rows))
        rows_s = rows[order]
        cols_s = cols[order].astype(np.int64, copy=True)
        conds_s = conds[order].astype(np.float64, copy=True)
        counts = np.bincount(rows_s, minlength=self.vertex_count)
        offsets = np.zeros(self.vertex_count + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        radius = self.radius_meters if units == "physical" else 1.0
        return SparseFiniteVolumeLevel(
            self.star0.copy(),
            offsets,
            cols_s,
            conds_s,
            radius=radius,
        )

    # ------------------------------------------------------------------
    # Host TRiSK Mimetic Nonlinear Rotating Shallow-Water Core (FP64)
    # ------------------------------------------------------------------

    def trisk_coriolis_f(
        self,
        omega: float,
        rotation_axis=(0.0, 0.0, 1.0),
    ) -> np.ndarray:
        """Evaluate planetary vorticity `f_f = 2 * omega * (axis . c_f)` at dual vertices `[F]`."""
        om = _check_finite_float(omega, "omega")
        axis = _normalize_rotation_axis(rotation_axis)
        return 2.0 * om * (self.circumcenters @ axis)

    def trisk_perp_flux(self, flux: np.ndarray) -> np.ndarray:
        """Apply exact skew-symmetric TRiSK perpendicular flux reconstruction `F_e^perp`."""
        f, is_1d = _validate_cochain(flux, self.edge_count, "flux")
        if len(self.trisk_edges) == 0:
            return np.zeros_like(f)
        if is_1d:
            lf = f * self.dual_lengths
            terms = self.trisk_weights * lf[self.trisk_edges]
            return _csr_reduce(self.trisk_offsets, terms) / self.primal_lengths
        lf = f * self.dual_lengths[:, None]
        terms = self.trisk_weights[:, None] * lf[self.trisk_edges]
        return _csr_reduce(self.trisk_offsets, terms) / self.primal_lengths[:, None]

    def _validate_trisk_params(
        self,
        radius: float | None,
        omega: float,
        gravity: float,
        topography,
        rotation_axis,
    ) -> tuple[float, float, float, np.ndarray | None, np.ndarray]:
        r = self.radius_meters if radius is None else _check_pos_float(radius, "radius")
        if not math.isfinite(r * r):
            raise ValueError("radius squared overflows float64")
        om = _check_finite_float(omega, "omega")
        g = _check_pos_float(gravity, "gravity")
        axis = _normalize_rotation_axis(rotation_axis)
        topo = None
        if topography is not None:
            t_arr, t_1d = _validate_cochain(topography, self.vertex_count, "topography")
            if not t_1d:
                raise ValueError("topography must be a 1D vertex array [V]")
            topo = t_arr
        return r, om, g, topo, axis

    def _trisk_rhs_with_work(
        self,
        h: np.ndarray,
        u: np.ndarray,
        *,
        radius: float | None,
        omega: float,
        gravity: float,
        topography,
        rotation_axis,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        r, om, g, topo, axis = self._validate_trisk_params(radius, omega, gravity, topography, rotation_axis)
        h_arr, h_1d = _validate_cochain(h, self.vertex_count, "h")
        u_arr, u_1d = _validate_cochain(u, self.edge_count, "u")
        if not h_1d or not u_1d:
            raise ValueError("host TRiSK state expects 1D h [V] and u [E]")
        if np.any(h_arr <= 0.0):
            raise ValueError("fluid thickness h must be strictly positive")

        inv_r = 1.0 / r
        v0 = self.edges[:, 0]
        v1 = self.edges[:, 1]
        h_e = 0.5 * (h_arr[v0] + h_arr[v1])
        flux = h_e * u_arr

        # Continuity: dh/dt = -(1 / R) * div_unit(F).
        dh_dt = -inv_r * self.div(flux)

        # Cell kinetic energy K_i = (1 / A_i) * sum_{e ni i} (1/4) d_e l_e u_e^2
        # and Bernoulli head Phi_i = g * (h_i + b_i) + K_i.
        e_ke = 0.25 * self.primal_lengths * self.dual_lengths * (u_arr * u_arr)
        ke_sum = np.zeros(self.vertex_count, dtype=np.float64)
        np.add.at(ke_sum, v0, e_ke)
        np.add.at(ke_sum, v1, e_ke)
        ke = ke_sum / self.star0
        head = g * (h_arr + topo) + ke if topo is not None else g * h_arr + ke

        # Relative vorticity zeta_f, dual thickness h_f via exact kite areas, and PV q_f, q_e.
        zeta_f = inv_r * self.curl(u_arr)
        f_idx = self.faces
        ka = self.kite_areas
        h_f = (
            ka[:, 0] * h_arr[f_idx[:, 0]]
            + ka[:, 1] * h_arr[f_idx[:, 1]]
            + ka[:, 2] * h_arr[f_idx[:, 2]]
        ) * self.star2
        if not np.isfinite(h_f).all() or np.any(h_f <= 0.0):
            raise ValueError("dual-vertex fluid thickness h_f must be strictly positive")
        f_f = 2.0 * om * (self.circumcenters @ axis)
        q_f = (zeta_f + f_f) / h_f
        q_e = 0.5 * (q_f[self.edge_faces[:, 0]] + q_f[self.edge_faces[:, 1]])

        # Skew-symmetric PV flux term: -(1 / d_e) sum_{e'} w_{e, e'} l_{e'} * 0.5*(q_e + q_{e'}) * F_{e'}.
        pv_term = -0.5 * (q_e * self.trisk_perp_flux(flux) + self.trisk_perp_flux(q_e * flux))
        du_dt = pv_term - inv_r * self.grad(head)
        if not np.isfinite(dh_dt).all() or not np.isfinite(du_dt).all():
            raise ValueError("TRiSK RHS overflowed to nonfinite values")

        coriolis_work = (r * r) * float(np.sum(self.primal_lengths * self.dual_lengths * flux * pv_term))
        if not math.isfinite(coriolis_work):
            raise ValueError("TRiSK coriolis_work overflowed to nonfinite value")
        return dh_dt, du_dt, coriolis_work

    def trisk_rhs(
        self,
        h: np.ndarray,
        u: np.ndarray,
        *,
        radius: float | None = None,
        omega: float = 7.292e-5,
        gravity: float = 9.80616,
        topography: np.ndarray | None = None,
        rotation_axis=(0.0, 0.0, 1.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate vector-invariant nonlinear rotating shallow-water RHS `(dh/dt, du/dt)`."""
        dh_dt, du_dt, _ = self._trisk_rhs_with_work(
            h,
            u,
            radius=radius,
            omega=omega,
            gravity=gravity,
            topography=topography,
            rotation_axis=rotation_axis,
        )
        return dh_dt, du_dt

    def trisk_stable_dt(
        self,
        state,
        *,
        radius: float | None = None,
        gravity: float = 9.80616,
    ) -> float:
        """CFL-type step-size estimate for `trisk_step_rk4` from a state `(h, u)`.

        Returns `min(primal edge length) * radius / (sqrt(gravity * max(h)) + max|u|)` in seconds.
        It is guidance, not a guarantee; use a safety factor (for example `0.5 * trisk_stable_dt(...)`).
        """
        if not isinstance(state, (tuple, list)) or len(state) != 2:
            raise ValueError("state must be a pair (h, u)")
        h_arr, h_1d = _validate_cochain(state[0], self.vertex_count, "h")
        u_arr, u_1d = _validate_cochain(state[1], self.edge_count, "u")
        if not h_1d or not u_1d:
            raise ValueError("host TRiSK state expects 1D h [V] and u [E]")
        if np.any(h_arr <= 0.0):
            raise ValueError("fluid thickness h must be strictly positive")
        r = self.radius_meters if radius is None else _check_pos_float(radius, "radius")
        g = _check_pos_float(gravity, "gravity")
        speed = math.sqrt(g * float(np.max(h_arr))) + float(np.max(np.abs(u_arr)))
        dt = float(np.min(self.primal_lengths)) * r / speed
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("TRiSK stable step estimate is not finite and positive")
        return dt

    def trisk_step_rk4(
        self,
        h: np.ndarray,
        u: np.ndarray,
        dt: float,
        *,
        radius: float | None = None,
        omega: float = 7.292e-5,
        gravity: float = 9.80616,
        topography: np.ndarray | None = None,
        rotation_axis=(0.0, 0.0, 1.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance `(h, u)` by one classical 4th-order Runge-Kutta step `dt`.

        The step size is not checked against a stability limit. An unstable `dt` typically surfaces as
        a nonpositive thickness in an intermediate stage; see `trisk_stable_dt` for an estimate.
        """
        dt_f = _check_finite_float(dt, "dt")
        if dt_f < 0.0:
            raise ValueError("dt must be nonnegative")
        h_arr, h_1d = _validate_cochain(h, self.vertex_count, "h")
        u_arr, u_1d = _validate_cochain(u, self.edge_count, "u")
        if not h_1d or not u_1d:
            raise ValueError("host TRiSK state expects 1D h [V] and u [E]")
        if np.any(h_arr <= 0.0):
            raise ValueError("fluid thickness h must be strictly positive")
        self._validate_trisk_params(radius, omega, gravity, topography, rotation_axis)
        if dt_f == 0.0:
            return h_arr.copy(), u_arr.copy()

        kw = dict(
            radius=radius,
            omega=omega,
            gravity=gravity,
            topography=topography,
            rotation_axis=rotation_axis,
        )
        k1_h, k1_u = self.trisk_rhs(h_arr, u_arr, **kw)
        k2_h, k2_u = self.trisk_rhs(h_arr + 0.5 * dt_f * k1_h, u_arr + 0.5 * dt_f * k1_u, **kw)
        k3_h, k3_u = self.trisk_rhs(h_arr + 0.5 * dt_f * k2_h, u_arr + 0.5 * dt_f * k2_u, **kw)
        k4_h, k4_u = self.trisk_rhs(h_arr + dt_f * k3_h, u_arr + dt_f * k3_u, **kw)

        c = dt_f / 6.0
        h_next = h_arr + c * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
        u_next = u_arr + c * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
        if not np.isfinite(h_next).all() or np.any(h_next <= 0.0) or not np.isfinite(u_next).all():
            raise ValueError("RK4 step produced nonfinite state or nonpositive fluid thickness")
        return h_next, u_next

    def trisk_diagnostics(
        self,
        h: np.ndarray,
        u: np.ndarray,
        *,
        radius: float | None = None,
        omega: float = 7.292e-5,
        gravity: float = 9.80616,
        topography: np.ndarray | None = None,
        rotation_axis=(0.0, 0.0, 1.0),
    ) -> dict[str, float]:
        """Compute total mass, total energy, potential enstrophy, Coriolis work, and `min_h`."""
        r, om, g, topo, axis = self._validate_trisk_params(radius, omega, gravity, topography, rotation_axis)
        _, _, coriolis_work = self._trisk_rhs_with_work(
            h,
            u,
            radius=r,
            omega=om,
            gravity=g,
            topography=topo,
            rotation_axis=axis,
        )
        h_arr, _ = _validate_cochain(h, self.vertex_count, "h")
        u_arr, _ = _validate_cochain(u, self.edge_count, "u")
        r2 = r * r
        inv_r = 1.0 / r

        mass_unit = float(np.dot(self.star0, h_arr))
        if topo is not None:
            pe_unit = float(np.dot(self.star0, 0.5 * g * h_arr * h_arr + g * h_arr * topo))
        else:
            pe_unit = float(np.dot(self.star0, 0.5 * g * h_arr * h_arr))
        h_e = 0.5 * (h_arr[self.edges[:, 0]] + h_arr[self.edges[:, 1]])
        ke_unit = float(np.sum(0.5 * self.primal_lengths * self.dual_lengths * h_e * (u_arr * u_arr)))

        zeta_f = inv_r * self.curl(u_arr)
        f_idx = self.faces
        ka = self.kite_areas
        h_f = (
            ka[:, 0] * h_arr[f_idx[:, 0]]
            + ka[:, 1] * h_arr[f_idx[:, 1]]
            + ka[:, 2] * h_arr[f_idx[:, 2]]
        ) * self.star2
        f_f = 2.0 * om * (self.circumcenters @ axis)
        q_f = (zeta_f + f_f) / h_f
        enstrophy_unit = float(np.sum(0.5 * self.tri_areas * h_f * (q_f * q_f)))

        total_mass = r2 * mass_unit
        total_energy = r2 * (pe_unit + ke_unit)
        potential_enstrophy = r2 * enstrophy_unit
        min_h = float(np.min(h_arr))
        for label, val in (
            ("total_mass", total_mass),
            ("total_energy", total_energy),
            ("potential_enstrophy", potential_enstrophy),
            ("coriolis_work", coriolis_work),
            ("min_h", min_h),
        ):
            if not math.isfinite(val):
                raise ValueError(f"TRiSK diagnostic {label} overflowed to nonfinite value")
        return {
            "total_mass": total_mass,
            "total_energy": total_energy,
            "potential_enstrophy": potential_enstrophy,
            "coriolis_work": coriolis_work,
            "min_h": min_h,
        }

    def williamson2_state(
        self,
        radius: float,
        omega: float,
        gravity: float,
        u0: float,
        h0: float,
        alpha_rad: float = 0.0,
        *,
        topography: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct the analytical Williamson Test Case 2 geostrophic balance state `(h, u)`."""
        r = _check_pos_float(radius, "radius")
        if not math.isfinite(r * r):
            raise ValueError("radius squared overflows float64")
        om = _check_finite_float(omega, "omega")
        g = _check_pos_float(gravity, "gravity")
        u0_f = _check_finite_float(u0, "u0")
        h0_f = _check_finite_float(h0, "h0")
        alpha_f = _check_finite_float(alpha_rad, "alpha_rad")
        topo = None
        if topography is not None:
            t_arr, t_1d = _validate_cochain(topography, self.vertex_count, "topography")
            if not t_1d:
                raise ValueError("topography must be a 1D vertex array [V]")
            topo = t_arr

        axis = _normalize_rotation_axis((-math.sin(alpha_f), 0.0, math.cos(alpha_f)))
        coeff = (r * om * u0_f + 0.5 * u0_f * u0_f) / g
        sin_lat = self.sites @ axis
        h = h0_f - coeff * (sin_lat * sin_lat)
        if topo is not None:
            h = h - topo
        if not np.isfinite(h).all() or np.any(h <= 0.0):
            raise ValueError("Williamson 2 thickness is nonpositive or nonfinite")

        psi = -r * u0_f * (self.circumcenters @ axis)
        u = (1.0 / r) * self.skew_grad(psi)
        return h, u


# ==========================================================================
# Lazy PyTorch CUDA DEC Operators & Differentiable Topological Neural Operator
# ==========================================================================


def _build_torch_classes() -> dict[str, type]:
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
            if dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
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
        if dtype in mapping:
            return mapping[dtype]
        raise ValueError(f"unsupported torch dtype: {dtype!r}")

    def _validate_device_dtype(dev: torch.device, dt: torch.dtype) -> None:
        if dev.type == "cpu" and dt in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"{dt} is not supported for sparse CSR DEC operators on CPU; use float32 or float64"
            )

    def _make_linear(
        in_features: int,
        out_features: int,
        *,
        bias: bool,
        device: torch.device,
        dtype: torch.dtype,
        gen: torch.Generator,
    ) -> nn.Linear:
        # Allocate on meta device to avoid mutating global CPU/CUDA RNG, then fill from local generator.
        layer = nn.Linear(in_features, out_features, bias=bias, device="meta", dtype=dtype)
        layer.to_empty(device=device)
        bound = 1.0 / math.sqrt(in_features)
        gen_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        with torch.no_grad():
            w = torch.empty((out_features, in_features), dtype=gen_dtype).uniform_(-bound, bound, generator=gen)
            layer.weight.copy_(w.to(device=device, dtype=dtype))
            if layer.bias is not None:
                b = torch.empty((out_features,), dtype=gen_dtype).uniform_(-bound, bound, generator=gen)
                layer.bias.copy_(b.to(device=device, dtype=dtype))
        return layer

    def _to_sparse_csr_quiet(mat: torch.Tensor) -> torch.Tensor:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Sparse CSR tensor support is in beta state",
                category=UserWarning,
            )
            return mat.to_sparse_csr()

    def _make_sparse_csr_quiet(
        crow_indices: torch.Tensor,
        col_indices: torch.Tensor,
        values: torch.Tensor,
        size: tuple[int, int],
    ) -> torch.Tensor:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Sparse CSR tensor support is in beta state",
                category=UserWarning,
            )
            return torch.sparse_csr_tensor(
                crow_indices,
                col_indices,
                values,
                size=size,
                device=values.device,
                dtype=values.dtype,
            )

    def _convert_sparse_csr(mat: torch.Tensor, fn) -> torch.Tensor:
        vals = fn(mat.values())
        crow = mat.crow_indices().to(device=vals.device)
        col = mat.col_indices().to(device=vals.device)
        return _make_sparse_csr_quiet(crow, col, vals, tuple(mat.shape))

    def _to_2d_cols(x: torch.Tensor, expected_n: int, name: str) -> tuple[torch.Tensor, tuple[int, ...], int]:
        """Normalize `[N]`, `[B, N]`, or `[B, N, C]` to contiguous `[N, K]`."""
        if x.ndim == 1:
            if x.shape[0] != expected_n:
                raise ValueError(f"{name} shape {tuple(x.shape)} does not match expected N={expected_n}")
            return x.unsqueeze(-1), x.shape, 1
        if x.ndim == 2:
            if x.shape[1] != expected_n:
                raise ValueError(f"{name} shape {tuple(x.shape)} expected [B, {expected_n}]")
            return x.transpose(0, 1).contiguous(), x.shape, 2
        if x.ndim == 3:
            if x.shape[1] != expected_n:
                raise ValueError(f"{name} shape {tuple(x.shape)} expected [B, {expected_n}, C]")
            b, n, c = x.shape
            return x.permute(1, 0, 2).reshape(n, b * c).contiguous(), x.shape, 3
        raise ValueError(f"{name} must have 1, 2, or 3 dims ([N], [B, N], or [B, N, C])")

    def _from_2d_cols(mat: torch.Tensor, orig_shape: tuple[int, ...], ndim: int) -> torch.Tensor:
        n_out = mat.shape[0]
        if ndim == 1:
            return mat[:, 0]
        if ndim == 2:
            return mat.transpose(0, 1).contiguous()
        b, _, c = orig_shape
        return mat.reshape(n_out, b, c).permute(1, 0, 2).contiguous()

    def _pcg_a0_solve(
        op: "TorchDecOperator",
        rhs_2d: torch.Tensor,
        *,
        tol: float,
        max_iters: int,
        fixed_iters: int | None,
    ) -> torch.Tensor:
        """Batched zero-mean Jacobi-PCG solving `A0 phi = rhs` for `[V, K]` columns."""
        x = torch.zeros_like(rhs_2d)
        if rhs_2d.shape[1] == 0:
            return x
        r = rhs_2d - rhs_2d.mean(dim=0, keepdim=True)
        inv_d = op.inv_diag_a0.unsqueeze(-1)
        z = r * inv_d
        z = z - z.mean(dim=0, keepdim=True)
        p = z
        rz = (r * z).sum(dim=0, keepdim=True)

        if fixed_iters is not None:
            # Zero host-device syncs: 100% CUDA-Graph capturable.
            for _ in range(fixed_iters):
                ap = torch.sparse.mm(op._A0_csr, p)
                pap = (p * ap).sum(dim=0, keepdim=True)
                active = pap > 0.0
                safe_pap = torch.where(active, pap, torch.ones_like(pap))
                alpha = torch.where(active, rz / safe_pap, torch.zeros_like(pap))
                x = x + alpha * p
                r = r - alpha * ap
                r = r - r.mean(dim=0, keepdim=True)
                z = r * inv_d
                z = z - z.mean(dim=0, keepdim=True)
                rz_new = (r * z).sum(dim=0, keepdim=True)
                safe_rz = torch.where(rz > 0.0, rz, torch.ones_like(rz))
                beta = torch.where(active & (rz > 0.0), rz_new / safe_rz, torch.zeros_like(rz))
                p = z + beta * p
                rz = rz_new
            return x

        b_norm = torch.linalg.norm(r, dim=0, keepdim=True)
        if float(b_norm.max().item()) == 0.0:
            return x
        safe_bnorm = b_norm.clamp_min(1e-30)
        check_every = 4
        converged = False
        last_rel = float("inf")

        for it in range(1, max_iters + 1):
            ap = torch.sparse.mm(op._A0_csr, p)
            pap = (p * ap).sum(dim=0, keepdim=True)
            active = pap > 0.0
            safe_pap = torch.where(active, pap, torch.ones_like(pap))
            alpha = torch.where(active, rz / safe_pap, torch.zeros_like(pap))
            x = x + alpha * p
            r = r - alpha * ap
            r = r - r.mean(dim=0, keepdim=True)
            if (it % check_every == 0) or (it == max_iters):
                rel = torch.linalg.norm(r, dim=0, keepdim=True) / safe_bnorm
                rel = torch.where(b_norm > 0.0, rel, torch.zeros_like(rel))
                last_rel = float(rel.max().item())
                if last_rel <= tol:
                    converged = True
                    break
            z = r * inv_d
            z = z - z.mean(dim=0, keepdim=True)
            rz_new = (r * z).sum(dim=0, keepdim=True)
            safe_rz = torch.where(rz > 0.0, rz, torch.ones_like(rz))
            beta = torch.where(active & (rz > 0.0), rz_new / safe_rz, torch.zeros_like(rz))
            p = z + beta * p
            rz = rz_new
        if not converged:
            raise RuntimeError(
                f"PCG A0 failed to converge to tol={tol:.3e} within {max_iters} iterations (final rel={last_rel:.3e})"
            )
        return x

    def _pcg_a2_solve(
        op: "TorchDecOperator",
        rhs_2d: torch.Tensor,
        *,
        tol: float,
        max_iters: int,
        fixed_iters: int | None,
    ) -> torch.Tensor:
        """Batched zero-mean Jacobi-PCG solving `A2 psi = rhs` for `[F, K]` columns."""
        x = torch.zeros_like(rhs_2d)
        if rhs_2d.shape[1] == 0:
            return x
        r = rhs_2d - rhs_2d.mean(dim=0, keepdim=True)
        inv_d = op.inv_diag_a2.unsqueeze(-1)
        z = r * inv_d
        z = z - z.mean(dim=0, keepdim=True)
        p = z
        rz = (r * z).sum(dim=0, keepdim=True)

        if fixed_iters is not None:
            for _ in range(fixed_iters):
                ap = torch.sparse.mm(op._A2_csr, p)
                pap = (p * ap).sum(dim=0, keepdim=True)
                active = pap > 0.0
                safe_pap = torch.where(active, pap, torch.ones_like(pap))
                alpha = torch.where(active, rz / safe_pap, torch.zeros_like(pap))
                x = x + alpha * p
                r = r - alpha * ap
                r = r - r.mean(dim=0, keepdim=True)
                z = r * inv_d
                z = z - z.mean(dim=0, keepdim=True)
                rz_new = (r * z).sum(dim=0, keepdim=True)
                safe_rz = torch.where(rz > 0.0, rz, torch.ones_like(rz))
                beta = torch.where(active & (rz > 0.0), rz_new / safe_rz, torch.zeros_like(rz))
                p = z + beta * p
                rz = rz_new
            return x

        b_norm = torch.linalg.norm(r, dim=0, keepdim=True)
        if float(b_norm.max().item()) == 0.0:
            return x
        safe_bnorm = b_norm.clamp_min(1e-30)
        check_every = 4
        converged = False
        last_rel = float("inf")

        for it in range(1, max_iters + 1):
            ap = torch.sparse.mm(op._A2_csr, p)
            pap = (p * ap).sum(dim=0, keepdim=True)
            active = pap > 0.0
            safe_pap = torch.where(active, pap, torch.ones_like(pap))
            alpha = torch.where(active, rz / safe_pap, torch.zeros_like(pap))
            x = x + alpha * p
            r = r - alpha * ap
            r = r - r.mean(dim=0, keepdim=True)
            if (it % check_every == 0) or (it == max_iters):
                rel = torch.linalg.norm(r, dim=0, keepdim=True) / safe_bnorm
                rel = torch.where(b_norm > 0.0, rel, torch.zeros_like(rel))
                last_rel = float(rel.max().item())
                if last_rel <= tol:
                    converged = True
                    break
            z = r * inv_d
            z = z - z.mean(dim=0, keepdim=True)
            rz_new = (r * z).sum(dim=0, keepdim=True)
            safe_rz = torch.where(rz > 0.0, rz, torch.ones_like(rz))
            beta = torch.where(active & (rz > 0.0), rz_new / safe_rz, torch.zeros_like(rz))
            p = z + beta * p
            rz = rz_new
        if not converged:
            raise RuntimeError(
                f"PCG A2 failed to converge to tol={tol:.3e} within {max_iters} iterations (final rel={last_rel:.3e})"
            )
        return x

    class _SparseCsrMMFn(torch.autograd.Function):
        """Differentiable SpMM using precomputed CSR transpose (CPU/CUDA & higher-order safe)."""

        @staticmethod
        def forward(ctx, x: torch.Tensor, mat: torch.Tensor, mat_t: torch.Tensor) -> torch.Tensor:
            ctx.mat = mat
            ctx.mat_t = mat_t
            return torch.sparse.mm(mat, x)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            return _SparseCsrMMFn.apply(grad_out.contiguous(), ctx.mat_t, ctx.mat), None, None

    class _AbsD0TFn(torch.autograd.Function):
        """Differentiable unsigned vertex-edge incidence gather `(|d0^T| @ x)_i = sum_{e ni i} x_e`."""

        @staticmethod
        def forward(ctx, x: torch.Tensor, abs_d0t_csr: torch.Tensor, v0: torch.Tensor, v1: torch.Tensor):
            ctx.v0 = v0
            ctx.v1 = v1
            return torch.sparse.mm(abs_d0t_csr, x)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            return grad_out[ctx.v0] + grad_out[ctx.v1], None, None, None

    class _D0TFn(torch.autograd.Function):
        """Differentiable `d0^T @ x` with exact analytic transpose `d0 @ g = g[v1] - g[v0]`."""

        @staticmethod
        def forward(ctx, x: torch.Tensor, d0t_csr: torch.Tensor, v0: torch.Tensor, v1: torch.Tensor):
            ctx.v0 = v0
            ctx.v1 = v1
            return torch.sparse.mm(d0t_csr, x)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            return grad_out[ctx.v1] - grad_out[ctx.v0], None, None, None

    class _DivergenceFreeProjectFn(torch.autograd.Function):
        """Exact implicit-adjoint divergence-free projection `u_out = P u`.

        Forward:  `u_out = u - D^-1 d0 A0^+ d0^T L u`  (1 PCG solve, O(1) saved state)
        Backward: `dL/du = W P W^-1 (dL/du_out) = g - L d0 A0^+ d0^T D^-1 g`  (1 PCG solve)
        """

        @staticmethod
        def forward(ctx, u: torch.Tensor, op: "TorchDecOperator", tol: float, max_iters: int, fixed_iters: int | None):
            u2d, orig_shape, ndim = _to_2d_cols(u, op.edge_count, "u")
            with torch.no_grad():
                rhs = torch.sparse.mm(op._d0t_csr, u2d * op.dual_lengths.unsqueeze(-1))
                phi = _pcg_a0_solve(op, rhs, tol=tol, max_iters=max_iters, fixed_iters=fixed_iters)
                grad_phi = (phi[op.edge_v1] - phi[op.edge_v0]) * op.inv_primal_lengths.unsqueeze(-1)
                out2d = u2d - grad_phi
            ctx.op = op
            ctx.tol = tol
            ctx.max_iters = max_iters
            ctx.fixed_iters = fixed_iters
            return _from_2d_cols(out2d, orig_shape, ndim)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            op = ctx.op
            g2d, orig_shape, ndim = _to_2d_cols(grad_out, op.edge_count, "grad_out")
            with torch.no_grad():
                # Exact Euclidean adjoint P^T g = W P W^-1 g = g - L d0 A0^+ d0^T (D^-1 g).
                rhs_bwd = torch.sparse.mm(op._d0t_csr, g2d * op.inv_primal_lengths.unsqueeze(-1))
                eta = _pcg_a0_solve(
                    op,
                    rhs_bwd,
                    tol=ctx.tol,
                    max_iters=ctx.max_iters,
                    fixed_iters=ctx.fixed_iters,
                )
                d0_eta = eta[op.edge_v1] - eta[op.edge_v0]
                grad_u2d = g2d - op.dual_lengths.unsqueeze(-1) * d0_eta
            return _from_2d_cols(grad_u2d, orig_shape, ndim), None, None, None, None

    class TorchDecOperator(nn.Module):
        """Differentiable PyTorch CUDA/CPU Discrete Exterior Calculus operator module.

        Every buffer is geometry derived from the `DecComplex` passed to the constructor. Geometry is
        not learned state: the buffers are non-persistent, so `state_dict()` carries none of them and
        `load_state_dict` never replaces them (legacy checkpoints that still hold them are accepted and
        those entries ignored).
        """

        def _register_geometry(self, name: str, value: torch.Tensor) -> None:
            self.register_buffer(name, value, persistent=False)

        def _load_from_state_dict(
            self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        ):
            legacy = [prefix + name for name in self._buffers if prefix + name in state_dict]
            if legacy:
                for key in legacy:
                    del state_dict[key]
                warnings.warn(
                    f"ignoring {len(legacy)} DEC geometry entries in a legacy checkpoint under {prefix!r}; "
                    "DEC geometry comes from the DecComplex passed to the constructor",
                    UserWarning,
                    stacklevel=2,
                )
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )

        def __init__(self, complex_obj: DecComplex, *, device="cuda", dtype=torch.float32):
            super().__init__()
            if not isinstance(complex_obj, DecComplex):
                raise TypeError("validated DecComplex required")
            dev = _resolve_device(device)
            dt = _resolve_dtype(dtype)
            _validate_device_dtype(dev, dt)

            self.complex = complex_obj
            self.vertex_count = complex_obj.vertex_count
            self.edge_count = complex_obj.edge_count
            self.face_count = complex_obj.face_count

            self._register_geometry("edge_v0", torch.as_tensor(complex_obj.edges[:, 0].copy(), dtype=torch.long, device=dev))
            self._register_geometry("edge_v1", torch.as_tensor(complex_obj.edges[:, 1].copy(), dtype=torch.long, device=dev))
            self._register_geometry("edge_t_left", torch.as_tensor(complex_obj.edge_faces[:, 0].copy(), dtype=torch.long, device=dev))
            self._register_geometry("edge_t_right", torch.as_tensor(complex_obj.edge_faces[:, 1].copy(), dtype=torch.long, device=dev))
            self._register_geometry("faces", torch.as_tensor(complex_obj.faces.copy(), dtype=torch.long, device=dev))
            self._register_geometry("face_edges", torch.as_tensor(complex_obj.face_edges.copy(), dtype=torch.long, device=dev))
            self._register_geometry("face_edge_signs", torch.as_tensor(complex_obj.face_edge_signs.astype(np.float64), dtype=dt, device=dev))

            self._register_geometry("sites", torch.as_tensor(complex_obj.sites.copy(), dtype=dt, device=dev))
            self._register_geometry("circumcenters", torch.as_tensor(complex_obj.circumcenters.copy(), dtype=dt, device=dev))
            self._register_geometry("kite_areas", torch.as_tensor(complex_obj.kite_areas.copy(), dtype=dt, device=dev))

            self._register_geometry("star0", torch.as_tensor(complex_obj.star0.copy(), dtype=dt, device=dev))
            self._register_geometry("inv_star0", torch.as_tensor(1.0 / complex_obj.star0, dtype=dt, device=dev))
            self._register_geometry("star1", torch.as_tensor(complex_obj.star1.copy(), dtype=dt, device=dev))
            self._register_geometry("inv_star1", torch.as_tensor(1.0 / complex_obj.star1, dtype=dt, device=dev))
            self._register_geometry("tri_areas", torch.as_tensor(complex_obj.tri_areas.copy(), dtype=dt, device=dev))
            self._register_geometry("star2", torch.as_tensor(complex_obj.star2.copy(), dtype=dt, device=dev))
            self._register_geometry("primal_lengths", torch.as_tensor(complex_obj.primal_lengths.copy(), dtype=dt, device=dev))
            self._register_geometry("inv_primal_lengths", torch.as_tensor(1.0 / complex_obj.primal_lengths, dtype=dt, device=dev))
            self._register_geometry("dual_lengths", torch.as_tensor(complex_obj.dual_lengths.copy(), dtype=dt, device=dev))
            self._register_geometry("inv_dual_lengths", torch.as_tensor(1.0 / complex_obj.dual_lengths, dtype=dt, device=dev))
            edge_w = complex_obj.primal_lengths * complex_obj.dual_lengths
            self._register_geometry("edge_weight", torch.as_tensor(edge_w, dtype=dt, device=dev))
            self._register_geometry("inv_edge_weight", torch.as_tensor(1.0 / edge_w, dtype=dt, device=dev))
            self._register_geometry("inv_diag_a0", torch.as_tensor(1.0 / complex_obj._diag_a0, dtype=dt, device=dev))
            self._register_geometry("inv_diag_a2", torch.as_tensor(1.0 / complex_obj._diag_a2, dtype=dt, device=dev))
            self._build_sparse_operators(complex_obj, dev, dt)

        _SPARSE_ATTRS = ("_d0t_csr", "_abs_d0t_csr", "_A0_csr", "_A2_csr", "_trisk_csr", "_trisk_t_csr")

        def __getstate__(self):
            # Sparse CSR tensors cannot be deep-copied; they are rebuilt from `self.complex` on restore.
            state = super().__getstate__()
            for name in self._SPARSE_ATTRS:
                state.pop(name, None)
            return state

        def __setstate__(self, state):
            super().__setstate__(state)
            self._build_sparse_operators(self.complex, self.star0.device, self.star0.dtype)

        def _build_sparse_operators(self, complex_obj: DecComplex, dev: torch.device, dt: torch.dtype) -> None:
            nv, ne, nf = complex_obj.vertex_count, complex_obj.edge_count, complex_obj.face_count

            # Build sparse CSR matrices: d0^T [V, E], A0 = d0^T star1 d0 [V, V], A2 = d1 star1^-1 d1^T [F, F].
            e_ids = np.arange(ne, dtype=np.int64)
            v0 = complex_obj.edges[:, 0]
            v1 = complex_obj.edges[:, 1]
            d0t_r = np.concatenate([v0, v1])
            d0t_c = np.concatenate([e_ids, e_ids])
            d0t_v = np.concatenate([-np.ones(ne, dtype=np.float64), np.ones(ne, dtype=np.float64)])
            self._d0t_csr = _to_sparse_csr_quiet(
                torch.sparse_coo_tensor(
                    torch.as_tensor(np.stack([d0t_r, d0t_c]), dtype=torch.long, device=dev),
                    torch.as_tensor(d0t_v, dtype=dt, device=dev),
                    size=(nv, ne),
                    device=dev,
                    dtype=dt,
                ).coalesce()
            )
            self._abs_d0t_csr = _to_sparse_csr_quiet(
                torch.sparse_coo_tensor(
                    torch.as_tensor(np.stack([d0t_r, d0t_c]), dtype=torch.long, device=dev),
                    torch.as_tensor(np.ones(2 * ne, dtype=np.float64), dtype=dt, device=dev),
                    size=(nv, ne),
                    device=dev,
                    dtype=dt,
                ).coalesce()
            )

            s1 = complex_obj.star1
            diag0_idx = np.arange(nv, dtype=np.int64)
            a0_r = np.concatenate([v0, v1, diag0_idx])
            a0_c = np.concatenate([v1, v0, diag0_idx])
            a0_v = np.concatenate([-s1, -s1, complex_obj._diag_a0])
            self._A0_csr = _to_sparse_csr_quiet(
                torch.sparse_coo_tensor(
                    torch.as_tensor(np.stack([a0_r, a0_c]), dtype=torch.long, device=dev),
                    torch.as_tensor(a0_v, dtype=dt, device=dev),
                    size=(nv, nv),
                    device=dev,
                    dtype=dt,
                ).coalesce()
            )

            tl = complex_obj.edge_faces[:, 0]
            tr = complex_obj.edge_faces[:, 1]
            inv_s1 = 1.0 / s1
            diag2_idx = np.arange(nf, dtype=np.int64)
            a2_r = np.concatenate([tl, tr, diag2_idx])
            a2_c = np.concatenate([tr, tl, diag2_idx])
            a2_v = np.concatenate([-inv_s1, -inv_s1, complex_obj._diag_a2])
            self._A2_csr = _to_sparse_csr_quiet(
                torch.sparse_coo_tensor(
                    torch.as_tensor(np.stack([a2_r, a2_c]), dtype=torch.long, device=dev),
                    torch.as_tensor(a2_v, dtype=dt, device=dev),
                    size=(nf, nf),
                    device=dev,
                    dtype=dt,
                ).coalesce()
            )

            self._trisk_nnz = int(len(complex_obj.trisk_edges))
            self._trisk_csr = _make_sparse_csr_quiet(
                torch.as_tensor(complex_obj.trisk_offsets.copy(), dtype=torch.int64, device=dev),
                torch.as_tensor(complex_obj.trisk_edges.copy(), dtype=torch.int64, device=dev),
                torch.as_tensor(complex_obj.trisk_weights.copy(), dtype=dt, device=dev),
                size=(ne, ne),
            )
            if self._trisk_nnz == 0:
                self._trisk_t_csr = self._trisk_csr
            else:
                tr_rows = np.repeat(np.arange(ne, dtype=np.int64), np.diff(complex_obj.trisk_offsets))
                tr_cols = complex_obj.trisk_edges
                tr_vals = complex_obj.trisk_weights
                t_ord = np.lexsort((tr_rows, tr_cols))
                t_rows_s = tr_cols[t_ord]
                t_cols_s = tr_rows[t_ord].astype(np.int64, copy=True)
                t_vals_s = tr_vals[t_ord].astype(np.float64, copy=True)
                t_counts = np.bincount(t_rows_s, minlength=ne)
                t_off = np.zeros(ne + 1, dtype=np.int64)
                np.cumsum(t_counts, out=t_off[1:])
                self._trisk_t_csr = _make_sparse_csr_quiet(
                    torch.as_tensor(t_off, dtype=torch.int64, device=dev),
                    torch.as_tensor(t_cols_s, dtype=torch.int64, device=dev),
                    torch.as_tensor(t_vals_s, dtype=dt, device=dev),
                    size=(ne, ne),
                )

        @property
        def device(self) -> torch.device:
            return self.star0.device

        @property
        def dtype(self) -> torch.dtype:
            return self.star0.dtype

        def _apply(self, fn, recurse: bool = True):
            probe = fn(self.star0.new_empty(0))
            if isinstance(probe, torch.Tensor):
                _validate_device_dtype(probe.device, probe.dtype)
            super()._apply(fn, recurse=recurse)
            self._d0t_csr = _convert_sparse_csr(self._d0t_csr, fn)
            self._abs_d0t_csr = _convert_sparse_csr(self._abs_d0t_csr, fn)
            self._A0_csr = _convert_sparse_csr(self._A0_csr, fn)
            self._A2_csr = _convert_sparse_csr(self._A2_csr, fn)
            self._trisk_csr = _convert_sparse_csr(self._trisk_csr, fn)
            self._trisk_t_csr = _convert_sparse_csr(self._trisk_t_csr, fn)
            return self

        def _check_tensor(self, x: torch.Tensor, name: str) -> None:
            if not isinstance(x, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if x.device != self.device or x.dtype != self.dtype:
                raise ValueError(f"{name} device/dtype ({x.device}, {x.dtype}) must match module ({self.device}, {self.dtype})")

        def d0(self, phi: torch.Tensor) -> torch.Tensor:
            self._check_tensor(phi, "phi")
            x, orig, ndim = _to_2d_cols(phi, self.vertex_count, "phi")
            return _from_2d_cols(x[self.edge_v1] - x[self.edge_v0], orig, ndim)

        def d1(self, alpha: torch.Tensor) -> torch.Tensor:
            self._check_tensor(alpha, "alpha")
            x, orig, ndim = _to_2d_cols(alpha, self.edge_count, "alpha")
            s = self.face_edge_signs
            out = (
                s[:, 0:1] * x[self.face_edges[:, 0]]
                + s[:, 1:2] * x[self.face_edges[:, 1]]
                + s[:, 2:3] * x[self.face_edges[:, 2]]
            )
            return _from_2d_cols(out, orig, ndim)

        def d0_transpose(self, beta: torch.Tensor) -> torch.Tensor:
            self._check_tensor(beta, "beta")
            x, orig, ndim = _to_2d_cols(beta, self.edge_count, "beta")
            return _from_2d_cols(_D0TFn.apply(x, self._d0t_csr, self.edge_v0, self.edge_v1), orig, ndim)

        def d1_transpose(self, gamma: torch.Tensor) -> torch.Tensor:
            self._check_tensor(gamma, "gamma")
            x, orig, ndim = _to_2d_cols(gamma, self.face_count, "gamma")
            return _from_2d_cols(x[self.edge_t_left] - x[self.edge_t_right], orig, ndim)

        def grad(self, phi: torch.Tensor) -> torch.Tensor:
            self._check_tensor(phi, "phi")
            x, orig, ndim = _to_2d_cols(phi, self.vertex_count, "phi")
            out = (x[self.edge_v1] - x[self.edge_v0]) * self.inv_primal_lengths.unsqueeze(-1)
            return _from_2d_cols(out, orig, ndim)

        def div(self, u: torch.Tensor) -> torch.Tensor:
            self._check_tensor(u, "u")
            x, orig, ndim = _to_2d_cols(u, self.edge_count, "u")
            flux = x * self.dual_lengths.unsqueeze(-1)
            out = -_D0TFn.apply(flux, self._d0t_csr, self.edge_v0, self.edge_v1) * self.inv_star0.unsqueeze(-1)
            return _from_2d_cols(out, orig, ndim)

        def curl(self, u: torch.Tensor) -> torch.Tensor:
            self._check_tensor(u, "u")
            x, orig, ndim = _to_2d_cols(u, self.edge_count, "u")
            du = x * self.primal_lengths.unsqueeze(-1)
            s = self.face_edge_signs
            circ = (
                s[:, 0:1] * du[self.face_edges[:, 0]]
                + s[:, 1:2] * du[self.face_edges[:, 1]]
                + s[:, 2:3] * du[self.face_edges[:, 2]]
            )
            return _from_2d_cols(circ * self.star2.unsqueeze(-1), orig, ndim)

        def skew_grad(self, psi: torch.Tensor) -> torch.Tensor:
            self._check_tensor(psi, "psi")
            x, orig, ndim = _to_2d_cols(psi, self.face_count, "psi")
            out = (x[self.edge_t_right] - x[self.edge_t_left]) * self.inv_dual_lengths.unsqueeze(-1)
            return _from_2d_cols(out, orig, ndim)

        def hodge_laplacian_0(self, phi: torch.Tensor) -> torch.Tensor:
            self._check_tensor(phi, "phi")
            x, orig, ndim = _to_2d_cols(phi, self.vertex_count, "phi")
            out = torch.sparse.mm(self._A0_csr, x) * self.inv_star0.unsqueeze(-1)
            return _from_2d_cols(out, orig, ndim)

        def hodge_laplacian_1(self, alpha: torch.Tensor) -> torch.Tensor:
            self._check_tensor(alpha, "alpha")
            x, orig, ndim = _to_2d_cols(alpha, self.edge_count, "alpha")
            inv0_d0t = torch.sparse.mm(self._d0t_csr, x * self.star1.unsqueeze(-1)) * self.inv_star0.unsqueeze(-1)
            term1 = inv0_d0t[self.edge_v1] - inv0_d0t[self.edge_v0]

            s = self.face_edge_signs
            d1_x = (
                s[:, 0:1] * x[self.face_edges[:, 0]]
                + s[:, 1:2] * x[self.face_edges[:, 1]]
                + s[:, 2:3] * x[self.face_edges[:, 2]]
            )
            s2_d1 = d1_x * self.star2.unsqueeze(-1)
            term2 = (s2_d1[self.edge_t_left] - s2_d1[self.edge_t_right]) * self.inv_star1.unsqueeze(-1)
            return _from_2d_cols(term1 + term2, orig, ndim)

        def hodge_laplacian_2(self, gamma: torch.Tensor) -> torch.Tensor:
            self._check_tensor(gamma, "gamma")
            x, orig, ndim = _to_2d_cols(gamma, self.face_count, "gamma")
            out = torch.sparse.mm(self._A2_csr, x * self.star2.unsqueeze(-1))
            return _from_2d_cols(out, orig, ndim)

        def vector_laplacian(self, u: torch.Tensor) -> torch.Tensor:
            self._check_tensor(u, "u")
            return -self.grad(self.div(u)) - self.skew_grad(self.curl(u))

        def velocity_inner_product(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            self._check_tensor(u, "u")
            self._check_tensor(v, "v")
            u2d, orig, ndim = _to_2d_cols(u, self.edge_count, "u")
            v2d, v_orig, v_ndim = _to_2d_cols(v, self.edge_count, "v")
            if orig != v_orig or ndim != v_ndim:
                raise ValueError("u and v shapes must match")
            ip = (self.edge_weight.unsqueeze(-1) * u2d * v2d).sum(dim=0)
            if ndim == 1:
                return ip[0]
            if ndim == 2:
                return ip
            b, _, c = orig
            return ip.reshape(b, c)

        def helmholtz_hodge_decompose(
            self,
            u: torch.Tensor,
            tol: float = 1e-10,
            max_iters: int = 500,
            *,
            fixed_iters: int | None = None,
        ) -> dict[str, torch.Tensor]:
            self._check_tensor(u, "u")
            if fixed_iters is not None:
                fixed_iters = _check_int(fixed_iters, 1, 100_000, "fixed_iters")
            else:
                if type(tol) not in (int, float) or not math.isfinite(tol) or tol <= 0.0:
                    raise ValueError("tol must be finite and positive")
                max_iters = _check_int(max_iters, 1, 100_000, "max_iters")

            u2d, orig, ndim = _to_2d_cols(u, self.edge_count, "u")
            rhs0 = torch.sparse.mm(self._d0t_csr, u2d * self.dual_lengths.unsqueeze(-1))
            phi2d = _pcg_a0_solve(self, rhs0, tol=tol, max_iters=max_iters, fixed_iters=fixed_iters)
            phi2d = phi2d - (self.star0.unsqueeze(-1) * phi2d).sum(dim=0, keepdim=True) / self.star0.sum()

            du = u2d * self.primal_lengths.unsqueeze(-1)
            s = self.face_edge_signs
            rhs2 = -(
                s[:, 0:1] * du[self.face_edges[:, 0]]
                + s[:, 1:2] * du[self.face_edges[:, 1]]
                + s[:, 2:3] * du[self.face_edges[:, 2]]
            )
            psi2d = _pcg_a2_solve(self, rhs2, tol=tol, max_iters=max_iters, fixed_iters=fixed_iters)
            psi2d = psi2d - (self.tri_areas.unsqueeze(-1) * psi2d).sum(dim=0, keepdim=True) / self.tri_areas.sum()

            u_div2d = (phi2d[self.edge_v1] - phi2d[self.edge_v0]) * self.inv_primal_lengths.unsqueeze(-1)
            u_curl2d = (psi2d[self.edge_t_right] - psi2d[self.edge_t_left]) * self.inv_dual_lengths.unsqueeze(-1)
            u_harm2d = u2d - u_div2d - u_curl2d

            return {
                "phi": _from_2d_cols(phi2d, orig, ndim),
                "psi": _from_2d_cols(psi2d, orig, ndim),
                "u_div": _from_2d_cols(u_div2d, orig, ndim),
                "u_curl": _from_2d_cols(u_curl2d, orig, ndim),
                "u_harmonic": _from_2d_cols(u_harm2d, orig, ndim),
            }

        def project_divergence_free(
            self,
            u: torch.Tensor,
            tol: float = 1e-10,
            max_iters: int = 500,
            *,
            fixed_iters: int | None = None,
        ) -> torch.Tensor:
            """Differentiable exact divergence-free projection with O(1)-memory implicit adjoint."""
            self._check_tensor(u, "u")
            if fixed_iters is not None:
                fixed_iters = _check_int(fixed_iters, 1, 100_000, "fixed_iters")
            else:
                if type(tol) not in (int, float) or not math.isfinite(tol) or tol <= 0.0:
                    raise ValueError("tol must be finite and positive")
                max_iters = _check_int(max_iters, 1, 100_000, "max_iters")
            return _DivergenceFreeProjectFn.apply(u, self, float(tol), int(max_iters), fixed_iters)

        # ------------------------------------------------------------------
        # Differentiable GPU TRiSK Nonlinear Rotating Shallow-Water Core
        # ------------------------------------------------------------------

        def trisk_coriolis_f(
            self,
            omega: float,
            rotation_axis=(0.0, 0.0, 1.0),
        ) -> torch.Tensor:
            """Evaluate planetary vorticity `f_f = 2 * omega * (axis . c_f)` on device `[F]`."""
            om = _check_finite_float(omega, "omega")
            axis_np = _normalize_rotation_axis(rotation_axis)
            axis_t = torch.as_tensor(axis_np, dtype=self.dtype, device=self.device)
            return (2.0 * om) * (self.circumcenters @ axis_t)

        def trisk_perp_flux(self, flux: torch.Tensor) -> torch.Tensor:
            """Apply differentiable skew-symmetric TRiSK perpendicular flux reconstruction `F_e^perp`."""
            self._check_tensor(flux, "flux")
            x, orig, ndim = _to_2d_cols(flux, self.edge_count, "flux")
            if self._trisk_nnz == 0:
                return _from_2d_cols(torch.zeros_like(x), orig, ndim)
            lf = x * self.dual_lengths.unsqueeze(-1)
            acc = _SparseCsrMMFn.apply(lf, self._trisk_csr, self._trisk_t_csr)
            out = acc * self.inv_primal_lengths.unsqueeze(-1)
            return _from_2d_cols(out, orig, ndim)

        def _prepare_trisk_state(
            self,
            h: torch.Tensor,
            u: torch.Tensor,
            topography: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[int, ...], tuple[int, ...], int]:
            self._check_tensor(h, "h")
            self._check_tensor(u, "u")
            if h.ndim not in (1, 2) or u.ndim != h.ndim:
                raise ValueError("h and u must both be 1D ([V], [E]) or 2D ([B, V], [B, E])")
            h2d, h_orig, ndim = _to_2d_cols(h, self.vertex_count, "h")
            u2d, u_orig, _ = _to_2d_cols(u, self.edge_count, "u")
            if ndim == 2 and h_orig[0] != u_orig[0]:
                raise ValueError("h and u batch dimensions must match")
            topo2d = None
            if topography is not None:
                self._check_tensor(topography, "topography")
                if topography.ndim == 1:
                    if topography.shape[0] != self.vertex_count:
                        raise ValueError(f"topography shape {tuple(topography.shape)} != ({self.vertex_count},)")
                    topo2d = topography.unsqueeze(-1)
                elif topography.ndim == 2 and ndim == 2 and topography.shape == h_orig:
                    topo2d = topography.transpose(0, 1).contiguous()
                else:
                    raise ValueError(f"topography shape {tuple(topography.shape)} incompatible with h {h_orig}")
            return h2d, u2d, topo2d, h_orig, u_orig, ndim

        def _validate_trisk_scalars(
            self,
            radius: float | None,
            omega: float,
            gravity: float,
            rotation_axis,
        ) -> tuple[float, float, float, np.ndarray]:
            r = self.complex.radius_meters if radius is None else _check_pos_float(radius, "radius")
            if not math.isfinite(r * r):
                raise ValueError("radius squared overflows float64")
            om = _check_finite_float(omega, "omega")
            g = _check_pos_float(gravity, "gravity")
            axis = _normalize_rotation_axis(rotation_axis)
            return r, om, g, axis

        def _trisk_rhs_with_work(
            self,
            h: torch.Tensor,
            u: torch.Tensor,
            *,
            radius: float | None,
            omega: float,
            gravity: float,
            topography: torch.Tensor | None,
            rotation_axis,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            r, om, g, axis_np = self._validate_trisk_scalars(radius, omega, gravity, rotation_axis)
            h2d, u2d, topo2d, h_orig, u_orig, ndim = self._prepare_trisk_state(h, u, topography)

            inv_r = 1.0 / r
            h_e = 0.5 * (h2d[self.edge_v0] + h2d[self.edge_v1])
            flux = h_e * u2d

            # Continuity: dh/dt = -(1 / R) * div_unit(F) = (1 / R) * star0^-1 d0^T (l * F).
            dh_dt = (
                inv_r
                * _D0TFn.apply(flux * self.dual_lengths.unsqueeze(-1), self._d0t_csr, self.edge_v0, self.edge_v1)
                * self.inv_star0.unsqueeze(-1)
            )

            # Cell KE & Bernoulli head.
            e_ke = 0.25 * self.edge_weight.unsqueeze(-1) * (u2d * u2d)
            ke = _AbsD0TFn.apply(e_ke, self._abs_d0t_csr, self.edge_v0, self.edge_v1) * self.inv_star0.unsqueeze(-1)
            head = g * (h2d + topo2d) + ke if topo2d is not None else g * h2d + ke

            # Relative vorticity zeta_f, dual thickness h_f via exact kite areas, PV q_f, q_e.
            du = u2d * self.primal_lengths.unsqueeze(-1)
            s = self.face_edge_signs
            circ = (
                s[:, 0:1] * du[self.face_edges[:, 0]]
                + s[:, 1:2] * du[self.face_edges[:, 1]]
                + s[:, 2:3] * du[self.face_edges[:, 2]]
            )
            zeta_f = inv_r * circ * self.star2.unsqueeze(-1)
            ka = self.kite_areas
            f_idx = self.faces
            h_f = (
                ka[:, 0:1] * h2d[f_idx[:, 0]]
                + ka[:, 1:2] * h2d[f_idx[:, 1]]
                + ka[:, 2:3] * h2d[f_idx[:, 2]]
            ) * self.star2.unsqueeze(-1)
            axis_t = torch.as_tensor(axis_np, dtype=self.dtype, device=self.device)
            f_f = ((2.0 * om) * (self.circumcenters @ axis_t)).unsqueeze(-1)
            q_f = (zeta_f + f_f) / h_f
            q_e = 0.5 * (q_f[self.edge_t_left] + q_f[self.edge_t_right])

            # Differentiable skew-symmetric PV flux term via _trisk_csr.
            if self._trisk_nnz == 0:
                pv_term = torch.zeros_like(u2d)
            else:
                l_col = self.dual_lengths.unsqueeze(-1)
                inv_d = self.inv_primal_lengths.unsqueeze(-1)
                perp_f = _SparseCsrMMFn.apply(flux * l_col, self._trisk_csr, self._trisk_t_csr) * inv_d
                perp_qf = _SparseCsrMMFn.apply((q_e * flux) * l_col, self._trisk_csr, self._trisk_t_csr) * inv_d
                pv_term = -0.5 * (q_e * perp_f + perp_qf)

            grad_head = (head[self.edge_v1] - head[self.edge_v0]) * self.inv_primal_lengths.unsqueeze(-1)
            du_dt = pv_term - inv_r * grad_head
            cor_work = (r * r) * (self.edge_weight.unsqueeze(-1) * flux * pv_term).sum(dim=0)
            return (
                _from_2d_cols(dh_dt, h_orig, ndim),
                _from_2d_cols(du_dt, u_orig, ndim),
                cor_work[0] if ndim == 1 else cor_work,
            )

        def trisk_rhs(
            self,
            h: torch.Tensor,
            u: torch.Tensor,
            *,
            radius: float | None = None,
            omega: float = 7.292e-5,
            gravity: float = 9.80616,
            topography: torch.Tensor | None = None,
            rotation_axis=(0.0, 0.0, 1.0),
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Differentiable GPU TRiSK nonlinear rotating shallow-water RHS `(dh/dt, du/dt)`."""
            dh_dt, du_dt, _ = self._trisk_rhs_with_work(
                h,
                u,
                radius=radius,
                omega=omega,
                gravity=gravity,
                topography=topography,
                rotation_axis=rotation_axis,
            )
            return dh_dt, du_dt

        def trisk_stable_dt(
            self,
            state,
            *,
            radius: float | None = None,
            gravity: float = 9.80616,
        ) -> float:
            """CFL-type step-size estimate for `trisk_step_rk4` from a state `(h, u)` (any batch shape).

            Returns `min(primal edge length) * radius / (sqrt(gravity * max(h)) + max|u|)` in seconds as
            a Python float (one host sync). Guidance, not a guarantee; use a safety factor such as 0.5.
            """
            if not isinstance(state, (tuple, list)) or len(state) != 2:
                raise ValueError("state must be a pair (h, u)")
            h, u = state
            self._prepare_trisk_state(h, u, None)
            r, _, g, _ = self._validate_trisk_scalars(radius, 0.0, gravity, (0.0, 0.0, 1.0))
            with torch.no_grad():
                if bool((h <= 0.0).any().item()):
                    raise ValueError("fluid thickness h must be strictly positive")
                speed = math.sqrt(g * float(h.max().item())) + float(u.abs().max().item())
            dt = float(np.min(self.complex.primal_lengths)) * r / speed
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError("TRiSK stable step estimate is not finite and positive")
            return dt

        def trisk_step_rk4(
            self,
            h: torch.Tensor,
            u: torch.Tensor,
            dt: float,
            *,
            radius: float | None = None,
            omega: float = 7.292e-5,
            gravity: float = 9.80616,
            topography: torch.Tensor | None = None,
            rotation_axis=(0.0, 0.0, 1.0),
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Differentiable GPU classical 4th-order Runge-Kutta TRiSK shallow-water step.

            The step size is not checked against a stability limit, and thickness positivity is not
            checked either (that would force a host sync); see `trisk_stable_dt` for an estimate.
            """
            dt_f = _check_finite_float(dt, "dt")
            if dt_f < 0.0:
                raise ValueError("dt must be nonnegative")
            self._validate_trisk_scalars(radius, omega, gravity, rotation_axis)
            self._prepare_trisk_state(h, u, topography)
            if dt_f == 0.0:
                return h.clone(), u.clone()

            kw = dict(
                radius=radius,
                omega=omega,
                gravity=gravity,
                topography=topography,
                rotation_axis=rotation_axis,
            )
            k1_h, k1_u = self.trisk_rhs(h, u, **kw)
            k2_h, k2_u = self.trisk_rhs(h + (0.5 * dt_f) * k1_h, u + (0.5 * dt_f) * k1_u, **kw)
            k3_h, k3_u = self.trisk_rhs(h + (0.5 * dt_f) * k2_h, u + (0.5 * dt_f) * k2_u, **kw)
            k4_h, k4_u = self.trisk_rhs(h + dt_f * k3_h, u + dt_f * k3_u, **kw)

            c = dt_f / 6.0
            h_next = h + c * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
            u_next = u + c * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
            return h_next, u_next

        def trisk_diagnostics(
            self,
            h: torch.Tensor,
            u: torch.Tensor,
            *,
            radius: float | None = None,
            omega: float = 7.292e-5,
            gravity: float = 9.80616,
            topography: torch.Tensor | None = None,
            rotation_axis=(0.0, 0.0, 1.0),
        ) -> dict[str, torch.Tensor]:
            """Differentiable GPU conserved-quantity diagnostics (mass, energy, enstrophy, Coriolis work, min_h)."""
            r, om, g, axis_np = self._validate_trisk_scalars(radius, omega, gravity, rotation_axis)
            h2d, u2d, topo2d, _, _, ndim = self._prepare_trisk_state(h, u, topography)
            _, _, coriolis_work = self._trisk_rhs_with_work(
                h,
                u,
                radius=r,
                omega=om,
                gravity=g,
                topography=topography,
                rotation_axis=axis_np,
            )
            r2 = r * r
            inv_r = 1.0 / r

            s0 = self.star0.unsqueeze(-1)
            mass_unit = (s0 * h2d).sum(dim=0)
            pe_density = 0.5 * g * h2d * h2d + (g * h2d * topo2d if topo2d is not None else 0.0)
            pe_unit = (s0 * pe_density).sum(dim=0)
            h_e = 0.5 * (h2d[self.edge_v0] + h2d[self.edge_v1])
            ke_unit = (0.5 * self.edge_weight.unsqueeze(-1) * h_e * u2d * u2d).sum(dim=0)

            du = u2d * self.primal_lengths.unsqueeze(-1)
            s = self.face_edge_signs
            circ = (
                s[:, 0:1] * du[self.face_edges[:, 0]]
                + s[:, 1:2] * du[self.face_edges[:, 1]]
                + s[:, 2:3] * du[self.face_edges[:, 2]]
            )
            zeta_f = inv_r * circ * self.star2.unsqueeze(-1)
            ka = self.kite_areas
            f_idx = self.faces
            h_f = (
                ka[:, 0:1] * h2d[f_idx[:, 0]]
                + ka[:, 1:2] * h2d[f_idx[:, 1]]
                + ka[:, 2:3] * h2d[f_idx[:, 2]]
            ) * self.star2.unsqueeze(-1)
            axis_t = torch.as_tensor(axis_np, dtype=self.dtype, device=self.device)
            f_f = ((2.0 * om) * (self.circumcenters @ axis_t)).unsqueeze(-1)
            q_f = (zeta_f + f_f) / h_f
            enstrophy_unit = (0.5 * self.tri_areas.unsqueeze(-1) * h_f * q_f * q_f).sum(dim=0)

            total_mass = r2 * mass_unit
            total_energy = r2 * (pe_unit + ke_unit)
            potential_enstrophy = r2 * enstrophy_unit
            min_h = h2d.min(dim=0).values
            if ndim == 1:
                return {
                    "total_mass": total_mass[0],
                    "total_energy": total_energy[0],
                    "potential_enstrophy": potential_enstrophy[0],
                    "coriolis_work": coriolis_work,
                    "min_h": min_h[0],
                }
            return {
                "total_mass": total_mass,
                "total_energy": total_energy,
                "potential_enstrophy": potential_enstrophy,
                "coriolis_work": coriolis_work,
                "min_h": min_h,
            }

        def williamson2_state(
            self,
            radius: float,
            omega: float,
            gravity: float,
            u0: float,
            h0: float,
            alpha_rad: float = 0.0,
            *,
            topography: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Construct analytical Williamson Test Case 2 state `(h, u)` directly on `(device, dtype)`."""
            r = _check_pos_float(radius, "radius")
            if not math.isfinite(r * r):
                raise ValueError("radius squared overflows float64")
            om = _check_finite_float(omega, "omega")
            g = _check_pos_float(gravity, "gravity")
            u0_f = _check_finite_float(u0, "u0")
            h0_f = _check_finite_float(h0, "h0")
            alpha_f = _check_finite_float(alpha_rad, "alpha_rad")
            if topography is not None:
                self._check_tensor(topography, "topography")
                if topography.ndim != 1 or topography.shape[0] != self.vertex_count:
                    raise ValueError(f"topography must have shape ({self.vertex_count},)")

            axis_np = _normalize_rotation_axis((-math.sin(alpha_f), 0.0, math.cos(alpha_f)))
            axis_t = torch.as_tensor(axis_np, dtype=self.dtype, device=self.device)
            coeff = (r * om * u0_f + 0.5 * u0_f * u0_f) / g
            sin_lat = self.sites @ axis_t
            h = h0_f - coeff * (sin_lat * sin_lat)
            if topography is not None:
                h = h - topography
            with torch.no_grad():
                if not bool(torch.isfinite(h).all().item()) or bool((h <= 0.0).any().item()):
                    raise ValueError("Williamson 2 thickness is nonpositive or nonfinite")
            psi = (-r * u0_f) * (self.circumcenters @ axis_t)
            u = (1.0 / r) * self.skew_grad(psi)
            return h, u

    class _DecCoupledBlock(nn.Module):
        """Coupled 0-form & 1-form DEC message-passing residual block.

        Uses resolution-normalized `grad`, `div`, `curl`, `skew_grad`,
        `hodge_laplacian_0`, and `hodge_laplacian_1` operators, with odd
        orientation-equivariant `tanh` nonlinearity on the 1-form branch.
        """

        def __init__(self, hidden_dim: int, *, mean_d: float, mean_a: float, device, dtype, gen: torch.Generator):
            super().__init__()
            self._mean_d = mean_d
            self._mean_a = mean_a
            self.lin0 = _make_linear(3 * hidden_dim, hidden_dim, bias=True, device=device, dtype=dtype, gen=gen)
            self.norm0 = nn.LayerNorm(hidden_dim, device=device, dtype=dtype)
            # Bias-free 1-form projection + odd tanh preserves edge-sign equivariance f(-u) = -f(u).
            self.lin1 = _make_linear(4 * hidden_dim, hidden_dim, bias=False, device=device, dtype=dtype, gen=gen)
            self.scale1 = nn.Parameter(torch.full((hidden_dim,), 0.25, device=device, dtype=dtype))
            self.scale0 = nn.Parameter(torch.full((hidden_dim,), 0.25, device=device, dtype=dtype))

        def forward(
            self,
            dec: TorchDecOperator,
            x0: torch.Tensor,
            x1: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # 0-form features: [x0, mean_a * Delta_0 x0, mean_d * div(x1)]
            lap0 = self._mean_a * dec.hodge_laplacian_0(x0)
            div1 = self._mean_d * dec.div(x1)
            dx0 = torch.nn.functional.gelu(self.lin0(torch.cat([x0, lap0, div1], dim=-1)))
            x0_next = self.norm0(x0 + self.scale0 * dx0)

            # 1-form features: [x1, mean_d * grad(x0), mean_a * skew_grad(curl(x1)), mean_a * D^-1 Delta_1(D x1)]
            g0 = self._mean_d * dec.grad(x0)
            curl_curl = self._mean_a * dec.skew_grad(dec.curl(x1))
            d_col = dec.primal_lengths[None, :, None]
            inv_d_col = dec.inv_primal_lengths[None, :, None]
            lap1 = self._mean_a * (dec.hodge_laplacian_1(x1 * d_col) * inv_d_col)
            dx1 = torch.tanh(self.lin1(torch.cat([x1, g0, curl_curl, lap1], dim=-1)))
            x1_next = x1 + self.scale1 * dx1
            return x0_next, x1_next

    class TorchTopologicalNeuralOperator(nn.Module):
        """Coupled 0-form & 1-form DEC Topological Neural Operator on `S^2`.

        Maps `(x0: [B, V, in_channels_0], x1: [B, E, in_channels_1])` through
        stacked mimetic DEC message-passing layers (`grad`, `div`, `curl`,
        `skew_grad`, `hodge_laplacian_0`, `hodge_laplacian_1`) with an optional
        exact differentiable `project_divergence_free` output layer.
        """

        def __init__(
            self,
            complex_obj: DecComplex,
            *,
            in_channels_0: int,
            in_channels_1: int,
            out_channels_0: int,
            out_channels_1: int,
            hidden_dim: int = 32,
            num_layers: int = 2,
            project_divergence_free: bool = False,
            proj_tol: float = 1e-10,
            proj_max_iters: int = 500,
            proj_fixed_iters: int | None = None,
            device="cuda",
            dtype=torch.float32,
            seed: int = 0,
        ):
            super().__init__()
            if not isinstance(complex_obj, DecComplex):
                raise TypeError("validated DecComplex required")
            in_channels_0 = _check_int(in_channels_0, 1, 4096, "in_channels_0")
            in_channels_1 = _check_int(in_channels_1, 1, 4096, "in_channels_1")
            out_channels_0 = _check_int(out_channels_0, 1, 4096, "out_channels_0")
            out_channels_1 = _check_int(out_channels_1, 1, 4096, "out_channels_1")
            hidden_dim = _check_int(hidden_dim, 1, 4096, "hidden_dim")
            num_layers = _check_int(num_layers, 1, 64, "num_layers")
            if not isinstance(project_divergence_free, bool):
                raise ValueError("project_divergence_free must be a bool")
            proj_tol = _check_pos_float(proj_tol, "proj_tol")
            proj_max_iters = _check_int(proj_max_iters, 1, 100_000, "proj_max_iters")
            if proj_fixed_iters is not None:
                proj_fixed_iters = _check_int(proj_fixed_iters, 1, 100_000, "proj_fixed_iters")
            if type(seed) is not int:
                raise ValueError("seed must be an int")

            dev = _resolve_device(device)
            dt = _resolve_dtype(dtype)
            _validate_device_dtype(dev, dt)

            gen = torch.Generator(device="cpu")
            try:
                gen.manual_seed(seed)
            except (OverflowError, RuntimeError) as exc:
                raise ValueError("seed out of 64-bit integer range") from exc

            self.dec = TorchDecOperator(complex_obj, device=dev, dtype=dt)
            self.in_channels_0 = in_channels_0
            self.in_channels_1 = in_channels_1
            self.out_channels_0 = out_channels_0
            self.out_channels_1 = out_channels_1
            self.hidden_dim = hidden_dim
            self.project_divergence_free_output = project_divergence_free
            self.proj_tol = proj_tol
            self.proj_max_iters = proj_max_iters
            self.proj_fixed_iters = proj_fixed_iters

            mean_d = float(np.mean(complex_obj.primal_lengths))
            mean_a = float(np.mean(complex_obj.star0))

            self.lift0 = _make_linear(in_channels_0, hidden_dim, bias=True, device=dev, dtype=dt, gen=gen)
            self.lift1 = _make_linear(in_channels_1, hidden_dim, bias=False, device=dev, dtype=dt, gen=gen)
            self.blocks = nn.ModuleList(
                [
                    _DecCoupledBlock(hidden_dim, mean_d=mean_d, mean_a=mean_a, device=dev, dtype=dt, gen=gen)
                    for _ in range(num_layers)
                ]
            )
            self.head0 = _make_linear(hidden_dim, out_channels_0, bias=True, device=dev, dtype=dt, gen=gen)
            self.head1 = _make_linear(hidden_dim, out_channels_1, bias=False, device=dev, dtype=dt, gen=gen)

        def forward(
            self,
            x0: torch.Tensor,
            x1: torch.Tensor,
            *,
            proj_fixed_iters: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if x0.ndim != 3 or x0.shape[1] != self.dec.vertex_count or x0.shape[2] != self.in_channels_0:
                raise ValueError(f"x0 must have shape [B, {self.dec.vertex_count}, {self.in_channels_0}]")
            if x1.ndim != 3 or x1.shape[1] != self.dec.edge_count or x1.shape[2] != self.in_channels_1:
                raise ValueError(f"x1 must have shape [B, {self.dec.edge_count}, {self.in_channels_1}]")
            if x0.shape[0] != x1.shape[0]:
                raise ValueError("x0 and x1 batch dimensions must match")
            self.dec._check_tensor(x0, "x0")
            self.dec._check_tensor(x1, "x1")

            h0 = self.lift0(x0)
            h1 = self.lift1(x1)
            for blk in self.blocks:
                h0, h1 = blk(self.dec, h0, h1)

            out0 = self.head0(h0)
            out1 = self.head1(h1)
            if self.project_divergence_free_output:
                fixed = self.proj_fixed_iters if proj_fixed_iters is None else proj_fixed_iters
                out1 = self.dec.project_divergence_free(
                    out1,
                    tol=self.proj_tol,
                    max_iters=self.proj_max_iters,
                    fixed_iters=fixed,
                )
            return out0, out1

    classes = {
        "TorchDecOperator": TorchDecOperator,
        "TorchTopologicalNeuralOperator": TorchTopologicalNeuralOperator,
        "_DecCoupledBlock": _DecCoupledBlock,
    }
    # Importable identity (`catalan_dggs_gpu.dec.<name>`, resolved lazily by the module `__getattr__`)
    # so that pickle, `torch.save(module)` and `copy.deepcopy` can find the classes.
    for cls_name, cls in classes.items():
        cls.__qualname__ = cls_name
    return classes


def __getattr__(name: str):
    if name in ("TorchDecOperator", "TorchTopologicalNeuralOperator", "_DecCoupledBlock"):
        if not _TORCH_CLASSES:
            _TORCH_CLASSES.update(_build_torch_classes())
        return _TORCH_CLASSES[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SCHEMA",
    "UNITS",
    "DecComplex",
    "TorchDecOperator",
    "TorchTopologicalNeuralOperator",
]
