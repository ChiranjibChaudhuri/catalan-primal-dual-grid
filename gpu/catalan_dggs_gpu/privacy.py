"""Host-only non-congruent differential privacy and spherical Geo-Indistinguishability.

Provides formally provable privacy mechanisms and exact privacy auditors built on
validated ``catalan_dggs_gpu`` host topologies (``Stencil``, ``GeometricTopology``,
``TransportTopology``) using NumPy and SciPy only (no ``tinygrad`` or ``torch`` imports).

Formal Definitions
------------------
1. **Spherical epsilon-Geo-Indistinguishability** (Andres et al., 2013):
   On the unit sphere ``(S^2, d_S)`` with great-circle geodesic distance ``d_S``, a
   randomized mechanism ``M : S^2 -> Z`` satisfies ``epsilon``-Geo-Indistinguishability
   (``epsilon`` in inverse radians; divide by sphere radius ``R`` for inverse meters/km)
   if for all ``x, x' in S^2`` and measurable ``S <= Z``:

       P[M(x) in S] <= exp(epsilon * d_S(x, x')) * P[M(x') in S].

2. **Spatial Histogram Differential Privacy** (add/remove user adjacency, sensitivity 1):
   - **Pure epsilon-DP (Laplace)**: releasing ``K`` coarse partitions with budget split
     ``sum_k epsilon_k = epsilon`` and per-cell ``Lap(1 / epsilon_k)`` satisfies exact
     ``epsilon``-DP via basic sequential composition.
   - **rho-zCDP / (epsilon, delta)-DP (Gaussian)**: releasing ``K`` coarse partitions with
     ``sum_k rho_k = rho`` and per-cell ``N(0, 1 / (2 * rho_k))`` satisfies exact
     ``rho``-zCDP and ``(rho + 2 * sqrt(rho * ln(1/delta)), delta)``-DP (Bun & Steinke,
     2016). Under equal weights across comparable coarse grids, averaging coarse sums
     across ``K`` apertures incurs zero coarse-scale variance inflation relative to a
     single grid while providing ``K`` rotated tomographic projections.

Important Privacy Caveats & Scope
---------------------------------
- **Deterministic aperture/parent switching does NOT yield DP**: Deterministic cell
  reporting has ``epsilon = inf`` across every cell boundary, and intersecting deterministic
  cells across non-congruent apertures (e.g., A3 cap A4 cap A7) *shrinks* an adversary's
  localization region rather than expanding it. Non-congruence becomes a provable advantage
  only when paired with formally calibrated randomization (``OverlappingParentGeoInd``,
  ``SphericalLaplaceVoronoi``, ``SphericalExponentialGeoInd``, ``MultiApertureHistogramDP``).
- **Repeated queries**: Single-shot Geo-Indistinguishability guarantees compose across
  repeated reports of a static user under standard sequential/zCDP composition.
- **Authalic sphere vs WGS84 ellipsoid**: ``catalan-dggs`` maps WGS84 coordinates onto the
  authalic sphere (exact area, geodesic distance discrepancy <= 0.34%). Pass
  ``wgs84_safety=True`` to apply a conservative ``1.004x`` metric margin when certifying
  strict WGS84 ellipsoidal geodesic distances.
- **Floating-point arithmetic**: Continuous IEEE-754 ``float64`` sampling does not defend
  against floating-point snapping side-channels (Mironov, 2012) without discrete rounding.
- **Unconstrained fine-grid crossover**: For aggregate histograms without a coarse-release
  policy constraint, releasing a fine partition directly enjoys parallel composition and
  wins at high per-cell counts (``M / N_fine >> sigma``). Multi-aperture coarse tomography
  dominates all single coarse grids at every budget and beats even unconstrained fine-grid
  direct DP in the low-SNR / sparse-event regime (``M / N_fine <= 0.1 * sigma``).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from scipy import sparse
    from scipy.optimize import minimize
    from scipy.spatial import SphericalVoronoi, cKDTree
    from scipy.special import logsumexp
except ImportError as exc:
    raise ImportError(
        "catalan_dggs_gpu.privacy requires scipy; install via pip install catalan-dggs-gpu[privacy]"
    ) from exc

from .geometric import AREA_TOLERANCE, GeometricTopology
from .stencil import Stencil
from .transport import TransportTopology

WGS84_AUTHALIC_DISTANCE_SAFETY = 1.004


# ---------------------------------------------------------------------------
# Validation & Spherical Geometry Primitives
# ---------------------------------------------------------------------------

def _positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return val


def _unit_vectors(values: np.ndarray, name: str, *, allow_single: bool = False) -> tuple[np.ndarray, bool]:
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain numeric values")
    arr = raw.astype(np.float64, copy=False)
    if arr.ndim == 1 and allow_single:
        if arr.shape != (3,):
            raise ValueError(f"{name} must have shape (3,) or (N, 3)")
        arr2 = arr[None, :]
        single = True
    elif arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] >= 1:
        arr2 = arr
        single = False
    else:
        raise ValueError(f"{name} must have shape (N, 3)")
    if not np.isfinite(arr2).all():
        raise ValueError(f"{name} contains non-finite values")
    norms = np.linalg.norm(arr2, axis=-1, keepdims=True)
    if np.any(norms <= 0.0) or not np.allclose(norms, 1.0, atol=1e-5, rtol=0.0):
        raise ValueError(f"{name} must be unit-length 3D vectors on S^2")
    return np.ascontiguousarray(arr2 / norms, dtype=np.float64), single


def _extract_centers(centers_or_transport: Any, name: str) -> np.ndarray:
    if isinstance(centers_or_transport, TransportTopology):
        centers_or_transport.validate_integrity()
        centers = centers_or_transport.input_centers
        # Align to output order if stencil is a subset or reordered.
        idx = centers_or_transport.stencil.indices[:, 0]
        return np.ascontiguousarray(centers[idx], dtype=np.float64)
    if hasattr(centers_or_transport, "sites"):
        arr, _ = _unit_vectors(centers_or_transport.sites, name, allow_single=False)
        return arr
    arr, _ = _unit_vectors(centers_or_transport, name, allow_single=False)
    return arr


def _rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def geodesic_elementwise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact elementwise great-circle geodesic distance (radians) on unit S^2."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    return 2.0 * np.arctan2(np.linalg.norm(xa - ya, axis=-1), np.linalg.norm(xa + ya, axis=-1))


def geodesic_distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact pairwise great-circle geodesic distance matrix ``(N, M)`` on unit S^2.

    Uses ``arccos(x . y)`` for well-separated points and refines both small angles
    and antipodal separations with the numerically stable chord formula so tiny
    and near-pi separations retain full ``float64`` precision.
    """
    xa, _ = _unit_vectors(x, "x", allow_single=True)
    ya, _ = _unit_vectors(y, "y", allow_single=True)
    dots = np.clip(xa @ ya.T, -1.0, 1.0)
    dist = np.arccos(dots)
    small = dots > 0.9999
    if np.any(small):
        ii, jj = np.where(small)
        chord = np.linalg.norm(xa[ii] - ya[jj], axis=-1)
        dist[ii, jj] = 2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0))
    anti = dots < -0.9999
    if np.any(anti):
        ii, jj = np.where(anti)
        anti_chord = np.linalg.norm(xa[ii] + ya[jj], axis=-1)
        dist[ii, jj] = math.pi - 2.0 * np.arcsin(np.clip(0.5 * anti_chord, 0.0, 1.0))
    return dist


def spherical_polygon_area(vertices: np.ndarray) -> float:
    """Exact spherical area (steradians) of a simple convex spherical polygon on S^2."""
    pts = np.asarray(vertices, dtype=np.float64)
    m = len(pts)
    if m < 3:
        return 0.0
    v0 = pts[0]
    area = 0.0
    for i in range(1, m - 1):
        a = pts[i]
        b = pts[i + 1]
        num = float(np.dot(v0, np.cross(a, b)))
        den = 1.0 + float(np.dot(v0, a)) + float(np.dot(v0, b)) + float(np.dot(a, b))
        area += 2.0 * math.atan2(num, den)
    return abs(area)


def _ensure_ccw(vertices: np.ndarray, interior_point: np.ndarray) -> np.ndarray:
    m = len(vertices)
    if m < 3:
        return vertices
    signed = 0.0
    for i in range(m):
        signed += float(np.dot(interior_point, np.cross(vertices[i], vertices[(i + 1) % m])))
    return vertices[::-1].copy() if signed < 0.0 else vertices.copy()


def voronoi_polygons_from_centers(
    site_centers: np.ndarray | TransportTopology,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Build exact CCW convex spherical Voronoi polygons from unit-sphere site centers.

    Returns ``(polygons, areas, circumradii, inradii)``.
    """
    centers = _extract_centers(site_centers, "site_centers")
    if len(centers) < 4:
        raise ValueError("at least 4 spherical sites are required for SphericalVoronoi")
    sv = SphericalVoronoi(centers)
    sv.sort_vertices_of_regions()
    areas = np.asarray(sv.calculate_areas(), dtype=np.float64)
    polys: list[np.ndarray] = []
    r_circ = np.empty(len(centers), dtype=np.float64)
    r_in = np.empty(len(centers), dtype=np.float64)
    for i, reg in enumerate(sv.regions):
        s = centers[i]
        p = _ensure_ccw(sv.vertices[np.asarray(reg, dtype=np.int64)], s)
        polys.append(p)
        dots = np.clip(p @ s, -1.0, 1.0)
        r_circ[i] = float(np.max(np.arccos(dots)))
        min_edge = math.pi
        m = len(p)
        for k in range(m):
            nrm = np.cross(p[k], p[(k + 1) % m])
            nn = float(np.linalg.norm(nrm))
            if nn > 1e-15:
                d_e = math.asin(min(1.0, abs(float(np.dot(s, nrm / nn)))))
                if d_e < min_edge:
                    min_edge = d_e
        r_in[i] = min_edge
    return polys, areas, r_circ, r_in


def clip_spherical_convex_polygons(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Exact great-circle Sutherland-Hodgman intersection of two CCW convex spherical polygons."""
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
                    inter /= np.linalg.norm(inter)
                    new_pts.append(inter)
            elif (not p_in) and q_in:
                denom = dq - dp
                if abs(denom) > 1e-15:
                    inter = q + (dq / denom) * (p - q)
                    inter /= np.linalg.norm(inter)
                    new_pts.append(inter)
                new_pts.append(q)
        if len(new_pts) < 3:
            return np.empty((0, 3), dtype=np.float64)
        output = np.asarray(new_pts, dtype=np.float64)
    return output


@dataclass(frozen=True)
class CrossApertureOverlap:
    """Validated exact spherical overlap operator mapping fine cells to coarse cells.

    ``weights`` has shape ``(N_coarse, N_fine)`` with entries
    ``W[I, j] = Area(C_I cap F_j) / Area(F_j)``, so every column sums to ``1.0``
    (conservative total-mass preservation).
    """

    overlap_areas: sparse.csr_matrix
    weights: sparse.csr_matrix
    coarse_areas: np.ndarray
    fine_areas: np.ndarray
    coarse_centers: np.ndarray
    fine_centers: np.ndarray
    max_column_closure_error: float
    max_row_area_error: float


def compute_cross_aperture_overlap(
    coarse: np.ndarray | TransportTopology | Sequence[np.ndarray],
    fine: np.ndarray | TransportTopology | Sequence[np.ndarray],
    *,
    relative_threshold: float = 1e-13,
    closure_tolerance: float = AREA_TOLERANCE,
    require_complete_coverage: bool = True,
) -> CrossApertureOverlap:
    """Compute exact conservative spherical intersection matrix between two spherical grids.

    Accepts ``TransportTopology`` objects, ``(N, 3)`` unit-sphere site arrays (from which
    exact spherical Voronoi polygons are constructed), or explicit lists of CCW convex
    spherical polygons ``[poly_0, ..., poly_{N-1}]`` where each polygon has shape ``(k, 3)``.
    """
    if type(require_complete_coverage) is not bool:
        raise ValueError("require_complete_coverage must be a bool")
    if isinstance(relative_threshold, bool) or not isinstance(relative_threshold, (int, float)) or relative_threshold < 0.0 or not math.isfinite(relative_threshold):
        raise ValueError("relative_threshold must be non-negative and finite")

    def _unpack(spec: Any, label: str) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
        if isinstance(spec, TransportTopology) or hasattr(spec, "sites") or (isinstance(spec, np.ndarray) and spec.ndim == 2):
            centers = _extract_centers(spec, label)
            polys, areas, r_circ, _ = voronoi_polygons_from_centers(centers)
            return polys, centers, areas, r_circ
        if isinstance(spec, Sequence) and len(spec) >= 1:
            polys_raw = [np.asarray(p, dtype=np.float64) for p in spec]
            centers_list = []
            areas_list = []
            radii_list = []
            polys_ccw = []
            for p in polys_raw:
                if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all():
                    raise ValueError(f"invalid polygon in {label}")
                p_u = p / np.linalg.norm(p, axis=-1, keepdims=True)
                c = p_u.mean(axis=0)
                c /= np.linalg.norm(c)
                p_ccw = _ensure_ccw(p_u, c)
                polys_ccw.append(p_ccw)
                centers_list.append(c)
                areas_list.append(spherical_polygon_area(p_ccw))
                radii_list.append(float(np.max(np.arccos(np.clip(p_ccw @ c, -1.0, 1.0)))))
            return (
                polys_ccw,
                np.asarray(centers_list, dtype=np.float64),
                np.asarray(areas_list, dtype=np.float64),
                np.asarray(radii_list, dtype=np.float64),
            )
        raise ValueError(f"unsupported grid specification for {label}")

    c_polys, c_centers, c_areas, c_radii = _unpack(coarse, "coarse")
    f_polys, f_centers, f_areas, f_radii = _unpack(fine, "fine")

    n_c, n_f = len(c_polys), len(f_polys)
    max_rc = float(np.max(c_radii))
    tree = cKDTree(c_centers)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for j in range(n_f):
        ang = min(math.pi, (float(f_radii[j]) + max_rc) * 1.05)
        chord_r = 2.0 * math.sin(0.5 * ang)
        candidates = tree.query_ball_point(f_centers[j], chord_r)
        fj = f_polys[j]
        for ci in candidates:
            dot = float(np.dot(c_centers[ci], f_centers[j]))
            dist = math.acos(max(-1.0, min(1.0, dot)))
            if dist > c_radii[ci] + f_radii[j] + 1e-9:
                continue
            inter = clip_spherical_convex_polygons(fj, c_polys[ci])
            if len(inter) >= 3:
                ov = spherical_polygon_area(inter)
                if ov > relative_threshold * f_areas[j]:
                    rows.append(ci)
                    cols.append(j)
                    vals.append(ov)

    area_mat = sparse.csr_matrix((vals, (rows, cols)), shape=(n_c, n_f), dtype=np.float64)
    weights = (area_mat @ sparse.diags(1.0 / f_areas)).tocsr()

    col_sums = np.asarray(weights.sum(axis=0)).ravel()
    col_err = float(np.max(np.abs(col_sums - 1.0)))
    row_areas = np.asarray(area_mat.sum(axis=1)).ravel()
    row_err = float(np.max(np.abs(row_areas - c_areas) / c_areas))
    if require_complete_coverage and (col_err > closure_tolerance or row_err > closure_tolerance):
        raise ValueError(
            f"cross-aperture overlap failed area closure (col_err={col_err:.3e}, row_err={row_err:.3e})"
        )
    return CrossApertureOverlap(
        overlap_areas=area_mat,
        weights=weights,
        coarse_areas=c_areas,
        fine_areas=f_areas,
        coarse_centers=c_centers,
        fine_centers=f_centers,
        max_column_closure_error=col_err,
        max_row_area_error=row_err,
    )


def geometric_topology_parent_weights(topology: GeometricTopology) -> sparse.csr_matrix:
    """Convert a validated ``GeometricTopology`` to exact column-stochastic ``W[coarse, fine]``.

    Supports both ``relation="parents"`` (``output=fine``, ``input=coarse``) and
    ``relation="children"`` (``output=coarse``, ``input=fine``, transposed automatically).
    Each column ``j`` sums to ``1.0`` (exact spherical area partition of fine cell ``j``).
    """
    if not isinstance(topology, GeometricTopology):
        raise TypeError("validated GeometricTopology required")
    if topology.relation == "parents":
        n_c = topology.input_count
        n_f = topology.output_count
        rows = topology.csr_indices.astype(np.int64)
        cols = np.repeat(np.arange(n_f, dtype=np.int64), topology.degrees)
        w = topology.overlap_areas / topology.output_areas[cols]
        return sparse.csr_matrix((w, (rows, cols)), shape=(n_c, n_f), dtype=np.float64)
    if topology.relation == "children":
        n_c = topology.output_count
        n_f = topology.input_count
        rows = np.repeat(np.arange(n_c, dtype=np.int64), topology.degrees)
        cols = topology.csr_indices.astype(np.int64)
        w = topology.overlap_areas / topology.input_areas[cols]
        mat = sparse.csr_matrix((w, (rows, cols)), shape=(n_c, n_f), dtype=np.float64)
        col_sums = np.asarray(mat.sum(axis=0)).ravel()
        if np.any(np.abs(col_sums - 1.0) > AREA_TOLERANCE):
            raise ValueError("children GeometricTopology does not completely cover all fine cells")
        return mat
    raise ValueError(f"unsupported GeometricTopology relation: {topology.relation}")


def graph_laplacian_from_stencil(stencil: Stencil) -> sparse.csr_matrix:
    """Construct the symmetric combinatorial graph Laplacian ``L = D - A`` from a ``Stencil``."""
    if not isinstance(stencil, Stencil):
        raise TypeError("validated Stencil required")
    if stencil.input_count != stencil.output_count or stencil.input_ranks != stencil.output_ranks:
        raise ValueError("graph Laplacian requires a closed full-level Stencil (input_ranks == output_ranks)")
    n = stencil.output_count
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i in range(n):
        deg = int(stencil.degrees[i])
        rows.append(i)
        cols.append(i)
        vals.append(float(deg))
        for k in range(1, deg + 1):
            rows.append(i)
            cols.append(int(stencil.indices[i, k]))
            vals.append(-1.0)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


# ---------------------------------------------------------------------------
# Exact Finite-Pair Geo-Indistinguishability Auditor
# ---------------------------------------------------------------------------

def audit_geo_indistinguishability(
    transition_matrix: np.ndarray | None,
    pairwise_distances: np.ndarray,
    *,
    target_epsilon: float | None = None,
    row_tol: float = 1e-8,
    log_P: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact exhaustive finite-pair auditor for metric Geo-Indistinguishability.

    Computes

        emp_eps = max_{x != x', z} log(P(z | x) / P(z | x')) / d(x, x')

    across ALL ordered input pairs ``(x, x')`` and ALL outputs ``z`` without approximation.
    Zero-probability support mismatches (``P(z|x) > 0`` and ``P(z|x') == 0``) are reported
    strictly as ``empirical_epsilon = inf`` (never masked by log floors). Pass ``log_P``
    to audit directly in log-space without ``float64`` exponential underflow.
    """
    D = np.asarray(pairwise_distances, dtype=np.float64)
    if log_P is not None:
        L = np.asarray(log_P, dtype=np.float64)
        if L.ndim != 2 or L.shape[0] < 2 or L.shape[1] < 1:
            raise ValueError("log_P must be 2D with shape (N_in >= 2, N_out >= 1)")
        n_in, n_out = L.shape
        if np.any(np.isnan(L)) or np.any(L > 1e-12):
            raise ValueError("log_P must contain log-probabilities in [-inf, 0]")
        log_row_sums = logsumexp(L, axis=1)
        if not np.isfinite(log_row_sums).all() or not np.allclose(np.exp(log_row_sums), 1.0, atol=row_tol, rtol=0.0):
            raise ValueError("each row of exp(log_P) must sum to 1")
        pos = np.isfinite(L)
    else:
        if transition_matrix is None:
            raise ValueError("either transition_matrix or log_P must be provided")
        P = np.asarray(transition_matrix, dtype=np.float64)
        if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 1:
            raise ValueError("transition_matrix must be 2D with shape (N_in >= 2, N_out >= 1)")
        n_in, n_out = P.shape
        if not np.isfinite(P).all() or np.any(P < 0.0):
            raise ValueError("transition_matrix must contain finite non-negative probabilities")
        if not np.allclose(P.sum(axis=1), 1.0, atol=row_tol, rtol=0.0):
            raise ValueError("each row of transition_matrix must sum to 1")
        pos = P > 0.0

    if D.shape != (n_in, n_in):
        raise ValueError(f"pairwise_distances must have shape ({n_in}, {n_in})")
    if not np.isfinite(D).all() or np.any(D < 0.0):
        raise ValueError("pairwise_distances must be finite and non-negative")
    if not np.allclose(np.diag(D), 0.0, atol=1e-14, rtol=0.0):
        raise ValueError("pairwise_distances diagonal must be zero")
    off_diag_mask = ~np.eye(n_in, dtype=bool)
    if np.any(D[off_diag_mask] <= 0.0):
        raise ValueError("off-diagonal pairwise_distances must be strictly positive")
    if target_epsilon is not None:
        target_epsilon = _positive_finite(target_epsilon, "target_epsilon")

    # Exact support-mismatch check: any output z that is positive for some x and 0 for some x'
    col_any = np.any(pos, axis=0)
    col_all = np.all(pos, axis=0)
    mismatch_cols = np.flatnonzero(col_any & ~col_all)
    if len(mismatch_cols) > 0:
        z_bad = int(mismatch_cols[0])
        x_pos = int(np.flatnonzero(pos[:, z_bad])[0])
        x_zero = int(np.flatnonzero(~pos[:, z_bad])[0])
        return {
            "empirical_epsilon": math.inf,
            "worst_pair": (x_pos, x_zero),
            "worst_output": z_bad,
            "worst_distance": float(D[x_pos, x_zero]),
            "worst_log_ratio": math.inf,
            "has_support_mismatch": True,
            "target_epsilon": target_epsilon,
            "passes": False,
        }

    # Restrict strictly to columns with positive support everywhere (all-zero columns give 0/0 -> no leakage)
    active_cols = np.flatnonzero(col_all)
    if len(active_cols) == 0:
        raise ValueError("transition_matrix has no positive probability entries")
    logP = L[:, active_cols] if log_P is not None else np.log(P[:, active_cols])

    worst_eps = -math.inf
    worst_pair = (0, 1)
    worst_out = int(active_cols[0])
    worst_dist = float(D[0, 1])
    worst_llr = 0.0

    # Memory-light exact sweep: O(N_in * N_out) temporary per row -> ~7 MB for 1922 x 482.
    for i in range(n_in):
        diff = logP[i : i + 1, :] - logP  # (N_in, N_active)
        z_best_for_j = np.argmax(diff, axis=1)
        llr_for_j = diff[np.arange(n_in), z_best_for_j]
        d_row = D[i].copy()
        d_row[i] = 1.0
        ratios = llr_for_j / d_row
        ratios[i] = -math.inf
        j_star = int(np.argmax(ratios))
        val = float(ratios[j_star])
        if val > worst_eps:
            worst_eps = val
            worst_pair = (i, j_star)
            worst_out = int(active_cols[int(z_best_for_j[j_star])])
            worst_dist = float(D[i, j_star])
            worst_llr = float(llr_for_j[j_star])

    passes = (worst_eps <= target_epsilon + 1e-10) if target_epsilon is not None else math.isfinite(worst_eps)
    return {
        "empirical_epsilon": worst_eps,
        "worst_pair": worst_pair,
        "worst_output": worst_out,
        "worst_distance": worst_dist,
        "worst_log_ratio": worst_llr,
        "has_support_mismatch": False,
        "target_epsilon": target_epsilon,
        "passes": bool(passes),
    }


# ---------------------------------------------------------------------------
# Mechanism 1a: Exact Zero-Loss Continuous Spherical Laplace + Voronoi Snap
# ---------------------------------------------------------------------------

class SphericalLaplaceVoronoi:
    """Zero-loss continuous ``epsilon``-Geo-Indistinguishability on ``S^2`` + Voronoi quantization.

    Samples a noisy unit vector ``y in S^2`` from the rotationally invariant Spherical Laplace
    density

        p(y | x) = ((1 + eps^2) / (2 * pi * (1 + exp(-eps * pi)))) * exp(-eps * d_S(x, y)),

    whose normalizing constant is strictly independent of ``x`` (zero factor-of-2 loss, zero
    discretization drift). Snapping ``y`` to the nearest Voronoi site preserves exact
    ``epsilon``-Geo-Indistinguishability by the Post-Processing Theorem while inheriting the
    hexagonal Gersho quantization advantage on ``catalan-dggs``.
    """

    def __init__(
        self,
        epsilon: float,
        site_centers: np.ndarray | TransportTopology | None = None,
        *,
        wgs84_safety: bool = False,
    ) -> None:
        self.epsilon = _positive_finite(epsilon, "epsilon")
        if type(wgs84_safety) is not bool:
            raise ValueError("wgs84_safety must be a bool")
        self.wgs84_safety = wgs84_safety
        self.effective_epsilon = (
            self.epsilon / WGS84_AUTHALIC_DISTANCE_SAFETY if self.wgs84_safety else self.epsilon
        )
        self.site_centers: np.ndarray | None = None
        self._tree: cKDTree | None = None
        if site_centers is not None:
            self.site_centers = _extract_centers(site_centers, "site_centers")
            self._tree = cKDTree(self.site_centers)

    @staticmethod
    def cdf(theta: np.ndarray | float, epsilon: float) -> np.ndarray:
        """Exact marginal polar-angle CDF ``F(theta)`` on ``[0, pi]``."""
        eps = _positive_finite(epsilon, "epsilon")
        raw_th = np.asarray(theta)
        if raw_th.dtype.kind not in "fiu":
            raise ValueError("theta must be numeric and lie in [0, pi]")
        th = raw_th.astype(np.float64, copy=False)
        if not np.isfinite(th).all() or np.any(th < 0.0) or np.any(th > math.pi + 1e-12):
            raise ValueError("theta must be finite and lie in [0, pi]")
        th_c = np.clip(th, 0.0, math.pi)
        if eps > 1e8:
            # Exact Gamma(2, rate=eps) planar limit (relative error O(1/eps^2) < 1e-16);
            # guard th_c >= 750/eps before multiplying to prevent 0 * inf = NaN.
            cutoff = 750.0 / eps
            in_range = th_c < cutoff
            safe_th = np.where(in_range, th_c, 0.0)
            z = eps * safe_th
            out = np.where(in_range, 1.0 - np.exp(-z) * (1.0 + z), 1.0)
            return np.clip(out, 0.0, 1.0)
        denom = 1.0 + math.exp(-eps * math.pi)
        with np.errstate(over="ignore", under="ignore"):
            z = eps * th_c
            in_range = z < 750.0
            safe_z = np.where(in_range, z, 0.0)
            tail = np.where(in_range, np.exp(-safe_z) * (np.cos(th_c) + eps * np.sin(th_c)), 0.0)
        return np.clip((1.0 - tail) / denom, 0.0, 1.0)

    @staticmethod
    def expected_angular_error(epsilon: float) -> float:
        """Exact analytical mean geodesic perturbation angle ``E[d_S(x, y)]`` (radians)."""
        eps = _positive_finite(epsilon, "epsilon")
        if eps > 1e150:
            return 2.0 / eps
        # Integral_0^pi theta * exp(-eps*theta) * sin(theta) dtheta / ((1+exp(-eps*pi))/(1+eps^2))
        e_pi = math.exp(-eps * math.pi)
        denom = (1.0 + eps * eps) * (1.0 + e_pi)
        # Exact antiderivative of theta * e^{-eps*theta} * sin(theta):
        # Evaluated at [0, pi] yields:
        #   [2*eps*(1 + e^{-eps*pi}) + pi*(1 + eps^2)*e^{-eps*pi}] / (1 + eps^2)^2
        # Divided by normalizing integral (1 + e^{-eps*pi}) / (1 + eps^2):
        return (2.0 * eps * (1.0 + e_pi) + math.pi * (1.0 + eps * eps) * e_pi) / denom

    @staticmethod
    def sample_points(
        x: np.ndarray,
        epsilon: float,
        rng: np.random.Generator | int | None = None,
    ) -> np.ndarray:
        """Sample exact Spherical Laplace perturbations on unit ``S^2``.

        Parameters
        ----------
        x : array-like of shape ``(3,)`` or ``(M, 3)``
            Unit vectors on ``S^2``.
        epsilon : float
            Geo-Indistinguishability budget in inverse radians.
        rng : numpy.random.Generator, int, or None
            Random number generator or seed.
        """
        eps = _positive_finite(epsilon, "epsilon")
        pts, single = _unit_vectors(x, "x", allow_single=True)
        gen = _rng(rng)
        n = len(pts)

        if eps > 1e8:
            # Exact Gamma(shape=2, rate=eps) planar limit avoids float64 quantization
            # and exp(-eps * mid) * (eps * sin(mid)) = 0 * inf = NaN at huge epsilon.
            theta = np.minimum(gen.gamma(2.0, 1.0, size=n) / eps, math.pi)
        else:
            u = gen.uniform(0.0, 1.0, size=n)
            denom = 1.0 + math.exp(-eps * math.pi)
            target = u * denom
            lo = np.zeros(n, dtype=np.float64)
            hi = np.full(n, min(math.pi, 60.0 / eps), dtype=np.float64)
            # 54 bisection steps on [0, min(pi, 60/eps)] -> full float64 precision.
            for _ in range(54):
                mid = 0.5 * (lo + hi)
                z = eps * mid
                val = 1.0 - np.exp(-z) * (np.cos(mid) + eps * np.sin(mid))
                hi = np.where(val >= target, mid, hi)
                lo = np.where(val < target, mid, lo)
            theta = 0.5 * (lo + hi)

        # Uniform random unit tangent direction at each x (reject zero projections cleanly).
        tdir = gen.normal(size=(n, 3))
        tdir -= np.sum(tdir * pts, axis=1, keepdims=True) * pts
        tnorm = np.linalg.norm(tdir, axis=1, keepdims=True)
        bad = tnorm[:, 0] < 1e-12
        while np.any(bad):
            nb = int(np.sum(bad))
            fresh = gen.normal(size=(nb, 3))
            fresh -= np.sum(fresh * pts[bad], axis=1, keepdims=True) * pts[bad]
            tdir[bad] = fresh
            tnorm = np.linalg.norm(tdir, axis=1, keepdims=True)
            bad = tnorm[:, 0] < 1e-12
        tdir /= tnorm

        y = np.cos(theta)[:, None] * pts + np.sin(theta)[:, None] * tdir
        y /= np.linalg.norm(y, axis=-1, keepdims=True)
        return y[0] if single else y

    @staticmethod
    def perturb_indices(
        x: np.ndarray,
        site_centers: np.ndarray | TransportTopology,
        epsilon: float,
        rng: np.random.Generator | int | None = None,
    ) -> np.ndarray | int:
        """Perturb points on ``S^2`` via Spherical Laplace and snap to nearest Voronoi site."""
        centers = _extract_centers(site_centers, "site_centers")
        pts, single = _unit_vectors(x, "x", allow_single=True)
        y = SphericalLaplaceVoronoi.sample_points(pts, epsilon, rng=rng)
        tree = cKDTree(centers)
        _, idx = tree.query(y, k=1)
        idx_arr = np.asarray(idx, dtype=np.int64)
        return int(idx_arr[0]) if single else idx_arr

    def sample(self, x: np.ndarray, rng: np.random.Generator | int | None = None) -> np.ndarray:
        """Instance convenience wrapper for ``sample_points`` using ``self.effective_epsilon``."""
        return self.sample_points(x, self.effective_epsilon, rng=rng)

    def perturb(self, x: np.ndarray, rng: np.random.Generator | int | None = None) -> np.ndarray | int:
        """Instance convenience wrapper snapping noisy points to ``self.site_centers``."""
        if self._tree is None:
            raise ValueError("site_centers must be supplied at construction to use perturb()")
        pts, single = _unit_vectors(x, "x", allow_single=True)
        y = self.sample_points(pts, self.effective_epsilon, rng=rng)
        _, idx = self._tree.query(y, k=1)
        idx_arr = np.asarray(idx, dtype=np.int64)
        return int(idx_arr[0]) if single else idx_arr


# ---------------------------------------------------------------------------
# Mechanism 1b: Certified Site-Exponential Spherical Geo-Indistinguishability
# ---------------------------------------------------------------------------

class _ProbeDriftEvaluator:
    """Precomputed probe geometry for fast exact BLAS evaluation of ``||grad log Z(x)||``."""

    def __init__(self, site_centers: np.ndarray, cell_areas: np.ndarray, probe_pts: np.ndarray) -> None:
        self.site_centers = site_centers
        self.probe_pts = probe_pts
        self.D = geodesic_distances(probe_pts, site_centers)
        self.log_areas = np.log(cell_areas)[None, :]
        sin_d = np.sin(self.D)
        self.safe = sin_d > 1e-11
        self.inv_sin_d = np.where(self.safe, 1.0 / np.where(self.safe, sin_d, 1.0), 0.0)
        self.has_coinc = np.any(~self.safe, axis=1)

    def max_grad_norm(self, alpha: float) -> float:
        log_w = self.log_areas - alpha * self.D
        m = np.max(log_w, axis=1, keepdims=True)
        w = np.exp(log_w - m)
        P = w / np.sum(w, axis=1, keepdims=True)
        v = (P * self.inv_sin_d) @ self.site_centers
        proj = v - np.sum(v * self.probe_pts, axis=1, keepdims=True) * self.probe_pts
        gn = alpha * np.linalg.norm(proj, axis=1)
        if np.any(self.has_coinc):
            sum_p_coinc = np.sum(np.where(~self.safe, P, 0.0), axis=1)
            gn = np.where(self.has_coinc, gn + alpha * sum_p_coinc, gn)
        return float(np.max(gn))


def _build_critical_probes(
    site_centers: np.ndarray,
    polys: list[np.ndarray] | None,
    n_random_probes: int,
    gen: np.random.Generator,
) -> np.ndarray:
    probes = [site_centers.copy()]
    if polys is not None:
        verts = np.vstack(polys)
        mids = np.vstack([
            (p + np.roll(p, -1, axis=0)) / np.linalg.norm(p + np.roll(p, -1, axis=0), axis=-1, keepdims=True)
            for p in polys
        ])
        _, uv = np.unique(np.round(verts, 5), axis=0, return_index=True)
        _, um = np.unique(np.round(mids, 5), axis=0, return_index=True)
        v_u, m_u = verts[uv], mids[um]
        if len(v_u) > 1000:
            v_u = v_u[gen.choice(len(v_u), 1000, replace=False)]
        if len(m_u) > 1000:
            m_u = m_u[gen.choice(len(m_u), 1000, replace=False)]
        probes.extend([v_u, m_u])

    # Near-site ring at 1e-4 rad to capture conical site cusps of exp(-alpha * d(x, s_j)).
    tdir = gen.normal(size=(len(site_centers), 3))
    tdir -= np.sum(tdir * site_centers, axis=1, keepdims=True) * site_centers
    tnorm = np.linalg.norm(tdir, axis=1, keepdims=True)
    bad = tnorm[:, 0] < 1e-12
    while np.any(bad):
        nb = int(np.sum(bad))
        fresh = gen.normal(size=(nb, 3))
        fresh -= np.sum(fresh * site_centers[bad], axis=1, keepdims=True) * site_centers[bad]
        tdir[bad] = fresh
        tnorm = np.linalg.norm(tdir, axis=1, keepdims=True)
        bad = tnorm[:, 0] < 1e-12
    tdir /= tnorm
    near_sites = site_centers + 1e-4 * tdir
    near_sites /= np.linalg.norm(near_sites, axis=1, keepdims=True)
    probes.append(near_sites)

    if n_random_probes > 0:
        rand_pts = gen.normal(size=(n_random_probes, 3))
        rnorm = np.linalg.norm(rand_pts, axis=1, keepdims=True)
        bad_r = rnorm[:, 0] < 1e-12
        while np.any(bad_r):
            rand_pts[bad_r] = gen.normal(size=(int(np.sum(bad_r)), 3))
            rnorm = np.linalg.norm(rand_pts, axis=1, keepdims=True)
            bad_r = rnorm[:, 0] < 1e-12
        rand_pts /= rnorm
        probes.append(rand_pts)
    return np.vstack(probes)


class SphericalExponentialGeoInd:
    """Area-weighted site-exponential ``epsilon``-Geo-Indistinguishability on ``S^2``.

    Defines

        P_alpha(z | x) = a_z * exp(-alpha * d_S(x, s_z)) / Z_alpha(x).

    Two calibration modes are supported:
      - ``strict=False`` (default): probe-based calibration bisecting ``alpha in [eps/2, eps]``
        so that ``alpha + gamma_disc(alpha) <= safety * eps`` across critical spherical probes
        (sites, Voronoi vertices, edge midpoints, near-site cusps, and random probes). This
        recovers up to ``alpha ~ 0.95 * eps`` on near-uniform ``catalan-dggs`` grids; use
        ``audit()`` for exact exhaustive finite-site verification.
      - ``strict=True``: sets the unconditional analytical bound ``alpha = eps / 2``, which
        guarantees exact ``eps``-Geo-Indistinguishability for ALL continuous ``x, x' in S^2``
        by the triangle inequality without relying on finite probe coverage.
    """

    def __init__(
        self,
        site_centers: np.ndarray | TransportTopology,
        cell_areas: np.ndarray | None = None,
        *,
        epsilon: float,
        safety: float = 0.995,
        n_random_probes: int = 1500,
        rng: np.random.Generator | int | None = 0,
        wgs84_safety: bool = False,
        strict: bool = False,
    ) -> None:
        self.site_centers = _extract_centers(site_centers, "site_centers")
        self.n_cells = len(self.site_centers)
        self.epsilon = _positive_finite(epsilon, "epsilon")
        if type(wgs84_safety) is not bool:
            raise ValueError("wgs84_safety must be a bool")
        if type(strict) is not bool:
            raise ValueError("strict must be a bool")
        if (
            isinstance(n_random_probes, (bool, np.bool_))
            or not isinstance(n_random_probes, (int, np.integer))
            or int(n_random_probes) < 0
        ):
            raise ValueError("n_random_probes must be a non-negative integer")
        self.wgs84_safety = wgs84_safety
        self.strict = strict
        self.effective_epsilon = (
            self.epsilon / WGS84_AUTHALIC_DISTANCE_SAFETY if self.wgs84_safety else self.epsilon
        )
        if isinstance(safety, bool) or not isinstance(safety, (int, float)) or not math.isfinite(safety) or not (0.5 < float(safety) <= 1.0):
            raise ValueError("safety must lie in (0.5, 1.0]")
        self.safety = float(safety)

        polys: list[np.ndarray] | None = None
        if cell_areas is None:
            polys, areas, _, _ = voronoi_polygons_from_centers(self.site_centers)
            self.cell_areas = areas
        else:
            areas = np.asarray(cell_areas, dtype=np.float64)
            if areas.shape != (self.n_cells,) or not np.isfinite(areas).all() or np.any(areas <= 0.0):
                raise ValueError("cell_areas must be a 1D array of positive finite steradians")
            self.cell_areas = areas.copy()
            if not self.strict and self.n_cells >= 4:
                polys, _, _, _ = voronoi_polygons_from_centers(self.site_centers)

        self.site_centers.setflags(write=False)
        self.cell_areas.setflags(write=False)
        self._log_areas = np.log(self.cell_areas)

        if self.strict:
            self.alpha = float(0.5 * self.effective_epsilon)
            self.gamma_disc = float(0.5 * self.effective_epsilon)
            self.certified_epsilon = float(self.effective_epsilon)
            return

        gen = _rng(rng)
        probe_pts = _build_critical_probes(self.site_centers, polys, int(n_random_probes), gen)
        evaluator = _ProbeDriftEvaluator(self.site_centers, self.cell_areas, probe_pts)

        # Bisect alpha in [eps/2, eps] for alpha + gamma_disc(alpha) <= safety * eps.
        lo = 0.5 * self.effective_epsilon
        hi = self.effective_epsilon
        target = self.safety * self.effective_epsilon
        best_a, best_g = lo, evaluator.max_grad_norm(lo)
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            g = evaluator.max_grad_norm(mid)
            if mid + g <= target:
                best_a, best_g = mid, g
                lo = mid
            else:
                hi = mid

        self.alpha = float(best_a)
        self.gamma_disc = float(best_g)
        self.certified_epsilon = float(best_a + best_g)

    def log_probabilities(self, x: np.ndarray) -> np.ndarray:
        """Exact log output probabilities ``log P(z | x)`` in log-space (underflow-free)."""
        pts, single = _unit_vectors(x, "x", allow_single=True)
        D = geodesic_distances(pts, self.site_centers)
        lw = self._log_areas[None, :] - self.alpha * D
        log_P = lw - logsumexp(lw, axis=1, keepdims=True)
        return log_P[0] if single else log_P

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        """Exact output probabilities ``P(z | x)`` for unit vectors ``x`` on ``S^2``."""
        log_P = self.log_probabilities(x)
        P = np.exp(log_P)
        if P.ndim == 1:
            P /= float(np.sum(P))
        else:
            P /= np.sum(P, axis=1, keepdims=True)
        return P

    def log_transition_matrix(self) -> np.ndarray:
        """Exact ``(N, N)`` discrete cell-center log-transition matrix ``log P(z | s_i)``."""
        return self.log_probabilities(self.site_centers)

    def transition_matrix(self) -> np.ndarray:
        """Exact ``(N, N)`` discrete cell-center transition matrix ``P(z | s_i)``."""
        return self.probabilities(self.site_centers)

    def _draw_from_probs(self, P: np.ndarray, gen: np.random.Generator) -> np.ndarray:
        cdf = np.cumsum(P, axis=1)
        cdf[:, -1] = 1.0
        u = gen.uniform(0.0, 1.0, size=(len(P), 1))
        return np.argmax(u < cdf, axis=1).astype(np.int64)

    def sample_indices(
        self,
        indices: np.ndarray | int,
        rng: np.random.Generator | int | None = None,
    ) -> np.ndarray | int:
        """Unambiguously sample noisy output cell index(es) from integer site index(es)."""
        gen = _rng(rng)
        if isinstance(indices, bool):
            raise ValueError("bool is not a valid cell index")
        if isinstance(indices, (int, np.integer)):
            idx_i = int(indices)
            if not 0 <= idx_i < self.n_cells:
                raise ValueError("cell index out of bounds")
            P = self.probabilities(self.site_centers[idx_i : idx_i + 1])
            return int(self._draw_from_probs(P, gen)[0])
        arr = np.asarray(indices)
        if arr.dtype == np.bool_ or arr.dtype.kind not in "iu" or arr.ndim != 1:
            raise ValueError("indices must be a 1D integer array")
        idx_arr = arr.astype(np.int64, copy=False)
        if np.any(idx_arr < 0) or np.any(idx_arr >= self.n_cells):
            raise ValueError("cell indices out of bounds")
        if len(idx_arr) == 0:
            return np.empty(0, dtype=np.int64)
        P = self.probabilities(self.site_centers[idx_arr])
        return self._draw_from_probs(P, gen)

    def sample(
        self,
        x: np.ndarray | int,
        rng: np.random.Generator | int | None = None,
    ) -> np.ndarray | int:
        """Sample noisy output cell index(es) for continuous unit vector(s) or cell index(es).

        Note: integer coordinate-axis unit vectors such as ``[1, 0, 0]`` are interpreted as
        unit vectors on ``S^2``; use ``sample_indices()`` to pass arbitrary integer index lists
        unambiguously.
        """
        gen = _rng(rng)
        if isinstance(x, bool):
            raise ValueError("bool is not a valid cell index or unit vector")
        if isinstance(x, (int, np.integer)):
            return self.sample_indices(int(x), rng=gen)
        arr = np.asarray(x)
        if arr.dtype == np.bool_:
            raise ValueError("boolean array is not valid input to sample()")
        if arr.ndim == 1 and np.issubdtype(arr.dtype, np.integer):
            is_axis_unit = arr.shape == (3,) and int(np.sum(arr.astype(np.int64) ** 2)) == 1
            if not is_axis_unit:
                return self.sample_indices(arr, rng=gen)
        pts, single = _unit_vectors(arr, "x", allow_single=True)
        P = self.probabilities(pts)
        out = self._draw_from_probs(P, gen)
        return int(out[0]) if single else out

    def audit(self) -> dict[str, Any]:
        """Run exact exhaustive all-pairs finite audit in log-space on ``self.log_transition_matrix()``."""
        D = geodesic_distances(self.site_centers, self.site_centers)
        return audit_geo_indistinguishability(
            None, D, log_P=self.log_transition_matrix(), target_epsilon=self.effective_epsilon
        )


# ---------------------------------------------------------------------------
# Mechanism 1c: Certified Overlapping-Parent Exponential Mechanism (OP-Exp)
# ---------------------------------------------------------------------------

class OverlappingParentGeoInd:
    """Certified fine-to-coarse ``epsilon``-Geo-Indistinguishability via non-congruent parent overlap.

    Given a fine-to-coarse conservative overlap matrix ``W[I', j]`` (from a validated
    ``GeometricTopology``), reports coarse cell ``I`` from fine cell ``j`` with probability

        P_OP(I | j) = sum_{I'} W[I', j] * Q_alpha(I | I'),

    where ``Q_alpha(I | I') proportional to a_I * exp(-alpha * d_S(s_{I'}, s_I))``.
    On congruent quadtrees (``W[I', j] in {0, 1}``), adjacent fine cells across a coarse
    boundary suffer a ``>= 2x`` privacy cliff; on non-congruent ``catalan-dggs`` (A4/A3/A7),
    boundary-straddling fine cells smoothly mix across 2--4 parents, slashing the cliff and
    allowing a substantially higher ``alpha`` (lower geodesic error) at the same certified
    fine-scale ``epsilon``.
    """

    def __init__(
        self,
        topology: GeometricTopology | CrossApertureOverlap | sparse.spmatrix | np.ndarray,
        fine_centers: np.ndarray | TransportTopology,
        coarse_centers: np.ndarray | TransportTopology,
        *,
        epsilon: float,
        coarse_areas: np.ndarray | None = None,
        safety: float = 0.998,
        wgs84_safety: bool = False,
    ) -> None:
        self.fine_centers = _extract_centers(fine_centers, "fine_centers")
        self.coarse_centers = _extract_centers(coarse_centers, "coarse_centers")
        self.n_fine = len(self.fine_centers)
        self.n_coarse = len(self.coarse_centers)
        self.epsilon = _positive_finite(epsilon, "epsilon")
        if type(wgs84_safety) is not bool:
            raise ValueError("wgs84_safety must be a bool")
        self.wgs84_safety = wgs84_safety
        self.effective_epsilon = (
            self.epsilon / WGS84_AUTHALIC_DISTANCE_SAFETY if self.wgs84_safety else self.epsilon
        )
        if isinstance(safety, bool) or not isinstance(safety, (int, float)) or not math.isfinite(safety) or not (0.5 < float(safety) <= 1.0):
            raise ValueError("safety must lie in (0.5, 1.0]")
        self.safety = float(safety)

        if isinstance(topology, GeometricTopology):
            self.parent_weights = geometric_topology_parent_weights(topology)
            if coarse_areas is None:
                coarse_areas = (
                    topology.input_areas if topology.relation == "parents" else topology.output_areas
                )
        elif isinstance(topology, CrossApertureOverlap):
            self.parent_weights = topology.weights.tocsr()
            if coarse_areas is None:
                coarse_areas = topology.coarse_areas
        else:
            mat = sparse.csr_matrix(topology, dtype=np.float64)
            self.parent_weights = mat

        if self.parent_weights.shape != (self.n_coarse, self.n_fine):
            raise ValueError(
                f"overlap weight shape {self.parent_weights.shape} != ({self.n_coarse}, {self.n_fine})"
            )
        if (
            self.parent_weights.nnz == 0
            or not np.isfinite(self.parent_weights.data).all()
            or np.any(self.parent_weights.data < -1e-12)
        ):
            raise ValueError("parent_weights must be finite and non-negative")
        col_sums = np.asarray(self.parent_weights.sum(axis=0)).ravel()
        if not np.allclose(col_sums, 1.0, atol=1e-6, rtol=0.0):
            raise ValueError("each column of parent_weights must sum to 1")

        if coarse_areas is None:
            _, c_areas, _, _ = voronoi_polygons_from_centers(self.coarse_centers)
            self.coarse_areas = c_areas
        else:
            c_areas = np.asarray(coarse_areas, dtype=np.float64)
            if c_areas.shape != (self.n_coarse,) or not np.isfinite(c_areas).all() or np.any(c_areas <= 0.0):
                raise ValueError("coarse_areas must be positive finite steradians")
            self.coarse_areas = c_areas.copy()

        self.fine_centers.setflags(write=False)
        self.coarse_centers.setflags(write=False)
        self.coarse_areas.setflags(write=False)

        W_T = self.parent_weights.T.tocsr()  # (N_fine, N_coarse), row-stochastic
        W_T.data = np.maximum(W_T.data, 0.0)
        W_T.eliminate_zeros()
        row_nnz = np.diff(W_T.indptr)
        if np.any(row_nnz <= 0):
            raise ValueError("each fine cell must have positive overlap with at least one coarse cell")
        max_deg = int(np.max(row_nnz))
        parent_idx = np.zeros((self.n_fine, max_deg), dtype=np.int64)
        log_parent_w = np.full((self.n_fine, max_deg), -math.inf, dtype=np.float64)
        for j in range(self.n_fine):
            a, b = int(W_T.indptr[j]), int(W_T.indptr[j + 1])
            d = b - a
            w_row = W_T.data[a:b]
            w_row = w_row / float(np.sum(w_row))
            parent_idx[j, :d] = W_T.indices[a:b]
            log_parent_w[j, :d] = np.log(w_row)

        D_coarse = geodesic_distances(self.coarse_centers, self.coarse_centers)
        D_fine = geodesic_distances(self.fine_centers, self.fine_centers)
        log_coarse_areas = np.log(self.coarse_areas)[None, :]

        def _build_log_transition(alpha: float) -> np.ndarray:
            lw = log_coarse_areas - alpha * D_coarse
            log_Q = lw - logsumexp(lw, axis=1, keepdims=True)
            if max_deg == 1:
                log_P = log_Q[parent_idx[:, 0]].copy()
            else:
                log_P = np.empty((self.n_fine, self.n_coarse), dtype=np.float64)
                chunk = max(1, 2_000_000 // max(1, max_deg * self.n_coarse))
                for start in range(0, self.n_fine, chunk):
                    end = min(self.n_fine, start + chunk)
                    terms = log_parent_w[start:end, :, None] + log_Q[parent_idx[start:end]]
                    log_P[start:end] = logsumexp(terms, axis=1)
            log_P -= logsumexp(log_P, axis=1, keepdims=True)
            return log_P

        # Precompute local neighbor pairs (radius 1.45 * h_coarse) for fast bisection.
        h_coarse = math.sqrt(4.0 * math.pi / self.n_coarse)
        cal_i, cal_j = np.where((D_fine > 0.0) & (D_fine <= 1.45 * h_coarse))
        if len(cal_i) == 0:
            cal_i, cal_j = np.where(D_fine > 0.0)
        cal_d = D_fine[cal_i, cal_j]

        def _local_worst(alpha: float) -> float:
            logP = _build_log_transition(alpha)
            if not np.isfinite(logP).all():
                return math.inf
            worst = 0.0
            chunk = 25_000
            for start in range(0, len(cal_i), chunk):
                ii = cal_i[start : start + chunk]
                jj = cal_j[start : start + chunk]
                llr = np.max(logP[ii] - logP[jj], axis=1)
                val = float(np.max(llr / cal_d[start : start + chunk]))
                if val > worst:
                    worst = val
            return worst

        self.raw_cliff_amplification = float(_local_worst(self.effective_epsilon) / self.effective_epsilon)

        lo = 0.05 * self.effective_epsilon
        hi = 1.5 * self.effective_epsilon
        target = self.safety * self.effective_epsilon
        best_a = lo
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if _local_worst(mid) <= target:
                best_a = mid
                lo = mid
            else:
                hi = mid

        # Exhaustive global verification across ALL N_fine^2 ordered pairs in log-space; tighten if needed.
        self.alpha = float(best_a)
        log_P = _build_log_transition(self.alpha)
        audit_res = audit_geo_indistinguishability(
            None, D_fine, log_P=log_P, target_epsilon=self.effective_epsilon
        )
        for _ in range(64):
            if audit_res["passes"] or self.alpha <= 1e-15 * self.effective_epsilon:
                break
            emp = audit_res["empirical_epsilon"]
            if not math.isfinite(emp) or emp <= 0.0:
                factor = 0.5
            else:
                scale = self.safety * self.effective_epsilon / emp
                factor = min(0.98, max(0.1, scale)) if (math.isfinite(scale) and scale > 0.0) else 0.5
            self.alpha *= factor
            log_P = _build_log_transition(self.alpha)
            audit_res = audit_geo_indistinguishability(
                None, D_fine, log_P=log_P, target_epsilon=self.effective_epsilon
            )
        if not audit_res["passes"]:
            raise RuntimeError(
                f"OverlappingParentGeoInd failed to certify target_epsilon={self.effective_epsilon:.6g} "
                f"(empirical={audit_res['empirical_epsilon']:.6g})"
            )

        self._log_P = log_P
        self._log_P.setflags(write=False)
        P = np.exp(log_P)
        P /= np.sum(P, axis=1, keepdims=True)
        self._P = P
        self._P.setflags(write=False)
        self._audit_summary = audit_res

    def log_transition_matrix(self) -> np.ndarray:
        """Exact ``(N_fine, N_coarse)`` certified log-transition matrix ``log P_OP(I | j)``."""
        return self._log_P

    def transition_matrix(self) -> np.ndarray:
        """Exact ``(N_fine, N_coarse)`` certified transition matrix ``P_OP(I | j)``."""
        return self._P

    def sample(
        self,
        fine_indices: np.ndarray | int,
        rng: np.random.Generator | int | None = None,
    ) -> np.ndarray | int:
        """Sample coarse cell index(es) given fine cell index(es)."""
        gen = _rng(rng)
        if isinstance(fine_indices, bool):
            raise ValueError("bool is not a valid fine index")
        if isinstance(fine_indices, (int, np.integer)):
            j = int(fine_indices)
            if not 0 <= j < self.n_fine:
                raise ValueError("fine index out of bounds")
            cdf = np.cumsum(self._P[j])
            cdf[-1] = 1.0
            u = float(gen.uniform(0.0, 1.0))
            return int(np.argmax(u < cdf))
        arr = np.asarray(fine_indices)
        if arr.dtype == np.bool_ or arr.dtype.kind not in "iu" or arr.ndim != 1:
            raise ValueError("fine_indices must be a 1D integer array within [0, n_fine)")
        idx = arr.astype(np.int64, copy=False)
        if np.any(idx < 0) or np.any(idx >= self.n_fine):
            raise ValueError("fine_indices must be a 1D integer array within [0, n_fine)")
        if len(idx) == 0:
            return np.empty(0, dtype=np.int64)
        P = self._P[idx]
        cdf = np.cumsum(P, axis=1)
        cdf[:, -1] = 1.0
        u = gen.uniform(0.0, 1.0, size=(len(idx), 1))
        return np.argmax(u < cdf, axis=1).astype(np.int64)

    def expected_geodesic_error(self, fine_weights: np.ndarray | None = None) -> float:
        """Exact expected geodesic error ``E[d_S(s_j, s_I)]`` (radians) over fine cells."""
        D_fc = geodesic_distances(self.fine_centers, self.coarse_centers)
        per_cell = np.sum(self._P * D_fc, axis=1)
        if fine_weights is None:
            return float(np.mean(per_cell))
        w = np.asarray(fine_weights, dtype=np.float64)
        if w.shape != (self.n_fine,) or not np.isfinite(w).all() or np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError("fine_weights must be finite non-negative with positive sum")
        return float(np.sum(w * per_cell) / np.sum(w))

    def audit(self) -> dict[str, Any]:
        """Return exact exhaustive all-pairs fine-scale Geo-Indistinguishability audit."""
        return dict(self._audit_summary)


# ---------------------------------------------------------------------------
# Mechanism 2: Multi-Aperture Incommensurate DP Spatial Histograms
# ---------------------------------------------------------------------------

def zcdp_rho_from_eps_delta(epsilon: float, delta: float = 1e-5) -> float:
    """Exact Bun-Steinke (2016) conversion from ``(epsilon, delta)``-DP to ``rho``-zCDP.

    Solves ``epsilon = rho + 2 * sqrt(rho * ln(1 / delta))`` for ``rho > 0`` using the
    cancellation-free rationalized formula ``sqrt(rho) = eps / (sqrt(L + eps) + sqrt(L))``.
    """
    eps = _positive_finite(epsilon, "epsilon")
    d = _positive_finite(delta, "delta")
    if d >= 1.0:
        raise ValueError("delta must lie strictly in (0, 1)")
    log_inv_d = math.log(1.0 / d)
    sr = eps / (math.sqrt(log_inv_d + eps) + math.sqrt(log_inv_d))
    return sr * sr


def eps_from_zcdp_rho_delta(rho: float, delta: float = 1e-5) -> float:
    """Exact Bun-Steinke (2016) conversion from ``rho``-zCDP to ``(epsilon, delta)``-DP."""
    r = _positive_finite(rho, "rho")
    d = _positive_finite(delta, "delta")
    if d >= 1.0:
        raise ValueError("delta must lie strictly in (0, 1)")
    return r + 2.0 * math.sqrt(r * math.log(1.0 / d))


def project_nonneg_simplex(values: np.ndarray, total: float) -> np.ndarray:
    """Exact Euclidean projection onto ``{x >= 0 : sum(x) = total}`` (Duchi et al., 2008)."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError("values must be a finite 1D array")
    if isinstance(total, bool) or not isinstance(total, (int, float, np.floating, np.integer)) or not math.isfinite(float(total)):
        raise ValueError("total must be finite")
    tot = float(total)
    n = len(v)
    if n == 0:
        if tot > 0.0:
            raise ValueError("cannot project positive total onto empty simplex")
        return np.empty(0, dtype=np.float64)
    if tot <= 0.0:
        return np.zeros_like(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - tot
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    if not np.any(cond):
        return np.full(n, tot / n, dtype=np.float64)
    rho = int(np.flatnonzero(cond)[-1])
    theta = float(cssv[rho]) / float(rho + 1)
    return np.maximum(v - theta, 0.0)


class MultiApertureHistogramDP:
    """Multi-aperture incommensurate DP spatial histogram release and conservative reconstruction.

    Calibrated for **add/remove user adjacency (L1/L2 sensitivity = 1)** on disjoint spatial
    histogram partitions (under replace-one adjacency with sensitivity 2, halve the budget or
    double the noise scale). Splits a fixed total privacy budget across ``K >= 1`` coarse grids
    with conservative overlap matrices ``W_k`` of shape ``(m_k, N_fine)`` (e.g., rotated Catalan
    A3 + A4 + A7 apertures mapped onto a fine target grid), releases calibrated DP coarse counts
    under either ``rho``-zCDP (Gaussian) or pure ``epsilon``-DP (Laplace), and reconstructs
    non-negative, mass-conserving fine-scale counts via Richardson-Lucy EM or graph/Tikhonov
    regularized non-negative least squares (pure post-processing).
    """

    def __init__(
        self,
        overlap_matrices: Sequence[CrossApertureOverlap | GeometricTopology | sparse.spmatrix | np.ndarray],
        *,
        epsilon: float,
        mechanism: str = "zcdp-gaussian",
        delta: float = 1e-5,
        budget_weights: Sequence[float] | None = None,
        fine_areas: np.ndarray | None = None,
        coarse_areas: Sequence[np.ndarray] | None = None,
        graph_laplacian: sparse.spmatrix | Stencil | None = None,
    ) -> None:
        if not isinstance(overlap_matrices, Sequence) or len(overlap_matrices) < 1:
            raise ValueError("overlap_matrices must be a non-empty sequence")
        self.epsilon = _positive_finite(epsilon, "epsilon")
        if mechanism not in ("zcdp-gaussian", "pure-laplace"):
            raise ValueError("mechanism must be 'zcdp-gaussian' or 'pure-laplace'")
        self.mechanism = mechanism
        self.delta: float | None = None
        self.total_rho: float | None = None
        if mechanism == "zcdp-gaussian":
            d = _positive_finite(delta, "delta")
            if d >= 1.0:
                raise ValueError("delta must lie strictly in (0, 1)")
            self.delta = d
            self.total_rho = zcdp_rho_from_eps_delta(self.epsilon, d)

        mats: list[sparse.csr_matrix] = []
        inferred_coarse_areas: list[np.ndarray | None] = []
        inferred_fine_areas: np.ndarray | None = None
        for idx, item in enumerate(overlap_matrices):
            if isinstance(item, CrossApertureOverlap):
                mat = item.weights.tocsr()
                inferred_coarse_areas.append(item.coarse_areas)
                if inferred_fine_areas is None:
                    inferred_fine_areas = item.fine_areas
            elif isinstance(item, GeometricTopology):
                mat = geometric_topology_parent_weights(item)
                inferred_coarse_areas.append(
                    item.input_areas if item.relation == "parents" else item.output_areas
                )
                if inferred_fine_areas is None:
                    inferred_fine_areas = (
                        item.output_areas if item.relation == "parents" else item.input_areas
                    )
            else:
                mat = sparse.csr_matrix(item, dtype=np.float64)
                inferred_coarse_areas.append(None)
            if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 1:
                raise ValueError(f"overlap matrix {idx} must be non-empty 2D")
            if np.any(mat.data < -1e-12) or not np.isfinite(mat.data).all():
                raise ValueError(f"overlap matrix {idx} must be finite and non-negative")
            col_sums = np.asarray(mat.sum(axis=0)).ravel()
            if not np.allclose(col_sums, 1.0, atol=1e-6, rtol=0.0):
                raise ValueError(f"overlap matrix {idx} columns must sum to 1 (conservative partition)")
            mats.append(mat)

        self.fine_dim = mats[0].shape[1]
        if any(m.shape[1] != self.fine_dim for m in mats):
            raise ValueError("all overlap matrices must share the same fine-grid column count")
        self.overlap_matrices = tuple(mats)
        self.num_apertures = len(mats)
        self.coarse_dims = tuple(m.shape[0] for m in mats)

        if budget_weights is None:
            bw = np.full(self.num_apertures, 1.0 / self.num_apertures, dtype=np.float64)
        else:
            bw = np.asarray(budget_weights, dtype=np.float64)
            if bw.shape != (self.num_apertures,) or not np.isfinite(bw).all() or np.any(bw <= 0.0):
                raise ValueError("budget_weights must be positive finite numbers matching aperture count")
            bw = bw / float(bw.sum())
        self.budget_weights = bw

        if mechanism == "zcdp-gaussian":
            assert self.total_rho is not None
            self.per_grid_budgets = tuple(float(w * self.total_rho) for w in bw)
            self.noise_scales = tuple(math.sqrt(1.0 / (2.0 * rk)) for rk in self.per_grid_budgets)
            self.variances = tuple(s * s for s in self.noise_scales)
        else:
            self.per_grid_budgets = tuple(float(w * self.epsilon) for w in bw)
            self.noise_scales = tuple(1.0 / ek for ek in self.per_grid_budgets)
            self.variances = tuple(2.0 * b * b for b in self.noise_scales)

        self.fine_areas = (
            None if fine_areas is None else np.asarray(fine_areas, dtype=np.float64)
        )
        if self.fine_areas is None:
            self.fine_areas = inferred_fine_areas
        if self.fine_areas is not None and (
            self.fine_areas.shape != (self.fine_dim,)
            or not np.isfinite(self.fine_areas).all()
            or np.any(self.fine_areas <= 0.0)
        ):
            raise ValueError("fine_areas must be a positive finite 1D array of length fine_dim")

        if coarse_areas is not None:
            if len(coarse_areas) != self.num_apertures:
                raise ValueError("coarse_areas length mismatch")
            validated_ca: list[np.ndarray] = []
            for k, (a, m_k) in enumerate(zip(coarse_areas, self.coarse_dims)):
                arr = np.asarray(a, dtype=np.float64)
                if arr.shape != (m_k,) or not np.isfinite(arr).all() or np.any(arr <= 0.0):
                    raise ValueError(f"coarse_areas[{k}] must be positive finite of length {m_k}")
                validated_ca.append(arr)
            self.coarse_areas: tuple[np.ndarray | None, ...] = tuple(validated_ca)
        else:
            self.coarse_areas = tuple(inferred_coarse_areas)

        if isinstance(graph_laplacian, Stencil):
            self.graph_laplacian: sparse.csr_matrix | None = graph_laplacian_from_stencil(graph_laplacian)
        elif graph_laplacian is not None:
            L = sparse.csr_matrix(graph_laplacian, dtype=np.float64)
            if L.shape != (self.fine_dim, self.fine_dim) or not np.isfinite(L.data).all():
                raise ValueError("graph_laplacian must be finite with shape (fine_dim, fine_dim)")
            self.graph_laplacian = L
        else:
            self.graph_laplacian = None

        self._W_stack = sparse.vstack(self.overlap_matrices, format="csr")
        self._W_stack_T = self._W_stack.T.tocsr()

    def _validate_noisy_counts(self, noisy_counts: Sequence[np.ndarray]) -> list[np.ndarray]:
        if len(noisy_counts) != self.num_apertures:
            raise ValueError("noisy_counts length must match num_apertures")
        y_list: list[np.ndarray] = []
        for k, (y, m_k) in enumerate(zip(noisy_counts, self.coarse_dims)):
            arr = np.asarray(y, dtype=np.float64)
            if arr.shape != (m_k,) or not np.isfinite(arr).all():
                raise ValueError(f"noisy count array {k} must be finite of length {m_k}")
            y_list.append(arr)
        return y_list

    def _validate_total_mass(self, y_list: list[np.ndarray], total_mass: float | None) -> float:
        if total_mass is None:
            return self.estimate_total_mass(y_list)
        if isinstance(total_mass, bool) or not isinstance(total_mass, (int, float, np.floating, np.integer)):
            raise ValueError("total_mass must be a finite number")
        mass = float(total_mass)
        if not math.isfinite(mass):
            raise ValueError("total_mass must be finite")
        return mass

    def privacy_accounting(self) -> dict[str, Any]:
        """Return exact privacy composition ledger for this release configuration."""
        return {
            "mechanism": self.mechanism,
            "total_epsilon": self.epsilon,
            "delta": self.delta,
            "total_rho": self.total_rho,
            "budget_unit": "rho" if self.mechanism == "zcdp-gaussian" else "epsilon",
            "per_grid_budgets": self.per_grid_budgets,
            "per_grid_noise_scales": self.noise_scales,
            "per_grid_variances": self.variances,
            "num_apertures": self.num_apertures,
            "coarse_dims": self.coarse_dims,
            "total_measurements": sum(self.coarse_dims),
            "fine_dim": self.fine_dim,
        }

    def estimate_total_mass(self, noisy_counts: Sequence[np.ndarray]) -> float:
        """Inverse-variance-weighted DP total mass estimate across all released apertures."""
        y_list = self._validate_noisy_counts(noisy_counts)
        # Var(sum_i y_i^{(k)}) = m_k * var_k.
        precisions = np.array(
            [1.0 / (m_k * v_k) for m_k, v_k in zip(self.coarse_dims, self.variances)],
            dtype=np.float64,
        )
        weights = precisions / float(precisions.sum())
        est = sum(float(w * np.sum(y)) for w, y in zip(weights, y_list))
        return max(0.0, est)

    def release_noisy_counts(
        self,
        true_coarse_counts: Sequence[np.ndarray] | None = None,
        *,
        fine_counts: np.ndarray | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> dict[str, Any]:
        """Release DP noisy counts across all configured apertures under the exact total budget.

        Supply either ``true_coarse_counts`` (binned directly on each coarse grid—recommended
        for continuous point clouds to avoid discretization assumptions) or ``fine_counts``
        (projected conservatively via ``W_k @ fine_counts``).
        """
        if (true_coarse_counts is None) == (fine_counts is None):
            raise ValueError("supply exactly one of true_coarse_counts or fine_counts")
        gen = _rng(rng)

        if fine_counts is not None:
            mu = np.asarray(fine_counts, dtype=np.float64)
            if mu.shape != (self.fine_dim,) or not np.isfinite(mu).all() or np.any(mu < 0.0):
                raise ValueError("fine_counts must be a finite non-negative 1D array of length fine_dim")
            clean = [np.asarray(W @ mu, dtype=np.float64) for W in self.overlap_matrices]
        else:
            assert true_coarse_counts is not None
            if len(true_coarse_counts) != self.num_apertures:
                raise ValueError("true_coarse_counts length must match num_apertures")
            clean = []
            for k, (arr, m_k) in enumerate(zip(true_coarse_counts, self.coarse_dims)):
                c = np.asarray(arr, dtype=np.float64)
                if c.shape != (m_k,) or not np.isfinite(c).all() or np.any(c < 0.0):
                    raise ValueError(f"coarse count array {k} must be finite non-negative of length {m_k}")
                clean.append(c)

        noisy: list[np.ndarray] = []
        for c, scale in zip(clean, self.noise_scales):
            if self.mechanism == "zcdp-gaussian":
                noise = gen.normal(0.0, scale, size=len(c))
            else:
                noise = gen.laplace(0.0, scale, size=len(c))
            noisy.append(c + noise)

        est_mass = self.estimate_total_mass(noisy)
        return {
            "noisy_counts": tuple(noisy),
            "variances": self.variances,
            "estimated_total_mass": est_mass,
            "accounting": self.privacy_accounting(),
        }

    def reconstruct_rlem(
        self,
        noisy_counts: Sequence[np.ndarray],
        *,
        total_mass: float | None = None,
        n_iter: int = 40,
        eps_floor: float = 1e-9,
    ) -> np.ndarray:
        """Conservative Richardson-Lucy EM reconstruction (pure post-processing).

        Hyperparameter-free multiplicative update preserving non-negativity and exact
        DP total mass ``sum(mu_hat) == total_mass``.
        """
        y_list = self._validate_noisy_counts(noisy_counts)
        if isinstance(n_iter, bool) or not isinstance(n_iter, (int, np.integer)) or int(n_iter) < 1:
            raise ValueError("n_iter must be an integer >= 1")
        eps_f = _positive_finite(eps_floor, "eps_floor")
        mass = self._validate_total_mass(y_list, total_mass)
        if mass <= 0.0:
            return np.zeros(self.fine_dim, dtype=np.float64)

        y_stack = np.maximum(np.concatenate(y_list), 0.0)
        if float(y_stack.sum()) <= 0.0:
            return np.full(self.fine_dim, mass / self.fine_dim, dtype=np.float64)

        col_sum = np.asarray(self._W_stack.sum(axis=0)).ravel()
        mu = np.full(self.fine_dim, mass / self.fine_dim, dtype=np.float64)
        for _ in range(int(n_iter)):
            pred = self._W_stack @ mu + eps_f
            ratio = y_stack / pred
            mu = mu * ((self._W_stack_T @ ratio) / col_sum)
        mu = np.maximum(mu, 0.0)
        s = float(mu.sum())
        if s > 1e-300 and math.isfinite(mass / s):
            mu *= mass / s
        else:
            mu = np.full(self.fine_dim, mass / self.fine_dim, dtype=np.float64)
        return mu

    def reconstruct_nngls(
        self,
        noisy_counts: Sequence[np.ndarray],
        *,
        total_mass: float | None = None,
        lam_smooth: float | None = None,
        lam_ridge: float | None = None,
        maxiter: int = 250,
    ) -> np.ndarray:
        """Conservative Non-Negative Graph/Tikhonov-Regularized Least Squares (pure post-processing).

        Minimizes

            0.5 * sum_k (1 / v_k) ||W_k mu - y_k||_2^2 + 0.5 * lam_s mu^T L mu + 0.5 * lam_r ||mu||_2^2

        subject to ``mu >= 0`` via L-BFGS-B, then rescales conservatively to ``total_mass``.
        When ``lam_smooth`` or ``lam_ridge`` is ``None``, selects principled SNR-adaptive
        weights using only the known DP noise variance and DP total mass estimate.
        """
        y_list = self._validate_noisy_counts(noisy_counts)
        if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or int(maxiter) < 1:
            raise ValueError("maxiter must be an integer >= 1")
        mass = self._validate_total_mass(y_list, total_mass)
        if mass <= 0.0:
            return np.zeros(self.fine_dim, dtype=np.float64)

        inv_v = [1.0 / v for v in self.variances]
        mean_var = float(np.mean(self.variances))
        mean_m = float(np.mean(self.coarse_dims))
        snr = max(0.05, (mass / max(mean_m, 1.0)) / max(1e-6, math.sqrt(mean_var)))

        if lam_smooth is None:
            ls = (0.04 / (snr ** 0.8)) / mean_var if self.graph_laplacian is not None else 0.0
        else:
            if isinstance(lam_smooth, bool) or not isinstance(lam_smooth, (int, float, np.floating, np.integer)):
                raise ValueError("lam_smooth must be a finite non-negative number")
            ls = float(lam_smooth)
        if lam_ridge is None:
            lr = (0.002 / (snr ** 0.5)) / mean_var
        else:
            if isinstance(lam_ridge, bool) or not isinstance(lam_ridge, (int, float, np.floating, np.integer)):
                raise ValueError("lam_ridge must be a finite non-negative number")
            lr = float(lam_ridge)
        if not math.isfinite(ls) or ls < 0.0 or not math.isfinite(lr) or lr < 0.0:
            raise ValueError("regularization parameters must be finite and non-negative")

        L_sym: sparse.csr_matrix | None = None
        if self.graph_laplacian is not None and ls > 0.0:
            L_raw = self.graph_laplacian
            if L_raw.shape != (self.fine_dim, self.fine_dim) or not np.isfinite(L_raw.data).all():
                raise ValueError("graph_laplacian must be finite with shape (fine_dim, fine_dim)")
            L_sym = (0.5 * (L_raw + L_raw.T)).tocsr()

        def _obj_and_grad(mu: np.ndarray) -> tuple[float, np.ndarray]:
            val = 0.0
            grad = np.zeros(self.fine_dim, dtype=np.float64)
            for W, y, iv in zip(self.overlap_matrices, y_list, inv_v):
                r = W @ mu - y
                val += 0.5 * iv * float(np.dot(r, r))
                grad += iv * (W.T @ r)
            if L_sym is not None and ls > 0.0:
                Lm = L_sym @ mu
                val += 0.5 * ls * float(np.dot(mu, Lm))
                grad += ls * Lm
            if lr > 0.0:
                val += 0.5 * lr * float(np.dot(mu, mu))
                grad += lr * mu
            return val, grad

        x0 = np.full(self.fine_dim, mass / self.fine_dim, dtype=np.float64)
        res = minimize(
            _obj_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, None)] * self.fine_dim,
            options={"maxiter": int(maxiter), "ftol": 1e-11, "gtol": 1e-7},
        )
        mu = np.maximum(res.x, 0.0)
        s = float(mu.sum())
        if s > 1e-300 and math.isfinite(mass / s):
            mu *= mass / s
        else:
            mu = np.full(self.fine_dim, mass / self.fine_dim, dtype=np.float64)
        return mu

    def conservative_prolong(
        self,
        noisy_coarse_count: np.ndarray,
        aperture_idx: int = 0,
        *,
        coarse_areas: np.ndarray | None = None,
        fine_areas: np.ndarray | None = None,
        total_mass: float | None = None,
    ) -> np.ndarray:
        """Exact area-conservative prolongation from a single coarse aperture to the fine grid."""
        if isinstance(aperture_idx, bool) or not isinstance(aperture_idx, (int, np.integer)) or not 0 <= int(aperture_idx) < self.num_apertures:
            raise ValueError("aperture_idx out of bounds")
        ap = int(aperture_idx)
        y = np.asarray(noisy_coarse_count, dtype=np.float64)
        if y.shape != (self.coarse_dims[ap],) or not np.isfinite(y).all():
            raise ValueError("noisy_coarse_count shape mismatch or non-finite")
        c_areas = self.coarse_areas[ap] if coarse_areas is None else np.asarray(coarse_areas, dtype=np.float64)
        f_areas = self.fine_areas if fine_areas is None else np.asarray(fine_areas, dtype=np.float64)
        if c_areas is None or f_areas is None:
            raise ValueError("coarse_areas and fine_areas are required for conservative_prolong")
        if c_areas.shape != (self.coarse_dims[ap],) or not np.isfinite(c_areas).all() or np.any(c_areas <= 0.0):
            raise ValueError("coarse_areas must be positive finite matching coarse aperture dimension")
        if f_areas.shape != (self.fine_dim,) or not np.isfinite(f_areas).all() or np.any(f_areas <= 0.0):
            raise ValueError("fine_areas must be positive finite matching fine_dim")
        if total_mass is None:
            mass = max(0.0, float(np.sum(y)))
        else:
            if isinstance(total_mass, bool) or not isinstance(total_mass, (int, float, np.floating, np.integer)):
                raise ValueError("total_mass must be a finite number")
            mass = float(total_mass)
            if not math.isfinite(mass):
                raise ValueError("total_mass must be finite")
        if mass <= 0.0:
            return np.zeros(self.fine_dim, dtype=np.float64)
        y_proj = project_nonneg_simplex(y, mass)
        W = self.overlap_matrices[ap]
        return f_areas * (W.T @ (y_proj / c_areas))


__all__ = [
    "CrossApertureOverlap",
    "MultiApertureHistogramDP",
    "OverlappingParentGeoInd",
    "SphericalExponentialGeoInd",
    "SphericalLaplaceVoronoi",
    "WGS84_AUTHALIC_DISTANCE_SAFETY",
    "audit_geo_indistinguishability",
    "clip_spherical_convex_polygons",
    "compute_cross_aperture_overlap",
    "eps_from_zcdp_rho_delta",
    "geodesic_distances",
    "geodesic_elementwise",
    "geometric_topology_parent_weights",
    "graph_laplacian_from_stencil",
    "project_nonneg_simplex",
    "spherical_polygon_area",
    "voronoi_polygons_from_centers",
    "zcdp_rho_from_eps_delta",
]
