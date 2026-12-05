"""Host-only S^2-Gauge-RoPE geometry, conservative AMR tokenizer, and lazy PyTorch CUDA modules.

Enforces strict host/GPU import isolation: importing `SphericalAttentionGeometry`,
`ConservativeAmrTokenizer`, or `TokenizedField` NEVER imports `torch`, `tinygrad`,
or `scipy`. Accessing `TorchS2GaugeRoPEAttention` or `TorchAmrViTBlock` lazily
loads PyTorch via PEP 562 `__getattr__`.

Mathematical invariants enforced:
1. Exact pairwise shortest-great-circle parallel transport on S^2:
     P_{j -> i}(v) = v - ((v . q) / (1 + p . q)) (p + q)
     R_{ij} = frames[i] @ P_{j -> i}(frames[j])^T in SO(2)
   with exact reciprocity R_{ji} == R_{ij}^T, unit norm c^2 + s^2 == 1,
   cancellation-free geodesic angle 2 * atan2(||x_i - x_j||, ||x_i + x_j||),
   and SO(3)-invariant antipodal cut-locus masking (1 + p . q <= 1e-10).
2. Exact spin-k SO(2) local gauge equivariance and global SO(3) equivariance:
     logit_{ij} = Re<Q_i, R(k * omega_{ij}) K_j> / sqrt(d_h) + B_geo(theta_{ij}) + log(A_j)
     O_i = sum_j alpha_{ij} R(k * omega_{ij}) V_j
   with zero pole singularities even directly over the North/South Poles.
3. Exact conservative multi-resolution AMR tokenization on non-nested hexagonal
   Catalan hierarchies via partition-of-unity overlap residuals:
     sum_{j in S_fine} A_j u_j + sum_{I in S_coarse} A_I^eff u_I^eff == sum_j A_j u_j
     sum_{j in S_fine} A_j + sum_{I in S_coarse} A_I^eff == 4 * pi
   and exact mass-adjoint `de_tokenize` preserving global spherical integrals to
   machine precision (< 1e-14).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence
import warnings

import numpy as np

from .amr import AmrFiniteVolumeTopology
from .dec import DecComplex
from .multigrid import ConservativeWavelet, TransferPair
from .stencil import _integer
from .transport import POLICY as CANONICAL_FRAME_POLICY, TransportTopology

ANTIPODAL_DOT_TOLERANCE = 1e-10
_UNIT_TOLERANCE = 1e-6
_FRAME_TOLERANCE = 1e-8
_SO3_TOLERANCE = 1e-8

_TORCH_CLASSES: dict[str, type] = {}


# ---------------------------------------------------------------------------
# Strict host validation & spherical geometry helpers (pure NumPy)
# ---------------------------------------------------------------------------


def _check_positive_int(value, name: str, *, minimum: int = 1, maximum: int = 2**31 - 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    ival = int(value)
    if ival < minimum or ival > maximum:
        raise ValueError(f"{name} must lie in [{minimum}, {maximum}]")
    return ival


def _check_finite_float(
    value,
    name: str,
    *,
    low: float | None = None,
    high: float | None = None,
    strict_low: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real scalar")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite")
    if low is not None:
        if (strict_low and fval <= low) or (not strict_low and fval < low):
            op = ">" if strict_low else ">="
            raise ValueError(f"{name} must be {op} {low}")
    if high is not None and fval > high:
        raise ValueError(f"{name} must be <= {high}")
    return fval


def _validate_centers(centers: np.ndarray, *, expected_n: int | None = None, name: str = "centers") -> np.ndarray:
    if isinstance(centers, (bool, np.bool_)):
        raise ValueError(f"{name} must be a numeric [N, 3] array")
    arr = np.asarray(centers)
    if arr.dtype == np.bool_ or arr.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain numeric values")
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"{name} must have shape [N, 3] with N >= 1, got {arr.shape}")
    if expected_n is not None and arr.shape[0] != expected_n:
        raise ValueError(f"{name} length {arr.shape[0]} != expected {expected_n}")
    out = arr.astype(np.float64, copy=True)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    norms = np.linalg.norm(out, axis=1)
    if not np.allclose(norms, 1.0, atol=_UNIT_TOLERANCE, rtol=0.0):
        raise ValueError(f"{name} must be unit vectors on S^2")
    out /= norms[:, None]
    return out


def _validate_areas(areas: np.ndarray, expected_n: int, *, name: str = "areas") -> np.ndarray:
    if isinstance(areas, (bool, np.bool_)):
        raise ValueError(f"{name} must be a numeric 1D array")
    arr = np.asarray(areas)
    if arr.dtype == np.bool_ or arr.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain numeric values")
    if arr.ndim != 1 or arr.shape[0] != expected_n:
        raise ValueError(f"{name} must have shape ({expected_n},), got {arr.shape}")
    out = arr.astype(np.float64, copy=True)
    if not np.isfinite(out).all() or np.any(out <= 0.0):
        raise ValueError(f"{name} must contain strictly positive finite values")
    return out


def _canonical_frames(centers: np.ndarray) -> np.ndarray:
    """Canonical `least-aligned-axis-v1` positively oriented tangent frames `[N, 2, 3]`."""
    axis = np.eye(3, dtype=np.float64)[np.argmin(np.abs(centers), axis=-1)]
    e1 = axis - np.sum(axis * centers, axis=-1, keepdims=True) * centers
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    e2 = np.cross(centers, e1)
    e2 /= np.linalg.norm(e2, axis=-1, keepdims=True)
    return np.stack((e1, e2), axis=1)


def _validate_frames(frames: np.ndarray, centers: np.ndarray) -> np.ndarray:
    if isinstance(frames, (bool, np.bool_)):
        raise ValueError("frames must be a numeric [N, 2, 3] array")
    arr = np.asarray(frames)
    if arr.dtype == np.bool_ or arr.dtype.kind not in "fiu":
        raise ValueError("frames must contain numeric values")
    n = centers.shape[0]
    if arr.shape != (n, 2, 3):
        raise ValueError(f"frames must have shape ({n}, 2, 3), got {arr.shape}")
    out = arr.astype(np.float64, copy=True)
    if not np.isfinite(out).all():
        raise ValueError("frames must be finite")
    gram = np.einsum("nki,nli->nkl", out, out)
    if not np.allclose(gram, np.eye(2, dtype=np.float64), atol=_FRAME_TOLERANCE, rtol=0.0):
        raise ValueError("frames must be orthonormal")
    tangency = np.einsum("nki,ni->nk", out, centers)
    if not np.allclose(tangency, 0.0, atol=_FRAME_TOLERANCE, rtol=0.0):
        raise ValueError("frames must be tangent to S^2")
    orientation = np.cross(out[:, 0], out[:, 1])
    if not np.allclose(orientation, centers, atol=_FRAME_TOLERANCE, rtol=0.0):
        raise ValueError("frames must be positively oriented (e1 x e2 == center)")
    return out


def _validate_adjacency(adjacency: tuple[np.ndarray, np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(adjacency, tuple) or len(adjacency) != 2:
        raise ValueError("adjacency must be a (offsets, neighbors) CSR tuple")
    raw_off, raw_nbr = adjacency
    off = np.asarray(raw_off)
    nbr = np.asarray(raw_nbr)
    if off.dtype == np.bool_ or off.dtype.kind not in "iu" or off.shape != (n + 1,):
        raise ValueError(f"adjacency offsets must be integer array of shape ({n + 1},)")
    off = off.astype(np.int64, copy=True)
    if off[0] != 0 or np.any(off[1:] < off[:-1]):
        raise ValueError("adjacency offsets must start at 0 and be non-decreasing")
    nnz = int(off[-1])
    if nbr.dtype == np.bool_ or nbr.dtype.kind not in "iu" or nbr.shape != (nnz,):
        raise ValueError(f"adjacency neighbors must be integer array of shape ({nnz},)")
    nbr = nbr.astype(np.int64, copy=True)
    if nnz > 0 and (np.any(nbr < 0) or np.any(nbr >= n)):
        raise ValueError("adjacency neighbor indices out of bounds")
    off.setflags(write=False)
    nbr.setflags(write=False)
    return off, nbr


def _pairwise_geodesic_angles(centers: np.ndarray, *, chunk_size: int = 256) -> np.ndarray:
    """Exact cancellation-free pairwise geodesic angles `2 * atan2(||x_i - x_j||, ||x_i + x_j||)`."""
    n = centers.shape[0]
    angles = np.empty((n, n), dtype=np.float64)
    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        xi = centers[i0:i1, None, :]
        xj = centers[None, :, :]
        diff_norm = np.linalg.norm(xi - xj, axis=-1)
        sum_norm = np.linalg.norm(xi + xj, axis=-1)
        angles[i0:i1] = 2.0 * np.arctan2(diff_norm, sum_norm)
    angles = 0.5 * (angles + angles.T)
    np.fill_diagonal(angles, 0.0)
    return angles


def _pairwise_parallel_transport(
    centers: np.ndarray,
    frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact shortest-great-circle SO(2) parallel transport `(cos, sin, antipodal_mask)`.

    For every non-antipodal pair `(i, j)` (`1 + p . q > 1e-10` with `p = x_j, q = x_i`):
      moved = frames[j] - outer(frames[j] @ q, (p + q) / (1 + p . q))
      R_{ij} = frames[i] @ moved.T
    Because `frames[i] @ q == 0`, this reduces algebraically to BLAS GEMMs:
      R_{ij}[a, b] = (e_{a,i} . e_{b,j}) - (e_{a,i} . x_j) (e_{b,j} . x_i) / (1 + x_i . x_j)
    producing exact reciprocity `cos == cos.T`, `sin == -sin.T` and `cos^2 + sin^2 == 1`.
    """
    n = centers.shape[0]
    dots = centers @ centers.T
    den = 1.0 + dots
    antipodal = den <= ANTIPODAL_DOT_TOLERANCE
    np.fill_diagonal(antipodal, False)
    safe_den = np.where(antipodal, 1.0, den)

    e1 = frames[:, 0, :]  # [N, 3]
    e2 = frames[:, 1, :]  # [N, 3]
    # fx1[i, j] = e1_i . x_j, fx2[i, j] = e2_i . x_j
    fx1 = e1 @ centers.T
    fx2 = e2 @ centers.T

    r00 = (e1 @ e1.T) - (fx1 * fx1.T) / safe_den
    r11 = (e2 @ e2.T) - (fx2 * fx2.T) / safe_den
    r10 = (e2 @ e1.T) - (fx2 * fx1.T) / safe_den
    r01 = (e1 @ e2.T) - (fx1 * fx2.T) / safe_den

    # Symmetrize into exact SO(2) representation preserving exact reciprocity c == c.T, s == -s.T.
    c = 0.5 * (r00 + r11)
    s = 0.5 * (r10 - r01)
    c = 0.5 * (c + c.T)
    s = 0.5 * (s - s.T)

    norms = np.hypot(c, s)
    bad = antipodal | (norms <= 0.0)
    safe_norms = np.where(bad, 1.0, norms)
    c = np.where(bad, 0.0, c / safe_norms)
    s = np.where(bad, 0.0, s / safe_norms)

    np.fill_diagonal(c, 1.0)
    np.fill_diagonal(s, 0.0)
    return c, s, antipodal


def _complex_power_rotors(
    c1: np.ndarray,
    s1: np.ndarray,
    antipodal_mask: np.ndarray,
    spin: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact spin-k rotors `(cos(k*w), sin(k*w))` via binary complex exponentiation."""
    k = _integer(spin, 0, 16, "spin")
    valid = ~antipodal_mask
    if k == 0:
        c0 = np.where(valid, 1.0, 0.0)
        s0 = np.zeros_like(c1, dtype=np.float64)
        np.fill_diagonal(c0, 1.0)
        return c0, s0
    if k == 1:
        return c1.copy(), s1.copy()

    cr = np.ones_like(c1, dtype=np.float64)
    sr = np.zeros_like(s1, dtype=np.float64)
    bc = c1.copy()
    bs = s1.copy()
    n_rem = k
    while n_rem > 0:
        if n_rem & 1:
            cr, sr = cr * bc - sr * bs, sr * bc + cr * bs
        n_rem >>= 1
        if n_rem > 0:
            bc, bs = bc * bc - bs * bs, 2.0 * bc * bs

    norms = np.hypot(cr, sr)
    bad = antipodal_mask | (norms <= 0.0)
    safe_norms = np.where(bad, 1.0, norms)
    cr = np.where(bad, 0.0, cr / safe_norms)
    sr = np.where(bad, 0.0, sr / safe_norms)
    cr = 0.5 * (cr + cr.T)
    sr = 0.5 * (sr - sr.T)
    np.fill_diagonal(cr, 1.0)
    np.fill_diagonal(sr, 0.0)
    return cr, sr


# ---------------------------------------------------------------------------
# 1. Host-Only SphericalAttentionGeometry
# ---------------------------------------------------------------------------


class SphericalAttentionGeometry:
    """Host-only validated geometry & pairwise great-circle parallel transport on S^2.

    Pure NumPy — zero top-level `torch`, `tinygrad`, or `scipy` imports.
    """

    def __init__(
        self,
        centers: np.ndarray,
        areas: np.ndarray,
        *,
        frames: np.ndarray | None = None,
        adjacency: tuple[np.ndarray, np.ndarray] | None = None,
        _frame_policy: str | None = None,
    ):
        c_arr = _validate_centers(centers, name="centers")
        n = c_arr.shape[0]
        a_arr = _validate_areas(areas, n, name="areas")
        if frames is None:
            f_arr = _canonical_frames(c_arr)
            policy = CANONICAL_FRAME_POLICY if _frame_policy is None else _frame_policy
        else:
            f_arr = _validate_frames(frames, c_arr)
            policy = "custom" if _frame_policy is None else _frame_policy

        adj = None if adjacency is None else _validate_adjacency(adjacency, n)

        geodesic_angles = _pairwise_geodesic_angles(c_arr)
        t_cos, t_sin, antipodal = _pairwise_parallel_transport(c_arr, f_arr)

        for arr in (c_arr, a_arr, f_arr, geodesic_angles, t_cos, t_sin, antipodal):
            arr.setflags(write=False)

        self.centers = c_arr
        self.areas = a_arr
        self.frames = f_arr
        self.geodesic_angles = geodesic_angles
        self.transport_cos = t_cos
        self.transport_sin = t_sin
        self.antipodal_mask = antipodal
        self.frame_policy = policy
        self._adjacency = adj

    @property
    def cell_count(self) -> int:
        return int(self.areas.shape[0])

    @property
    def has_adjacency(self) -> bool:
        return self._adjacency is not None

    @classmethod
    def from_transport(
        cls,
        transport: TransportTopology,
        areas: np.ndarray,
    ) -> "SphericalAttentionGeometry":
        """Construct geometry directly from a validated `TransportTopology` and cell `areas`."""
        if not isinstance(transport, TransportTopology):
            raise TypeError("validated TransportTopology required")
        transport.validate_integrity()
        n = transport.input_count
        # Extract 1-ring CSR adjacency from stencil.
        adj_sets: list[set[int]] = [set() for _ in range(n)]
        stencil = transport.stencil
        for row, deg in zip(stencil.indices, stencil.degrees):
            center = int(row[0])
            for slot in range(int(deg)):
                nbr = int(row[slot + 1])
                adj_sets[center].add(nbr)
                adj_sets[nbr].add(center)
        offsets = np.zeros(n + 1, dtype=np.int64)
        nbrs_list: list[int] = []
        for i in range(n):
            sorted_nbrs = sorted(adj_sets[i])
            nbrs_list.extend(sorted_nbrs)
            offsets[i + 1] = len(nbrs_list)
        adjacency = (offsets, np.asarray(nbrs_list, dtype=np.int64))
        return cls(
            transport.input_centers,
            areas,
            frames=transport.input_frames,
            adjacency=adjacency,
            _frame_policy=transport.frame_policy,
        )

    @classmethod
    def from_amr(
        cls,
        amr: AmrFiniteVolumeTopology,
        *,
        frames: np.ndarray | None = None,
    ) -> "SphericalAttentionGeometry":
        """Construct geometry directly from a validated `AmrFiniteVolumeTopology`."""
        if not isinstance(amr, AmrFiniteVolumeTopology):
            raise TypeError("validated AmrFiniteVolumeTopology required")
        return cls(
            amr.sites,
            amr.areas,
            frames=frames,
            adjacency=(amr.offsets, amr.neighbors),
        )

    @classmethod
    def from_dec(
        cls,
        dec: DecComplex,
        *,
        frames: np.ndarray | None = None,
        include_adjacency: bool = True,
    ) -> "SphericalAttentionGeometry":
        """Construct geometry directly from a validated `DecComplex`.

        Uses `dec.sites` and Voronoi cell areas `dec.star0`, optionally building
        1-ring primal face-incidence CSR adjacency from `dec.edges` for `k_hop_mask`.
        """
        if not isinstance(dec, DecComplex):
            raise TypeError("validated DecComplex required")
        if not isinstance(include_adjacency, bool):
            raise ValueError("include_adjacency must be a bool")
        adjacency: tuple[np.ndarray, np.ndarray] | None = None
        if include_adjacency:
            n = dec.vertex_count
            v0 = dec.edges[:, 0]
            v1 = dec.edges[:, 1]
            rows = np.concatenate((v0, v1))
            cols = np.concatenate((v1, v0))
            order = np.lexsort((cols, rows))
            rows_s = rows[order]
            nbrs_s = cols[order].astype(np.int64, copy=True)
            counts = np.bincount(rows_s, minlength=n)
            offsets = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(counts, out=offsets[1:])
            adjacency = (offsets, nbrs_s)
        return cls(
            dec.sites,
            dec.star0,
            frames=frames,
            adjacency=adjacency,
        )

    @classmethod
    def from_tokenized(
        cls,
        tokenized: "TokenizedField",
        *,
        frames: np.ndarray | None = None,
    ) -> "SphericalAttentionGeometry":
        """Construct geometry directly from a `TokenizedField`."""
        if not isinstance(tokenized, TokenizedField):
            raise TypeError("TokenizedField required")
        return cls(tokenized.centers, tokenized.areas, frames=frames)

    def regauge(self, angles: np.ndarray) -> "SphericalAttentionGeometry":
        """Rotate every local tangent frame by `angles[i]` (`e1' = cos*e1 + sin*e2`, `e2' = -sin*e1 + cos*e2`)."""
        if isinstance(angles, (bool, np.bool_)):
            raise ValueError("angles must be a finite numeric 1D array")
        theta = np.asarray(angles)
        if theta.dtype == np.bool_ or theta.dtype.kind not in "fiu":
            raise ValueError("angles must contain numeric values")
        theta = theta.astype(np.float64, copy=False)
        if theta.shape != (self.cell_count,) or not np.isfinite(theta).all():
            raise ValueError(f"angles must have shape ({self.cell_count},) and be finite")
        c = np.cos(theta)[:, None]
        s = np.sin(theta)[:, None]
        e1_new = c * self.frames[:, 0, :] + s * self.frames[:, 1, :]
        e2_new = -s * self.frames[:, 0, :] + c * self.frames[:, 1, :]
        frames_new = np.stack((e1_new, e2_new), axis=1)
        return type(self)(
            self.centers,
            self.areas,
            frames=frames_new,
            adjacency=self._adjacency,
            _frame_policy="regauged-v1",
        )

    def rotate_global(self, rot_3x3: np.ndarray) -> "SphericalAttentionGeometry":
        """Apply a global proper rotation `rot_3x3 in SO(3)` to both `centers` and `frames`."""
        if isinstance(rot_3x3, (bool, np.bool_)):
            raise ValueError("rot_3x3 must be a numeric [3, 3] SO(3) matrix")
        raw = np.asarray(rot_3x3)
        if raw.dtype == np.bool_ or raw.dtype.kind not in "fiu" or raw.shape != (3, 3):
            raise ValueError("rot_3x3 must have shape (3, 3) with numeric values")
        R = raw.astype(np.float64, copy=False)
        if not np.isfinite(R).all():
            raise ValueError("rot_3x3 must be finite")
        if not np.allclose(R.T @ R, np.eye(3, dtype=np.float64), atol=_SO3_TOLERANCE, rtol=0.0):
            raise ValueError("rot_3x3 must be orthogonal (R^T R == I)")
        if abs(float(np.linalg.det(R)) - 1.0) > _SO3_TOLERANCE:
            raise ValueError("rot_3x3 must be a proper rotation (det(R) == +1)")
        centers_new = self.centers @ R.T
        frames_new = np.einsum("ab,nkb->nka", R, self.frames)
        return type(self)(
            centers_new,
            self.areas,
            frames=frames_new,
            adjacency=self._adjacency,
            _frame_policy="rotated-v1",
        )

    def spin_rotors(self, spin: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Return exact pairwise spin-k SO(2) rotors `(cos(k*omega), sin(k*omega))` `[N, N]`."""
        return _complex_power_rotors(self.transport_cos, self.transport_sin, self.antipodal_mask, spin)

    def cutoff_mask(self, max_angle_rad: float) -> np.ndarray:
        """Return boolean mask `[N, N]` of non-antipodal pairs within `max_angle_rad`."""
        rad = _check_finite_float(max_angle_rad, "max_angle_rad", low=0.0, high=math.pi, strict_low=True)
        return (self.geodesic_angles <= rad) & (~self.antipodal_mask)

    def k_hop_mask(self, k: int) -> np.ndarray:
        """Return boolean graph `k`-hop reachability mask `[N, N]` (including self-loops)."""
        hops = _check_positive_int(k, "k", minimum=0, maximum=1024)
        if self._adjacency is None:
            raise ValueError(
                "k_hop_mask requires graph adjacency (construct via from_transport/from_amr/from_dec or pass adjacency)"
            )
        n = self.cell_count
        off, nbr = self._adjacency
        reach = np.eye(n, dtype=bool)
        if hops == 0:
            return reach
        adj_dense = np.zeros((n, n), dtype=bool)
        for i in range(n):
            a0, a1 = int(off[i]), int(off[i + 1])
            if a1 > a0:
                adj_dense[i, nbr[a0:a1]] = True
        frontier = reach.copy()
        for _ in range(hops):
            nxt = frontier @ adj_dense
            new_nodes = nxt & (~reach)
            if not np.any(new_nodes):
                break
            reach |= new_nodes
            frontier = new_nodes
        return reach

    def valid_attention_mask(
        self,
        *,
        max_angle_rad: float | None = None,
        k_hop: int | None = None,
        k_hop_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Combine antipodal masking with optional `max_angle_rad`, `k_hop`, and/or explicit `k_hop_mask`."""
        n = self.cell_count
        valid = ~self.antipodal_mask
        if max_angle_rad is not None:
            rad = _check_finite_float(max_angle_rad, "max_angle_rad", low=0.0, high=math.pi, strict_low=True)
            valid = valid & (self.geodesic_angles <= rad)
        if k_hop is not None:
            valid = valid & self.k_hop_mask(k_hop)
        if k_hop_mask is not None:
            km = np.asarray(k_hop_mask)
            if km.dtype != np.bool_ or km.shape != (n, n):
                raise ValueError(f"k_hop_mask must be a boolean array of shape ({n}, {n})")
            valid = valid & km
        if not np.all(np.any(valid, axis=1)):
            raise ValueError("attention mask leaves at least one query cell with zero valid keys")
        return valid

    def local_neighborhood(
        self,
        *,
        max_angle_rad: float | None = None,
        k_hop: int | None = None,
        k_hop_mask: np.ndarray | None = None,
        spin: int = 1,
    ) -> dict[str, np.ndarray]:
        """Extract padded sparse local attention tables `[N, K]` for O(N * K) attention."""
        valid = self.valid_attention_mask(max_angle_rad=max_angle_rad, k_hop=k_hop, k_hop_mask=k_hop_mask)
        n = self.cell_count
        cos_k, sin_k = self.spin_rotors(spin)
        counts = np.sum(valid, axis=1)
        max_k = int(np.max(counts))

        indices = np.zeros((n, max_k), dtype=np.int64)
        mask = np.zeros((n, max_k), dtype=bool)
        angles = np.zeros((n, max_k), dtype=np.float64)
        cos_tbl = np.zeros((n, max_k), dtype=np.float64)
        sin_tbl = np.zeros((n, max_k), dtype=np.float64)
        areas_tbl = np.ones((n, max_k), dtype=np.float64)

        for i in range(n):
            cols = np.flatnonzero(valid[i])
            d = len(cols)
            indices[i, :d] = cols
            mask[i, :d] = True
            angles[i, :d] = self.geodesic_angles[i, cols]
            cos_tbl[i, :d] = cos_k[i, cols]
            sin_tbl[i, :d] = sin_k[i, cols]
            areas_tbl[i, :d] = self.areas[cols]

        return {
            "indices": indices,
            "mask": mask,
            "angles": angles,
            "cos": cos_tbl,
            "sin": sin_tbl,
            "areas": areas_tbl,
        }


# ---------------------------------------------------------------------------
# 2. Host-Only ConservativeAmrTokenizer & TokenizedField
# ---------------------------------------------------------------------------


@dataclass
class _LevelPartitionPlan:
    """Exact partition metadata for one fine -> coarse coarsening step."""

    fine_count: int
    coarse_count: int
    kept_fine_indices: np.ndarray  # fine cells kept as tokens at this level
    kept_fine_token_slice: slice  # slice into global token vector for kept_fine_indices
    uncovered_fine_indices: np.ndarray  # fine cells whose mass was transferred to coarse level
    active_coarse_indices: np.ndarray  # coarse cells receiving positive residual area
    coarse_lookup: np.ndarray  # maps global coarse id -> compact active index (-1 if inactive)
    p_offsets: np.ndarray  # CSR offsets [fine_count + 1] of normalized P_tilde
    p_indices: np.ndarray  # coarse indices
    p_values: np.ndarray  # normalized P_tilde[j, I] summing to 1.0 over I for every fine j


@dataclass
class TokenizedField:
    """Adaptive multi-resolution tokenized spherical field with exact mass & area closure."""

    values: np.ndarray
    areas: np.ndarray
    centers: np.ndarray
    is_fine: np.ndarray
    fine_indices: np.ndarray
    coarse_indices: np.ndarray
    compression_ratio: float
    mass_error: float
    token_levels: np.ndarray
    fine_count: int
    fine_areas: np.ndarray
    _input_mode: str = field(repr=False)
    _de_tokenize_plans: tuple[_LevelPartitionPlan, ...] = field(repr=False)
    _coarsest_token_slice: slice = field(repr=False)
    _coarsest_active_indices: np.ndarray = field(repr=False)
    _coarsest_count: int = field(repr=False)
    # init=False: `dataclasses.replace` builds a fresh instance without the old cache.
    _cached_geom: SphericalAttentionGeometry | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def token_count(self) -> int:
        return int(self.areas.shape[0])

    def to_attention_geometry(self, *, frames: np.ndarray | None = None) -> SphericalAttentionGeometry:
        """Return a `SphericalAttentionGeometry` for the adaptive token set (cached for canonical frames)."""
        if frames is None:
            if self._cached_geom is None:
                self._cached_geom = SphericalAttentionGeometry(self.centers, self.areas)
            return self._cached_geom
        return SphericalAttentionGeometry(self.centers, self.areas, frames=frames)

    def de_tokenize(self, token_values: np.ndarray | None = None) -> np.ndarray:
        """Reconstruct a fine global field from `token_values` preserving exact global spherical mass.

        Accepts `token_values` of shape:
          - `[M]` -> returns `[N_fine]`
          - `[M, C]` -> returns `[N_fine, C]`
          - `[B, M, ...]` (3D or higher) -> returns `[B, N_fine, ...]`
        """
        if token_values is None:
            raw = self.values
        else:
            if isinstance(token_values, (bool, np.bool_)):
                raise ValueError("token_values must be a finite numeric array")
            arr = np.asarray(token_values)
            if arr.dtype == np.bool_ or arr.dtype.kind not in "fiu":
                raise ValueError("token_values must contain numeric values")
            raw = arr.astype(np.float64, copy=False)
        if not np.isfinite(raw).all():
            raise ValueError("token_values must be finite")
        if raw.ndim == 0:
            raise ValueError("token_values must be at least 1D, got 0D array")
        m = self.token_count
        if raw.ndim == 1:
            if raw.shape[0] != m:
                raise ValueError(f"token_values length {raw.shape[0]} != token_count {m}")
            tok_2d = raw[:, None]
            out_shape_kind = "1d"
            extra_shape: tuple[int, ...] = ()
        elif raw.ndim == 2:
            if raw.shape[0] != m:
                raise ValueError(f"token_values leading dim {raw.shape[0]} != token_count {m}")
            tok_2d = raw
            out_shape_kind = "2d"
            extra_shape = (raw.shape[1],)
        else:
            if raw.shape[1] != m:
                raise ValueError(f"token_values axis 1 ({raw.shape[1]}) != token_count {m}")
            batch = raw.shape[0]
            tail = raw.shape[2:]
            # Reshape [B, M, *tail] -> [M, B * prod(tail)]
            tok_2d = np.moveaxis(raw, 1, 0).reshape(m, -1)
            out_shape_kind = "batched"
            extra_shape = (batch, *tail)

        n_cols = tok_2d.shape[1]
        # Start from coarsest active tokens and reconstruct level-by-level back to finest.
        coarse_full = np.zeros((self._coarsest_count, n_cols), dtype=np.float64)
        if len(self._coarsest_active_indices) > 0:
            coarse_full[self._coarsest_active_indices] = tok_2d[self._coarsest_token_slice]

        current = coarse_full
        for plan in reversed(self._de_tokenize_plans):
            fine_full = np.zeros((plan.fine_count, n_cols), dtype=np.float64)
            if len(plan.kept_fine_indices) > 0:
                fine_full[plan.kept_fine_indices] = tok_2d[plan.kept_fine_token_slice]
            if len(plan.uncovered_fine_indices) > 0:
                # Prolongate uncovered fine cells via exact normalized P_tilde (row sums == 1.0):
                # u_f[j] = sum_I P_tilde[j, I] * u_c[I]
                # Exact mass adjointness: sum_{j uncovered} A_j u_f[j] == sum_I A_I^eff u_c[I]!
                gathered = current[plan.p_indices] * plan.p_values[:, None]
                # Sum per fine row safely via reduceat (every fine cell has >= 1 overlapping coarse parent).
                prolonged = np.add.reduceat(gathered, plan.p_offsets[:-1], axis=0)
                fine_full[plan.uncovered_fine_indices] = prolonged[plan.uncovered_fine_indices]
            current = fine_full

        if out_shape_kind == "1d":
            return current[:, 0]
        if out_shape_kind == "2d":
            return current
        batch = extra_shape[0]
        tail = extra_shape[1:]
        return np.moveaxis(current.reshape(self.fine_count, batch, *tail), 1, 0)


def _normalize_transfer_overlaps(tr: TransferPair) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact partition-of-unity overlap tables `(r_off, r_idx, r_ov, p_off, p_idx, p_norm)`.

    Guarantees `sum_I O_tilde[I, j] == fine_areas[j]` and `sum_I P_tilde[j, I] == 1.0`
    identically to machine precision for every fine cell `j`.
    """
    r_off = tr.r_offsets.astype(np.int64, copy=True)
    r_idx = tr.r_indices.astype(np.int64, copy=True)
    r_counts = np.diff(r_off)
    r_rows = np.repeat(np.arange(tr.coarse_count, dtype=np.int64), r_counts)
    raw_ov = tr.r_values * tr.coarse_areas[r_rows]

    # Rescale per fine cell j so sum_I O_tilde[I, j] == fine_areas[j] identically.
    col_sums = np.bincount(r_idx, weights=raw_ov, minlength=tr.fine_count)
    if np.any(col_sums <= 0.0):
        raise ValueError("TransferPair has uncovered fine cell with zero total overlap")
    scale = tr.fine_areas / col_sums
    r_ov = raw_ov * scale[r_idx]

    # Build transpose CSR (fine -> coarse) with normalized weights P_tilde[j, I] = O_tilde[I, j] / A_j.
    order = np.argsort(r_idx, kind="stable")
    p_rows = r_idx[order]
    p_cols = r_rows[order]
    p_ov = r_ov[order]
    p_counts = np.bincount(p_rows, minlength=tr.fine_count)
    p_off = np.empty(tr.fine_count + 1, dtype=np.int64)
    p_off[0] = 0
    np.cumsum(p_counts, out=p_off[1:])
    p_norm = p_ov / tr.fine_areas[p_rows]
    # Re-normalize row sums of p_norm to 1.0 identically (fixes last ULP rounding).
    p_row_sums = np.add.reduceat(p_norm, p_off[:-1])
    p_norm = p_norm / p_row_sums[p_rows]
    return r_off, r_idx, r_ov, p_off, p_cols, p_norm


def _wavelet_detail_energy(
    tr: TransferPair, detail: np.ndarray, mode: str, extra: tuple[int, ...]
) -> np.ndarray:
    """Per-coarse-cell energy `E_I = sqrt(sum_j w_{Ij} ||d_j||^2)` without overflow or underflow.

    The detail is scaled by the power of two nearest above its largest magnitude before it is
    squared and the energy is scaled back afterwards. Power-of-two scaling is exact, so energies
    of fields of ordinary magnitude are bit-identical to the unscaled formula, while fields near
    1e300 or 1e-300 keep their ordering instead of overflowing or flushing to zero.
    """
    peak = float(np.max(np.abs(detail))) if detail.size else 0.0
    exp = int(np.frexp(peak)[1]) if peak > 0.0 else 0
    d = np.ldexp(detail, -exp)
    if mode == "batched":
        batch, channels = extra
        # Average squared channel-norm over batch: [N_l]
        d_sq = np.mean(np.sum(d.reshape(d.shape[0], batch, channels) ** 2, axis=2), axis=1)
    else:
        d_sq = np.sum(d**2, axis=1)
    return np.ldexp(np.sqrt(np.maximum(tr.restrict(d_sq), 0.0)), exp)


class ConservativeAmrTokenizer:
    """Adaptive wavelet-driven conservative multi-resolution patch tokenizer on S^2.

    Supports both 2-level (`[tr_fine_to_coarse]`) and multi-level hierarchies
    (`[tr_L_to_L-1, ..., tr_1_to_0]`, ordered finest to coarsest) using
    `ConservativeWavelet` for area-orthogonal detail detection and exact
    partition-of-unity overlap residuals for machine-precision mass and area
    conservation across non-nested hexagonal hierarchies.
    """

    def __init__(
        self,
        transfers: Sequence[TransferPair] | TransferPair,
        fine_centers: np.ndarray,
        coarse_centers: Sequence[np.ndarray] | np.ndarray,
        *,
        cg_tol: float = 1e-14,
        cg_max_iter: int = 80,
    ):
        if isinstance(transfers, TransferPair):
            tr_list = [transfers]
            if isinstance(coarse_centers, np.ndarray) and coarse_centers.ndim == 2:
                cc_list = [coarse_centers]
            else:
                cc_list = list(coarse_centers)
        else:
            if not isinstance(transfers, Sequence) or len(transfers) == 0:
                raise ValueError("transfers must be a non-empty sequence of TransferPair")
            tr_list = list(transfers)
            if isinstance(coarse_centers, np.ndarray) and coarse_centers.ndim == 2 and len(tr_list) == 1:
                cc_list = [coarse_centers]
            else:
                if not isinstance(coarse_centers, Sequence):
                    raise ValueError("coarse_centers must be a sequence of [N_c, 3] center arrays")
                cc_list = list(coarse_centers)

        if len(cc_list) != len(tr_list):
            raise ValueError(
                f"len(coarse_centers) ({len(cc_list)}) must match len(transfers) ({len(tr_list)})"
            )
        for idx, tr in enumerate(tr_list):
            if not isinstance(tr, TransferPair):
                raise TypeError(f"transfers[{idx}] must be a TransferPair")
            if idx > 0 and tr.fine_count != tr_list[idx - 1].coarse_count:
                raise ValueError(
                    f"transfers[{idx}].fine_count ({tr.fine_count}) != "
                    f"transfers[{idx - 1}].coarse_count ({tr_list[idx - 1].coarse_count})"
                )

        f_centers = _validate_centers(fine_centers, expected_n=tr_list[0].fine_count, name="fine_centers")
        validated_coarse: list[np.ndarray] = []
        for idx, (tr, cc) in enumerate(zip(tr_list, cc_list)):
            validated_coarse.append(
                _validate_centers(cc, expected_n=tr.coarse_count, name=f"coarse_centers[{idx}]")
            )

        self.transfers: tuple[TransferPair, ...] = tuple(tr_list)
        self.fine_centers = f_centers
        self.fine_centers.setflags(write=False)
        self.coarse_centers: tuple[np.ndarray, ...] = tuple(validated_coarse)
        for arr in self.coarse_centers:
            arr.setflags(write=False)
        self.level_centers: tuple[np.ndarray, ...] = (self.fine_centers, *self.coarse_centers)
        self.fine_count = tr_list[0].fine_count
        self.coarse_counts = tuple(tr.coarse_count for tr in tr_list)
        self.num_levels = len(tr_list) + 1
        self.wavelets = tuple(
            ConservativeWavelet(tr, cg_tol=cg_tol, cg_max_iter=cg_max_iter) for tr in tr_list
        )
        # Precompute exact partition-of-unity overlap tables per transfer.
        self._norm_tables = tuple(_normalize_transfer_overlaps(tr) for tr in tr_list)

    def _canonicalize_field(self, u_fine: np.ndarray) -> tuple[np.ndarray, str, tuple[int, ...]]:
        if isinstance(u_fine, (bool, np.bool_)):
            raise ValueError("u_fine must be a finite numeric array")
        arr = np.asarray(u_fine)
        if arr.dtype == np.bool_ or arr.dtype.kind not in "fiu":
            raise ValueError("u_fine must contain numeric values")
        u = arr.astype(np.float64, copy=False)
        if not np.isfinite(u).all():
            raise ValueError("u_fine must be finite")
        if u.ndim == 1:
            if u.shape[0] != self.fine_count:
                raise ValueError(f"u_fine length {u.shape[0]} != fine_count {self.fine_count}")
            return u[:, None], "1d", ()
        if u.ndim == 2:
            if u.shape[0] != self.fine_count:
                raise ValueError(f"u_fine leading dim {u.shape[0]} != fine_count {self.fine_count}")
            if u.shape[1] < 1:
                raise ValueError(f"u_fine channels must be >= 1, got {u.shape[1]}")
            return u, "2d", (u.shape[1],)
        if u.ndim == 3:
            if u.shape[1] != self.fine_count:
                raise ValueError(f"u_fine axis 1 ({u.shape[1]}) != fine_count {self.fine_count}")
            batch, _, channels = u.shape
            if batch < 1 or channels < 1:
                raise ValueError(f"u_fine batch ({batch}) and channels ({channels}) must be >= 1")
            return np.moveaxis(u, 1, 0).reshape(self.fine_count, batch * channels), "batched", (batch, channels)
        raise ValueError("u_fine must have shape [N_fine], [N_fine, C], or [B, N_fine, C]")

    def _reshape_token_values(self, tok_2d: np.ndarray, mode: str, extra: tuple[int, ...]) -> np.ndarray:
        m = tok_2d.shape[0]
        if mode == "1d":
            return tok_2d[:, 0]
        if mode == "2d":
            return tok_2d
        batch, channels = extra
        return np.moveaxis(tok_2d.reshape(m, batch, channels), 1, 0)

    def detail_energy(self, u_fine: np.ndarray, *, level: int = 0) -> np.ndarray:
        """Compute per-coarse-cell area-weighted wavelet detail energy `E_I = sqrt(sum_j w_{Ij} ||d_j||^2)`."""
        lvl = _check_positive_int(level, "level", minimum=0, maximum=len(self.transfers) - 1)
        u_2d, mode, extra = self._canonicalize_field(u_fine)
        cur = u_2d
        for k in range(lvl):
            cur = self.transfers[k].restrict(cur)
        _, detail = self.wavelets[lvl].analyze(cur)
        return _wavelet_detail_energy(self.transfers[lvl], detail, mode, extra)

    def _select_refined_coarse(
        self,
        energy: np.ndarray,
        *,
        budget_l: int | None,
        threshold_l: float | None,
        refine_fraction: float | None,
        budget_name: str = "budget",
    ) -> np.ndarray:
        nc = energy.shape[0]
        mask = np.zeros(nc, dtype=bool)
        if budget_l is None and threshold_l is None and refine_fraction is None:
            # Default: refine top 8% of coarse cells with highest wavelet detail energy.
            k = max(1, int(round(0.08 * nc))) if nc > 0 else 0
            if k > 0:
                order = np.argsort(-energy, kind="stable")
                mask[order[:k]] = True
            return mask

        if threshold_l is not None:
            thr = _check_finite_float(threshold_l, "threshold", low=0.0)
            cand = energy > thr
            if budget_l is not None:
                b = _check_positive_int(budget_l, budget_name, minimum=0, maximum=nc)
                cand_idx = np.flatnonzero(cand)
                if len(cand_idx) > b:
                    order = cand_idx[np.argsort(-energy[cand_idx], kind="stable")]
                    mask[order[:b]] = True
                else:
                    mask[cand_idx] = True
            else:
                mask = cand
            return mask

        if budget_l is not None:
            b = _check_positive_int(budget_l, budget_name, minimum=0, maximum=nc)
            if b > 0:
                order = np.argsort(-energy, kind="stable")
                mask[order[:b]] = True
            return mask

        frac = _check_finite_float(refine_fraction, "refine_fraction", low=0.0, high=1.0)
        k = min(nc, max(0, int(round(frac * nc))))
        if k > 0:
            order = np.argsort(-energy, kind="stable")
            mask[order[:k]] = True
        return mask

    def tokenize(
        self,
        u_fine: np.ndarray,
        *,
        budget: int | Sequence[int] | None = None,
        threshold: float | Sequence[float] | None = None,
        refine_fraction: float | None = None,
    ) -> TokenizedField:
        """Adaptively tokenize `u_fine` with exact mass conservation and exact 4*pi area closure.

        At every transfer level `l` (0 = finest) the coarse cells are ranked by the wavelet detail
        energy `E_I = sqrt(sum_j w_{Ij} ||d_j||^2)` and the selected ones are refined.

        - `budget`: cells selected by energy per level, before nesting is enforced, so the final
          count can exceed it (a refined child forces its parents to refine too). A sequence gives
          one budget per level and each entry must lie in `[0, coarse count of that level]`; a
          scalar applies to every level and is clamped to each level's coarse count.
        - `threshold`: refine cells whose energy exceeds it (absolute, in the field's units). With
          `threshold=0.0` every cell with non-zero detail is refined, including detail at rounding
          level (a constant field can refine everywhere). Combined with `budget`, at most `budget`
          of those cells are kept per level.
        - `refine_fraction`: refine the top fraction of coarse cells per level.

        With none of them, the top 8% of coarse cells by energy are refined at every level.
        """
        n_tr = len(self.transfers)
        if budget is None:
            budgets: list[int | None] = [None] * n_tr
        elif isinstance(budget, (int, np.integer)) and not isinstance(budget, (bool, np.bool_)):
            b_all = _check_positive_int(budget, "budget", minimum=0)
            budgets = [min(b_all, tr.coarse_count) for tr in self.transfers]
        elif isinstance(budget, Sequence) and not isinstance(budget, (str, bytes)):
            if len(budget) != n_tr:
                raise ValueError(f"budget sequence length {len(budget)} != num transfers {n_tr}")
            budgets = [int(_check_positive_int(v, f"budget[{i}]", minimum=0)) for i, v in enumerate(budget)]
        else:
            raise ValueError("budget must be an integer, a sequence of integers, or None")

        if threshold is None or (
            isinstance(threshold, (int, float, np.integer, np.floating))
            and not isinstance(threshold, (bool, np.bool_))
        ):
            thresholds: list[float | None] = [None if threshold is None else float(threshold)] * n_tr
        elif isinstance(threshold, Sequence) and not isinstance(threshold, (str, bytes)):
            if len(threshold) != n_tr:
                raise ValueError(f"threshold sequence length {len(threshold)} != num transfers {n_tr}")
            thresholds = [_check_finite_float(v, f"threshold[{i}]", low=0.0) for i, v in enumerate(threshold)]
        else:
            raise ValueError("threshold must be a nonnegative float, a sequence of floats, or None")

        u_2d, mode, extra = self._canonicalize_field(u_fine)
        n_cols = u_2d.shape[1]

        # 1. Compute area-orthogonal wavelet decomposition and per-coarse-cell detail energy at every level.
        level_coarse_fields: list[np.ndarray] = [u_2d]
        refine_masks: list[np.ndarray] = []
        for lvl, (tr, wav) in enumerate(zip(self.transfers, self.wavelets)):
            c_l, d_l = wav.analyze(level_coarse_fields[-1])
            level_coarse_fields.append(c_l)
            energy = _wavelet_detail_energy(tr, d_l, mode, extra)
            refine_masks.append(
                self._select_refined_coarse(
                    energy,
                    budget_l=budgets[lvl],
                    threshold_l=thresholds[lvl],
                    refine_fraction=refine_fraction,
                    budget_name=f"budget at level {lvl}",
                )
            )

        # 2. Enforce 2:1 graded nesting for multi-level hierarchies so no coarser token sits on top
        #    of an already-refined child (guarantees distinct token centers across all levels).
        for lvl in range(1, n_tr):
            refined_child_mask = refine_masks[lvl - 1]
            if np.any(refined_child_mask):
                r_off, r_idx, _, _, _, _ = self._norm_tables[lvl]
                for parent_id in range(self.transfers[lvl].coarse_count):
                    a0, a1 = int(r_off[parent_id]), int(r_off[parent_id + 1])
                    if np.any(refined_child_mask[r_idx[a0:a1]]):
                        refine_masks[lvl][parent_id] = True

        # 3. Exact recursive partition-of-unity coarsening from finest (level 0) to coarsest (level n_tr).
        cur_areas = self.transfers[0].fine_areas.copy()  # [N_0]
        cur_values = u_2d.copy()  # [N_0, n_cols]
        cur_active = np.ones(self.fine_count, dtype=bool)

        token_vals_parts: list[np.ndarray] = []
        token_areas_parts: list[np.ndarray] = []
        token_centers_parts: list[np.ndarray] = []
        token_levels_parts: list[np.ndarray] = []
        token_cell_idx_parts: list[np.ndarray] = []
        plans: list[_LevelPartitionPlan] = []
        token_cursor = 0

        for lvl, tr in enumerate(self.transfers):
            r_off, r_idx, _, p_off, p_idx, p_norm = self._norm_tables[lvl]
            nc = tr.coarse_count
            nf = tr.fine_count

            # Fine cells at `lvl` covered by any refined coarse parent at `lvl + 1`.
            covered_by_refined = np.zeros(nf, dtype=bool)
            refined_coarse = np.flatnonzero(refine_masks[lvl])
            for cid in refined_coarse.tolist():
                a0, a1 = int(r_off[cid]), int(r_off[cid + 1])
                covered_by_refined[r_idx[a0:a1]] = True

            # Active cells at `lvl` that stay as tokens at `lvl` vs transfer to `lvl + 1`.
            kept_mask = cur_active & covered_by_refined
            uncovered_mask = cur_active & (~covered_by_refined)
            kept_idx = np.flatnonzero(kept_mask).astype(np.int64)
            uncovered_idx = np.flatnonzero(uncovered_mask).astype(np.int64)

            kept_slice = slice(token_cursor, token_cursor + len(kept_idx))
            if len(kept_idx) > 0:
                token_vals_parts.append(cur_values[kept_idx])
                token_areas_parts.append(cur_areas[kept_idx])
                token_centers_parts.append(self.level_centers[lvl][kept_idx])
                token_levels_parts.append(np.full(len(kept_idx), lvl, dtype=np.int32))
                token_cell_idx_parts.append(kept_idx)
                token_cursor += len(kept_idx)

            # Transfer uncovered residual areas & area-weighted values to level `lvl + 1`:
            # delta_A[M, j] = P_tilde[j, M] * cur_areas[j], where sum_M P_tilde[j, M] == 1.0 identically!
            next_areas = np.zeros(nc, dtype=np.float64)
            next_mass = np.zeros((nc, n_cols), dtype=np.float64)
            if len(uncovered_idx) > 0:
                # Vectorized CSR scatter over all edges belonging to uncovered fine cells.
                p_counts = np.diff(p_off)
                p_fine_rows = np.repeat(np.arange(nf, dtype=np.int64), p_counts)
                edge_keep = uncovered_mask[p_fine_rows]
                e_fine = p_fine_rows[edge_keep]
                e_coarse = p_idx[edge_keep]
                e_area = p_norm[edge_keep] * cur_areas[e_fine]
                np.add.at(next_areas, e_coarse, e_area)
                np.add.at(next_mass, e_coarse, e_area[:, None] * cur_values[e_fine])

            next_active = next_areas > 0.0
            next_values = np.zeros((nc, n_cols), dtype=np.float64)
            next_values[next_active] = next_mass[next_active] / next_areas[next_active, None]

            active_coarse_idx = np.flatnonzero(next_active).astype(np.int64)
            coarse_lookup = np.full(nc, -1, dtype=np.int64)
            coarse_lookup[active_coarse_idx] = np.arange(len(active_coarse_idx), dtype=np.int64)

            plans.append(
                _LevelPartitionPlan(
                    fine_count=nf,
                    coarse_count=nc,
                    kept_fine_indices=kept_idx,
                    kept_fine_token_slice=kept_slice,
                    uncovered_fine_indices=uncovered_idx,
                    active_coarse_indices=active_coarse_idx,
                    coarse_lookup=coarse_lookup,
                    p_offsets=p_off,
                    p_indices=p_idx,
                    p_values=p_norm,
                )
            )
            cur_areas = next_areas
            cur_values = next_values
            cur_active = next_active

        # 4. Append remaining active tokens at the coarsest level (`n_tr`).
        coarsest_active_idx = np.flatnonzero(cur_active).astype(np.int64)
        coarsest_slice = slice(token_cursor, token_cursor + len(coarsest_active_idx))
        if len(coarsest_active_idx) > 0:
            token_vals_parts.append(cur_values[coarsest_active_idx])
            token_areas_parts.append(cur_areas[coarsest_active_idx])
            token_centers_parts.append(self.level_centers[n_tr][coarsest_active_idx])
            token_levels_parts.append(np.full(len(coarsest_active_idx), n_tr, dtype=np.int32))
            token_cell_idx_parts.append(coarsest_active_idx)

        tok_vals_2d = np.concatenate(token_vals_parts, axis=0)
        tok_areas = np.concatenate(token_areas_parts, axis=0)
        tok_centers = np.concatenate(token_centers_parts, axis=0)
        tok_levels = np.concatenate(token_levels_parts, axis=0)
        tok_cell_idx = np.concatenate(token_cell_idx_parts, axis=0)

        is_fine = tok_levels == 0
        fine_indices = tok_cell_idx[is_fine].copy()
        coarse_indices = tok_cell_idx[~is_fine].copy()

        # Verify exact mass conservation error across all batch/channels (BLAS dot avoids strided O(N*eps) drift).
        fine_areas = self.transfers[0].fine_areas.copy()
        mass_fine = fine_areas @ u_2d
        mass_tok = tok_areas @ tok_vals_2d
        mass_error = float(np.max(np.abs(mass_tok - mass_fine)))

        values_out = self._reshape_token_values(tok_vals_2d, mode, extra)
        compression_ratio = float(self.fine_count) / float(len(tok_areas))

        for arr in (tok_areas, tok_centers, is_fine, fine_indices, coarse_indices, tok_levels, fine_areas):
            arr.setflags(write=False)

        return TokenizedField(
            values=values_out,
            areas=tok_areas,
            centers=tok_centers,
            is_fine=is_fine,
            fine_indices=fine_indices,
            coarse_indices=coarse_indices,
            compression_ratio=compression_ratio,
            mass_error=mass_error,
            token_levels=tok_levels,
            fine_count=self.fine_count,
            fine_areas=fine_areas,
            _input_mode=mode,
            _de_tokenize_plans=tuple(plans),
            _coarsest_token_slice=coarsest_slice,
            _coarsest_active_indices=coarsest_active_idx,
            _coarsest_count=self.transfers[-1].coarse_count,
        )


# ---------------------------------------------------------------------------
# 3. Lazy PyTorch CUDA Modules (PEP 562 — ZERO top-level torch import!)
# ---------------------------------------------------------------------------


def _build_torch_classes() -> dict[str, type]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _resolve_device(device) -> torch.device:
        if device is None:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if isinstance(device, torch.device):
            if device.type == "cuda" and not torch.cuda.is_available():
                return torch.device("cpu")
            return device
        if isinstance(device, str):
            low = device.strip().lower()
            if low == "cuda":
                return torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if low == "cpu":
                return torch.device("cpu")
            dev = torch.device(device)
            if dev.type == "cuda" and not torch.cuda.is_available():
                return torch.device("cpu")
            return dev
        raise ValueError(f"unsupported torch device: {device!r}")

    def _resolve_dtype(dtype) -> torch.dtype:
        if dtype is None:
            return torch.float32
        if isinstance(dtype, torch.dtype):
            if dtype not in (torch.float32, torch.float64, torch.bfloat16, torch.float16):
                raise ValueError(f"unsupported floating dtype: {dtype!r}")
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

    def _make_generator(seed: int) -> torch.Generator:
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        gen = torch.Generator(device="cpu")
        try:
            gen.manual_seed(int(seed))
        except (OverflowError, RuntimeError) as exc:
            raise ValueError("seed out of 64-bit integer range") from exc
        return gen

    def _init_weight(
        shape: tuple[int, ...],
        scale: float,
        *,
        device: torch.device,
        dtype: torch.dtype,
        gen: torch.Generator,
    ) -> nn.Parameter:
        w = torch.randn(shape, generator=gen, dtype=torch.float64) * scale
        return nn.Parameter(w.to(device=device, dtype=dtype))

    def _chebyshev_geo_bias(cos_theta: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Evaluate smooth zonal spherical bias `sum_{m=1}^M W_{h, m} cos(m * theta)` via Chebyshev recurrence.

        Args:
            cos_theta: `[..., N_q, N_k]` tensor of `cos(geodesic_angles)` in `[-1, 1]`.
            weights: `[H, M]` per-head basis weights.
        Returns:
            `[H, N_q, N_k]` smooth SO(3)-invariant geodesic attention bias.
        """
        num_basis = weights.shape[1]
        if num_basis == 0:
            return torch.zeros(
                (weights.shape[0], cos_theta.shape[0], cos_theta.shape[1]),
                device=cos_theta.device,
                dtype=cos_theta.dtype,
            )
        t_prev2 = torch.ones_like(cos_theta)  # T_0 = 1
        t_prev1 = cos_theta  # T_1 = cos(theta)
        bias = weights[:, 0, None, None] * t_prev1.unsqueeze(0)
        two_c = 2.0 * cos_theta
        for m in range(1, num_basis):
            t_cur = two_c * t_prev1 - t_prev2
            bias = bias + weights[:, m, None, None] * t_cur.unsqueeze(0)
            t_prev2, t_prev1 = t_prev1, t_cur
        return bias

    def _complex_linear(
        x: torch.Tensor,
        w_real: torch.Tensor,
        w_imag: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply SO(2)-equivariant complex linear map `(W_r + i W_i)(x_r + i x_i)` on `[..., C, 2]`."""
        xr = x[..., 0]
        xi = x[..., 1]
        if w_imag is None:
            return torch.stack((torch.matmul(xr, w_real), torch.matmul(xi, w_real)), dim=-1)
        out_r = torch.matmul(xr, w_real) - torch.matmul(xi, w_imag)
        out_i = torch.matmul(xr, w_imag) + torch.matmul(xi, w_real)
        return torch.stack((out_r, out_i), dim=-1)

    class TorchS2GaugeRoPEAttention(nn.Module):
        """Gauge-Equivariant Spherical RoPE (S^2-Gauge-RoPE) Multi-Head Attention on S^2.

        For spin-k tangent-bundle features `x [B, N, C, 2]` (and scalar `[B, N, C]`
        when `spin == 0`), computes:
          logit_{ij} = Re<Q_i, R(k * omega_{ij}) K_j> / sqrt(d_h) + B_geo(theta_{ij}) + log(A_j)
          O_i        = sum_j alpha_{ij} R(k * omega_{ij}) V_j
        using GEMM-factored exact complex transport (O(B H N^2) memory, zero
        N x N x d_h allocation), optional query-tiled Flash-style blocks (`block_size`),
        PyTorch SDPA (`mode='sdpa'` for scalar `spin=0`), and sparse local
        neighborhood attention (`mode='sparse_local'`).

        The geometry buffers are derived from `geom` and are not learned state: they are left
        out of `state_dict()`, rebuilt when `geom` is reassigned, and recomputed from the
        float64 host geometry when the module's floating dtype changes. Geometry buffers in
        older checkpoints are ignored on load with a `UserWarning`.
        """

        def __init__(
            self,
            geom: SphericalAttentionGeometry | None,
            embed_dim: int,
            num_heads: int,
            *,
            spin: int = 1,
            max_angle_rad: float | None = None,
            k_hop: int | None = None,
            k_hop_mask: np.ndarray | None = None,
            area_weighted: bool = True,
            num_geo_basis: int = 8,
            mode: str = "auto",
            block_size: int | None = None,
            device="cuda",
            dtype=None,
            seed: int = 0,
        ):
            super().__init__()
            if geom is not None and not isinstance(geom, SphericalAttentionGeometry):
                raise TypeError("geom must be a SphericalAttentionGeometry or None")
            embed_dim = _check_positive_int(embed_dim, "embed_dim", minimum=1, maximum=65536)
            num_heads = _check_positive_int(num_heads, "num_heads", minimum=1, maximum=embed_dim)
            if embed_dim % num_heads != 0:
                raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
            spin = _integer(spin, 0, 16, "spin")
            if max_angle_rad is not None:
                max_angle_rad = _check_finite_float(
                    max_angle_rad, "max_angle_rad", low=0.0, high=math.pi, strict_low=True
                )
            if k_hop is not None:
                k_hop = _check_positive_int(k_hop, "k_hop", minimum=0, maximum=1024)
            if k_hop_mask is not None:
                km = np.asarray(k_hop_mask)
                if km.dtype != np.bool_ or km.ndim != 2 or km.shape[0] != km.shape[1] or km.shape[0] < 1:
                    raise ValueError("k_hop_mask must be a non-empty square 2D boolean array")
                if geom is not None and km.shape != (geom.cell_count, geom.cell_count):
                    raise ValueError(
                        f"k_hop_mask must be a boolean array of shape ({geom.cell_count}, {geom.cell_count})"
                    )
                stored_k_hop_mask: np.ndarray | None = km.copy()
                stored_k_hop_mask.setflags(write=False)
            else:
                stored_k_hop_mask = None
            if not isinstance(area_weighted, bool):
                raise ValueError("area_weighted must be a bool")
            num_geo_basis = _check_positive_int(num_geo_basis, "num_geo_basis", minimum=0, maximum=64)
            if mode not in ("auto", "dense", "sdpa", "sparse_local"):
                raise ValueError("mode must be one of 'auto', 'dense', 'sdpa', 'sparse_local'")
            if block_size is not None:
                block_size = _check_positive_int(block_size, "block_size", minimum=1, maximum=65536)
            if mode == "sparse_local" and max_angle_rad is None and k_hop is None and stored_k_hop_mask is None:
                raise ValueError("mode='sparse_local' requires max_angle_rad, k_hop, or k_hop_mask")

            dev = _resolve_device(device)
            dt = _resolve_dtype(dtype)
            gen = _make_generator(seed)

            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            self.spin = spin
            self.max_angle_rad = max_angle_rad
            self.k_hop = k_hop
            self._k_hop_mask = stored_k_hop_mask
            self.area_weighted = area_weighted
            self.num_geo_basis = num_geo_basis
            self.mode = mode
            self.block_size = block_size
            self._inv_sqrt_dh = 1.0 / math.sqrt(float(self.head_dim))

            # Projection parameters: real-only for spin=0 (zero unused params!), full complex for spin>=1.
            scale = 1.0 / math.sqrt(float(2 * embed_dim if spin > 0 else embed_dim))
            self.w_q_real = _init_weight((embed_dim, embed_dim), scale, device=dev, dtype=dt, gen=gen)
            self.w_k_real = _init_weight((embed_dim, embed_dim), scale, device=dev, dtype=dt, gen=gen)
            self.w_v_real = _init_weight((embed_dim, embed_dim), scale, device=dev, dtype=dt, gen=gen)
            self.w_o_real = _init_weight((embed_dim, embed_dim), scale, device=dev, dtype=dt, gen=gen)
            if spin > 0:
                self.w_q_imag = _init_weight((embed_dim, embed_dim), scale, device=dev, dtype=dt, gen=gen)
                self.w_k_imag = _init_weight((embed_dim, embed_dim), scale, device=dev, dtype=dt, gen=gen)
                self.w_v_imag = _init_weight((embed_dim, embed_dim), scale, device=dev, dtype=dt, gen=gen)
                self.w_o_imag = _init_weight((embed_dim, embed_dim), scale, device=dev, dtype=dt, gen=gen)
            else:
                self.register_parameter("w_q_imag", None)
                self.register_parameter("w_k_imag", None)
                self.register_parameter("w_v_imag", None)
                self.register_parameter("w_o_imag", None)

            if num_geo_basis > 0:
                geo_scale = 0.1 / math.sqrt(float(num_geo_basis))
                self.geo_bias_weight = _init_weight(
                    (num_heads, num_geo_basis), geo_scale, device=dev, dtype=dt, gen=gen
                )
            else:
                self.register_parameter("geo_bias_weight", None)

            # Geometry buffers are derived from `geom` (never learned, never checkpointed).
            self._geom = geom
            self._register_geometry_buffers(dev, dt)

        @property
        def device(self) -> torch.device:
            return self.w_q_real.device

        @property
        def dtype(self) -> torch.dtype:
            return self.w_q_real.dtype

        _GEOMETRY_BUFFERS = ("cos_theta", "valid_mask", "log_areas", "nbr_indices", "rotor_cos", "rotor_sin")

        @property
        def geom(self) -> SphericalAttentionGeometry | None:
            """Static geometry used when `forward` gets no `geom=`; assigning it rebuilds the buffers."""
            return self._geom

        @geom.setter
        def geom(self, geom: SphericalAttentionGeometry | None) -> None:
            if geom is not None and not isinstance(geom, SphericalAttentionGeometry):
                raise TypeError("geom must be a SphericalAttentionGeometry or None")
            km = self._k_hop_mask
            if geom is not None and km is not None and km.shape != (geom.cell_count, geom.cell_count):
                raise ValueError(
                    f"k_hop_mask must be a boolean array of shape ({geom.cell_count}, {geom.cell_count})"
                )
            self._geom = geom
            self._register_geometry_buffers(self.device, self.dtype)

        def _register_geometry_buffers(self, device: torch.device, dtype: torch.dtype) -> None:
            """(Re)build the non-persistent geometry buffers from `self._geom` in `dtype` on `device`."""
            if self._geom is None:
                tensors = (None,) * len(self._GEOMETRY_BUFFERS)
            else:
                tensors = self._dynamic_geometry_tensors(self._geom, device, dtype, k_hop_mask=self._k_hop_mask)
            for name, t in zip(self._GEOMETRY_BUFFERS, tensors):
                self.register_buffer(name, t, persistent=False)

        def _apply(self, fn, recurse=True):
            # A floating dtype conversion rebuilds geometry from the float64 host source, so a layer
            # converted with `.double()` is as accurate as one built in float64.
            before = None if self.cos_theta is None else self.cos_theta.dtype
            out = super()._apply(fn, recurse)
            if self.cos_theta is not None and self.cos_theta.dtype != before:
                self._register_geometry_buffers(self.cos_theta.device, self.cos_theta.dtype)
            return out

        def _load_from_state_dict(
            self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        ):
            # Checkpoints written before geometry became non-persistent carry geometry buffers;
            # drop them so the module keeps the geometry it was built with.
            legacy = [prefix + name for name in self._GEOMETRY_BUFFERS if prefix + name in state_dict]
            if legacy:
                for key in legacy:
                    state_dict.pop(key)
                warnings.warn(
                    "ignoring geometry buffers in a legacy TorchS2GaugeRoPEAttention checkpoint "
                    f"({', '.join(legacy)}); geometry comes from the module's `geom`, not the checkpoint",
                    UserWarning,
                    stacklevel=2,
                )
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )

        def _dynamic_geometry_tensors(
            self,
            geom: SphericalAttentionGeometry,
            device: torch.device,
            dtype: torch.dtype,
            *,
            k_hop_mask: np.ndarray | None = None,
        ):
            if self.mode == "sparse_local":
                tbl = geom.local_neighborhood(
                    max_angle_rad=self.max_angle_rad, k_hop=self.k_hop, k_hop_mask=k_hop_mask, spin=self.spin
                )
                mean_area = float(np.mean(geom.areas))
                log_a = np.where(tbl["mask"], np.log(tbl["areas"] / mean_area), 0.0)
                cos_t = torch.as_tensor(np.cos(tbl["angles"]), dtype=dtype, device=device)
                valid = torch.as_tensor(tbl["mask"].copy(), dtype=torch.bool, device=device)
                log_areas = torch.as_tensor(log_a, dtype=dtype, device=device)
                nbr_idx = torch.as_tensor(tbl["indices"].copy(), dtype=torch.long, device=device)
                if self.spin > 0:
                    rc = torch.as_tensor(tbl["cos"].copy(), dtype=dtype, device=device)
                    rs = torch.as_tensor(tbl["sin"].copy(), dtype=dtype, device=device)
                else:
                    rc = rs = None
                return cos_t, valid, log_areas, nbr_idx, rc, rs

            valid_np = geom.valid_attention_mask(
                max_angle_rad=self.max_angle_rad, k_hop=self.k_hop, k_hop_mask=k_hop_mask
            )
            mean_area = float(np.mean(geom.areas))
            log_a = np.log(geom.areas / mean_area)
            cos_t = torch.as_tensor(np.cos(geom.geodesic_angles), dtype=dtype, device=device)
            valid = torch.as_tensor(valid_np.copy(), dtype=torch.bool, device=device)
            log_areas = torch.as_tensor(log_a, dtype=dtype, device=device)
            if self.spin > 0:
                ck, sk = geom.spin_rotors(self.spin)
                rc = torch.as_tensor(ck, dtype=dtype, device=device)
                rs = torch.as_tensor(sk, dtype=dtype, device=device)
            else:
                rc = rs = None
            return cos_t, valid, log_areas, None, rc, rs

        def _forward_scalar_spin0(
            self,
            x: torch.Tensor,
            cos_theta: torch.Tensor,
            valid_mask: torch.Tensor,
            log_areas: torch.Tensor,
            nbr_indices: torch.Tensor | None,
            return_attention_weights: bool,
        ):
            B, N, C = x.shape
            H, Dh = self.num_heads, self.head_dim
            Q = torch.matmul(x, self.w_q_real).view(B, N, H, Dh).transpose(1, 2)  # [B, H, N, Dh]
            K = torch.matmul(x, self.w_k_real).view(B, N, H, Dh).transpose(1, 2)
            V = torch.matmul(x, self.w_v_real).view(B, N, H, Dh).transpose(1, 2)

            if nbr_indices is not None:
                # Sparse local O(B * H * N * K * Dh) attention.
                K_loc = K[:, :, nbr_indices, :]  # [B, H, N, K_nbr, Dh]
                V_loc = V[:, :, nbr_indices, :]
                logits = (Q.unsqueeze(3) * K_loc).sum(dim=-1) * self._inv_sqrt_dh  # [B, H, N, K_nbr]
                if self.geo_bias_weight is not None:
                    logits = logits + _chebyshev_geo_bias(cos_theta, self.geo_bias_weight).unsqueeze(0)
                if self.area_weighted:
                    logits = logits + log_areas[None, None, :, :]
                logits = logits.masked_fill(~valid_mask[None, None, :, :], float("-inf"))
                attn = torch.softmax(logits, dim=-1)
                out = (attn.unsqueeze(-1) * V_loc).sum(dim=3)  # [B, H, N, Dh]
                out = out.transpose(1, 2).contiguous().view(B, N, C)
                out = torch.matmul(out, self.w_o_real)
                return (out, attn) if return_attention_weights else out

            use_sdpa = (
                self.mode == "sdpa"
                and not return_attention_weights
                and self.block_size is None
            )
            if use_sdpa:
                bias = (
                    _chebyshev_geo_bias(cos_theta, self.geo_bias_weight)
                    if self.geo_bias_weight is not None
                    else torch.zeros((H, N, N), device=x.device, dtype=x.dtype)
                )
                if self.area_weighted:
                    bias = bias + log_areas[None, None, :]
                bias = bias.masked_fill(~valid_mask.unsqueeze(0), float("-inf"))
                out = F.scaled_dot_product_attention(
                    Q, K, V, attn_mask=bias.unsqueeze(0), scale=self._inv_sqrt_dh
                )
                out = out.transpose(1, 2).contiguous().view(B, N, C)
                return torch.matmul(out, self.w_o_real)

            if self.block_size is not None and not return_attention_weights:
                out_chunks: list[torch.Tensor] = []
                bs = self.block_size
                for i0 in range(0, N, bs):
                    i1 = min(N, i0 + bs)
                    q_blk = Q[:, :, i0:i1, :]
                    logits = torch.matmul(q_blk, K.transpose(-2, -1)) * self._inv_sqrt_dh
                    if self.geo_bias_weight is not None:
                        logits = logits + _chebyshev_geo_bias(cos_theta[i0:i1], self.geo_bias_weight).unsqueeze(0)
                    if self.area_weighted:
                        logits = logits + log_areas[None, None, None, :]
                    logits = logits.masked_fill(~valid_mask[None, None, i0:i1, :], float("-inf"))
                    attn = torch.softmax(logits, dim=-1)
                    out_chunks.append(torch.matmul(attn, V))
                out = torch.cat(out_chunks, dim=2)
                out = out.transpose(1, 2).contiguous().view(B, N, C)
                return torch.matmul(out, self.w_o_real)

            logits = torch.matmul(Q, K.transpose(-2, -1)) * self._inv_sqrt_dh
            if self.geo_bias_weight is not None:
                logits = logits + _chebyshev_geo_bias(cos_theta, self.geo_bias_weight).unsqueeze(0)
            if self.area_weighted:
                logits = logits + log_areas[None, None, None, :]
            logits = logits.masked_fill(~valid_mask[None, None, :, :], float("-inf"))
            attn = torch.softmax(logits, dim=-1)
            out = torch.matmul(attn, V)
            out = out.transpose(1, 2).contiguous().view(B, N, C)
            out = torch.matmul(out, self.w_o_real)
            return (out, attn) if return_attention_weights else out

        def _forward_spin_bundle(
            self,
            x: torch.Tensor,
            cos_theta: torch.Tensor,
            valid_mask: torch.Tensor,
            log_areas: torch.Tensor,
            nbr_indices: torch.Tensor | None,
            rotor_cos: torch.Tensor | None,
            rotor_sin: torch.Tensor | None,
            return_attention_weights: bool,
        ):
            B, N, C, _ = x.shape
            H, Dh = self.num_heads, self.head_dim

            Q = _complex_linear(x, self.w_q_real, self.w_q_imag).view(B, N, H, Dh, 2).permute(0, 2, 1, 3, 4)
            K = _complex_linear(x, self.w_k_real, self.w_k_imag).view(B, N, H, Dh, 2).permute(0, 2, 1, 3, 4)
            V = _complex_linear(x, self.w_v_real, self.w_v_imag).view(B, N, H, Dh, 2).permute(0, 2, 1, 3, 4)
            # Q, K, V: [B, H, N, Dh, 2]
            Qr, Qi = Q[..., 0], Q[..., 1]
            Kr, Ki = K[..., 0], K[..., 1]
            Vr, Vi = V[..., 0], V[..., 1]

            if nbr_indices is not None:
                Kr_loc = Kr[:, :, nbr_indices, :]  # [B, H, N, K_nbr, Dh]
                Ki_loc = Ki[:, :, nbr_indices, :]
                Vr_loc = Vr[:, :, nbr_indices, :]
                Vi_loc = Vi[:, :, nbr_indices, :]
                if self.spin > 0:
                    rc = rotor_cos[None, None, :, :, None]
                    rs = rotor_sin[None, None, :, :, None]
                    tKr = rc * Kr_loc - rs * Ki_loc
                    tKi = rs * Kr_loc + rc * Ki_loc
                    tVr = rc * Vr_loc - rs * Vi_loc
                    tVi = rs * Vr_loc + rc * Vi_loc
                else:
                    tKr, tKi = Kr_loc, Ki_loc
                    tVr, tVi = Vr_loc, Vi_loc
                logits = (
                    (Qr.unsqueeze(3) * tKr + Qi.unsqueeze(3) * tKi).sum(dim=-1) * self._inv_sqrt_dh
                )
                if self.geo_bias_weight is not None:
                    logits = logits + _chebyshev_geo_bias(cos_theta, self.geo_bias_weight).unsqueeze(0)
                if self.area_weighted:
                    logits = logits + log_areas[None, None, :, :]
                logits = logits.masked_fill(~valid_mask[None, None, :, :], float("-inf"))
                attn = torch.softmax(logits, dim=-1)
                Or = (attn.unsqueeze(-1) * tVr).sum(dim=3)
                Oi = (attn.unsqueeze(-1) * tVi).sum(dim=3)
                O = torch.stack((Or, Oi), dim=-1).permute(0, 2, 1, 3, 4).contiguous().view(B, N, C, 2)
                out = _complex_linear(O, self.w_o_real, self.w_o_imag)
                return (out, attn) if return_attention_weights else out

            # GEMM-factored exact pairwise S^2-Gauge-RoPE:
            #   Re<Q_i, R_{ij} K_j> = c_{ij} (Q_r K_r^T + Q_i K_i^T) + s_{ij} (Q_i K_r^T - Q_r K_i^T)
            #   O_r = (alpha * c) V_r - (alpha * s) V_i
            #   O_i = (alpha * s) V_r + (alpha * c) V_i
            Q_cat = torch.cat((Qr, Qi), dim=-1)  # [B, H, N, 2*Dh]
            K_cat = torch.cat((Kr, Ki), dim=-1)  # [B, H, N, 2*Dh]
            K_swap = torch.cat((-Ki, Kr), dim=-1) if self.spin > 0 else None
            V_cat = torch.cat((Vr, Vi), dim=-1)  # [B, H, N, 2*Dh]

            if self.block_size is not None and not return_attention_weights:
                out_r_chunks: list[torch.Tensor] = []
                out_i_chunks: list[torch.Tensor] = []
                bs = self.block_size
                K_cat_t = K_cat.transpose(-2, -1)
                K_swap_t = K_swap.transpose(-2, -1) if K_swap is not None else None
                for i0 in range(0, N, bs):
                    i1 = min(N, i0 + bs)
                    q_blk = Q_cat[:, :, i0:i1, :]
                    re_qk = torch.matmul(q_blk, K_cat_t)
                    if self.spin > 0:
                        im_qk = torch.matmul(q_blk, K_swap_t)
                        c_blk = rotor_cos[None, None, i0:i1, :]
                        s_blk = rotor_sin[None, None, i0:i1, :]
                        logits = (c_blk * re_qk + s_blk * im_qk) * self._inv_sqrt_dh
                    else:
                        logits = re_qk * self._inv_sqrt_dh
                    if self.geo_bias_weight is not None:
                        logits = logits + _chebyshev_geo_bias(cos_theta[i0:i1], self.geo_bias_weight).unsqueeze(0)
                    if self.area_weighted:
                        logits = logits + log_areas[None, None, None, :]
                    logits = logits.masked_fill(~valid_mask[None, None, i0:i1, :], float("-inf"))
                    attn = torch.softmax(logits, dim=-1)
                    if self.spin > 0:
                        ac_v = torch.matmul(attn * c_blk, V_cat)
                        as_v = torch.matmul(attn * s_blk, V_cat)
                        out_r_chunks.append(ac_v[..., :Dh] - as_v[..., Dh:])
                        out_i_chunks.append(as_v[..., :Dh] + ac_v[..., Dh:])
                    else:
                        av = torch.matmul(attn, V_cat)
                        out_r_chunks.append(av[..., :Dh])
                        out_i_chunks.append(av[..., Dh:])
                Or = torch.cat(out_r_chunks, dim=2)
                Oi = torch.cat(out_i_chunks, dim=2)
                O = torch.stack((Or, Oi), dim=-1).permute(0, 2, 1, 3, 4).contiguous().view(B, N, C, 2)
                return _complex_linear(O, self.w_o_real, self.w_o_imag)

            re_qk = torch.matmul(Q_cat, K_cat.transpose(-2, -1))
            if self.spin > 0:
                im_qk = torch.matmul(Q_cat, K_swap.transpose(-2, -1))
                c_b = rotor_cos[None, None, :, :]
                s_b = rotor_sin[None, None, :, :]
                logits = (c_b * re_qk + s_b * im_qk) * self._inv_sqrt_dh
            else:
                logits = re_qk * self._inv_sqrt_dh

            if self.geo_bias_weight is not None:
                logits = logits + _chebyshev_geo_bias(cos_theta, self.geo_bias_weight).unsqueeze(0)
            if self.area_weighted:
                logits = logits + log_areas[None, None, None, :]
            logits = logits.masked_fill(~valid_mask[None, None, :, :], float("-inf"))
            attn = torch.softmax(logits, dim=-1)

            if self.spin > 0:
                ac_v = torch.matmul(attn * c_b, V_cat)
                as_v = torch.matmul(attn * s_b, V_cat)
                Or = ac_v[..., :Dh] - as_v[..., Dh:]
                Oi = as_v[..., :Dh] + ac_v[..., Dh:]
            else:
                av = torch.matmul(attn, V_cat)
                Or = av[..., :Dh]
                Oi = av[..., Dh:]

            O = torch.stack((Or, Oi), dim=-1).permute(0, 2, 1, 3, 4).contiguous().view(B, N, C, 2)
            out = _complex_linear(O, self.w_o_real, self.w_o_imag)
            return (out, attn) if return_attention_weights else out

        def forward(
            self,
            x: torch.Tensor,
            *,
            geom: SphericalAttentionGeometry | None = None,
            k_hop_mask: np.ndarray | None = None,
            return_attention_weights: bool = False,
        ):
            """Apply S^2-Gauge-RoPE attention to `x` (`[B, N, C, 2]` or scalar `[B, N, C]` for `spin=0`)."""
            if not isinstance(x, torch.Tensor):
                raise TypeError("x must be a torch.Tensor")
            if x.device != self.device or x.dtype != self.dtype:
                raise ValueError(
                    f"x device/dtype ({x.device}, {x.dtype}) must match module ({self.device}, {self.dtype})"
                )

            if geom is not None:
                if not isinstance(geom, SphericalAttentionGeometry):
                    raise TypeError("geom must be a SphericalAttentionGeometry")
                n_expected = geom.cell_count
                eff_km = self._k_hop_mask if k_hop_mask is None else k_hop_mask
                cos_t, valid, log_a, nbr_idx, rc, rs = self._dynamic_geometry_tensors(
                    geom, x.device, x.dtype, k_hop_mask=eff_km
                )
            else:
                if self.geom is None:
                    raise ValueError("geometry must be supplied at __init__ or passed via geom=...")
                if k_hop_mask is not None:
                    n_expected = self.geom.cell_count
                    cos_t, valid, log_a, nbr_idx, rc, rs = self._dynamic_geometry_tensors(
                        self.geom, x.device, x.dtype, k_hop_mask=k_hop_mask
                    )
                else:
                    n_expected = self.geom.cell_count
                    cos_t = self.cos_theta
                    valid = self.valid_mask
                    log_a = self.log_areas
                    nbr_idx = self.nbr_indices
                    rc = self.rotor_cos
                    rs = self.rotor_sin

            if x.ndim == 3:
                if self.spin != 0:
                    raise ValueError(
                        f"spin={self.spin} attention requires 4D tangent-bundle tensor [B, N, C, 2]"
                    )
                if x.shape[0] < 1 or x.shape[1] != n_expected or x.shape[2] != self.embed_dim:
                    raise ValueError(f"x must have shape [B, {n_expected}, {self.embed_dim}], got {tuple(x.shape)}")
                return self._forward_scalar_spin0(
                    x, cos_t, valid, log_a, nbr_idx, return_attention_weights
                )

            if x.ndim == 4:
                if (
                    x.shape[0] < 1
                    or x.shape[1] != n_expected
                    or x.shape[2] != self.embed_dim
                    or x.shape[3] != 2
                ):
                    raise ValueError(
                        f"x must have shape [B, {n_expected}, {self.embed_dim}, 2], got {tuple(x.shape)}"
                    )
                return self._forward_spin_bundle(
                    x, cos_t, valid, log_a, nbr_idx, rc, rs, return_attention_weights
                )

            raise ValueError(f"x must be 3D [B, N, C] (spin=0) or 4D [B, N, C, 2], got shape {tuple(x.shape)}")

    class _EquivariantComplexRMSNorm(nn.Module):
        """Gauge-equivariant RMS normalization for spin-k complex tangent-bundle features `[B, M, C, 2]`."""

        def __init__(self, embed_dim: int, *, eps: float = 1e-6, device: torch.device, dtype: torch.dtype):
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(embed_dim, device=device, dtype=dtype))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mag2 = x[..., 0].square() + x[..., 1].square()  # [B, M, C]
            inv_rms = torch.rsqrt(mag2.mean(dim=-1, keepdim=True) + self.eps)  # [B, M, 1]
            return x * (inv_rms * self.weight[None, None, :]).unsqueeze(-1)

    class _EquivariantGatedFFN(nn.Module):
        """Gated FFN: SwiGLU for scalar `spin=0`, SO(2)-equivariant radial-norm-gated complex FFN for `spin>=1`."""

        def __init__(
            self,
            embed_dim: int,
            hidden_dim: int,
            *,
            spin: int,
            device: torch.device,
            dtype: torch.dtype,
            gen: torch.Generator,
        ):
            super().__init__()
            self.spin = spin
            self.embed_dim = embed_dim
            self.hidden_dim = hidden_dim
            self.eps = 1e-6

            if spin == 0:
                s_in = 1.0 / math.sqrt(float(embed_dim))
                s_out = 1.0 / math.sqrt(float(hidden_dim))
                self.w_val = _init_weight((embed_dim, hidden_dim), s_in, device=device, dtype=dtype, gen=gen)
                self.w_gate = _init_weight((embed_dim, hidden_dim), s_in, device=device, dtype=dtype, gen=gen)
                self.b_gate = nn.Parameter(torch.zeros(hidden_dim, device=device, dtype=dtype))
                self.w_out = _init_weight((hidden_dim, embed_dim), s_out, device=device, dtype=dtype, gen=gen)
            else:
                s_in = 1.0 / math.sqrt(float(2 * embed_dim))
                s_out = 1.0 / math.sqrt(float(2 * hidden_dim))
                self.w_in_real = _init_weight((embed_dim, hidden_dim), s_in, device=device, dtype=dtype, gen=gen)
                self.w_in_imag = _init_weight((embed_dim, hidden_dim), s_in, device=device, dtype=dtype, gen=gen)
                self.gate_scale = nn.Parameter(torch.ones(hidden_dim, device=device, dtype=dtype))
                self.gate_bias = nn.Parameter(torch.zeros(hidden_dim, device=device, dtype=dtype))
                self.w_out_real = _init_weight((hidden_dim, embed_dim), s_out, device=device, dtype=dtype, gen=gen)
                self.w_out_imag = _init_weight((hidden_dim, embed_dim), s_out, device=device, dtype=dtype, gen=gen)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.spin == 0:
                if x.ndim == 3:
                    val = torch.matmul(x, self.w_val)
                    gate = F.silu(torch.matmul(x, self.w_gate) + self.b_gate)
                    return torch.matmul(val * gate, self.w_out)
                # [B, M, C, 2] with spin=0: apply real gated FFN along C on both real components.
                xr, xi = x[..., 0], x[..., 1]
                hr = torch.matmul(xr, self.w_val) * F.silu(torch.matmul(xr, self.w_gate) + self.b_gate)
                hi = torch.matmul(xi, self.w_val) * F.silu(torch.matmul(xi, self.w_gate) + self.b_gate)
                return torch.stack((torch.matmul(hr, self.w_out), torch.matmul(hi, self.w_out)), dim=-1)

            u = _complex_linear(x, self.w_in_real, self.w_in_imag)  # [B, M, H, 2]
            # Gauge-invariant radial magnitude gate: commutes with e^{-i k alpha}!
            radius = torch.sqrt(u[..., 0].square() + u[..., 1].square() + self.eps)  # [B, M, H]
            gate = torch.sigmoid(radius * self.gate_scale[None, None, :] + self.gate_bias[None, None, :])
            h = u * gate.unsqueeze(-1)
            return _complex_linear(h, self.w_out_real, self.w_out_imag)

    class TorchAmrViTBlock(nn.Module):
        """Adaptive Multi-Resolution Spherical Vision Transformer block on dynamic `TokenizedField`.

        Applies pre-norm residual `TorchS2GaugeRoPEAttention` + equivariant gated FFN
        over variable token counts `M < N_fine` with exact adaptive spherical areas
        and optional exact global integral conservation (`conserve_integral=True` for `spin=0`).
        """

        def __init__(
            self,
            embed_dim: int,
            num_heads: int,
            *,
            spin: int = 0,
            mlp_ratio: float = 2.0,
            max_angle_rad: float | None = None,
            area_weighted: bool = True,
            num_geo_basis: int = 8,
            conserve_integral: bool = False,
            mode: str = "auto",
            block_size: int | None = None,
            device="cuda",
            dtype=None,
            seed: int = 0,
        ):
            super().__init__()
            embed_dim = _check_positive_int(embed_dim, "embed_dim", minimum=1, maximum=65536)
            num_heads = _check_positive_int(num_heads, "num_heads", minimum=1, maximum=embed_dim)
            if embed_dim % num_heads != 0:
                raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
            spin = _integer(spin, 0, 16, "spin")
            mlp_ratio = _check_finite_float(mlp_ratio, "mlp_ratio", low=0.0, strict_low=True)
            if not isinstance(conserve_integral, bool):
                raise ValueError("conserve_integral must be a bool")
            if conserve_integral and spin != 0:
                raise ValueError("conserve_integral=True is only defined for scalar spin=0 fields")

            dev = _resolve_device(device)
            dt = _resolve_dtype(dtype)
            gen = _make_generator(seed)
            hidden_dim = max(1, int(round(embed_dim * mlp_ratio)))

            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.spin = spin
            self.mlp_ratio = mlp_ratio
            self.hidden_dim = hidden_dim
            self.conserve_integral = conserve_integral

            if spin == 0:
                self.norm1 = nn.LayerNorm(embed_dim, device=dev, dtype=dt)
                self.norm2 = nn.LayerNorm(embed_dim, device=dev, dtype=dt)
            else:
                self.norm1 = _EquivariantComplexRMSNorm(embed_dim, device=dev, dtype=dt)
                self.norm2 = _EquivariantComplexRMSNorm(embed_dim, device=dev, dtype=dt)

            self.attn = TorchS2GaugeRoPEAttention(
                None,
                embed_dim,
                num_heads,
                spin=spin,
                max_angle_rad=max_angle_rad,
                area_weighted=area_weighted,
                num_geo_basis=num_geo_basis,
                mode=mode,
                block_size=block_size,
                device=dev,
                dtype=dt,
                seed=seed,
            )
            self.ffn = _EquivariantGatedFFN(
                embed_dim,
                hidden_dim,
                spin=spin,
                device=dev,
                dtype=dt,
                gen=gen,
            )

        @property
        def device(self) -> torch.device:
            return self.attn.device

        @property
        def dtype(self) -> torch.dtype:
            return self.attn.dtype

        def _apply_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
            if self.spin == 0 and x.ndim == 4:
                return torch.stack((norm(x[..., 0]), norm(x[..., 1])), dim=-1)
            return norm(x)

        def forward(
            self,
            x: torch.Tensor | TokenizedField,
            geom_or_tokenized: SphericalAttentionGeometry | TokenizedField | None = None,
            *,
            geom: SphericalAttentionGeometry | None = None,
            tokenized: TokenizedField | None = None,
            conserve_integral: bool | None = None,
        ) -> torch.Tensor:
            """Apply pre-norm S^2-Gauge-RoPE attention + equivariant gated FFN on dynamic tokens."""
            do_conserve = self.conserve_integral if conserve_integral is None else conserve_integral
            if not isinstance(do_conserve, bool):
                raise ValueError("conserve_integral must be a bool")
            if do_conserve and self.spin != 0:
                raise ValueError("conserve_integral=True is only defined for scalar spin=0 fields")

            squeeze_mode: str | None = None
            if isinstance(x, TokenizedField):
                tok = x
                if geom_or_tokenized is not None or tokenized is not None:
                    raise ValueError("pass geometry/tokenized only once when x is a TokenizedField")
                active_geom = geom if geom is not None else tok.to_attention_geometry()
                vals = np.array(tok.values, copy=True)
                if vals.ndim == 1:
                    if self.embed_dim != 1:
                        raise ValueError(f"1D TokenizedField requires embed_dim=1, got {self.embed_dim}")
                    x_t = torch.as_tensor(vals[None, :, None], device=self.device, dtype=self.dtype)
                    squeeze_mode = "1d"
                elif vals.ndim == 2:
                    x_t = torch.as_tensor(vals[None, :, :], device=self.device, dtype=self.dtype)
                    squeeze_mode = "2d"
                else:
                    x_t = torch.as_tensor(vals, device=self.device, dtype=self.dtype)
            else:
                if not isinstance(x, torch.Tensor):
                    raise TypeError("x must be a torch.Tensor or TokenizedField")
                x_t = x
                source = geom if geom is not None else (tokenized if tokenized is not None else geom_or_tokenized)
                if isinstance(source, TokenizedField):
                    active_geom = source.to_attention_geometry()
                elif isinstance(source, SphericalAttentionGeometry):
                    active_geom = source
                else:
                    raise TypeError("a TokenizedField or SphericalAttentionGeometry is required")

            if x_t.device != self.device or x_t.dtype != self.dtype:
                raise ValueError(
                    f"x device/dtype ({x_t.device}, {x_t.dtype}) must match module ({self.device}, {self.dtype})"
                )
            n_expected = active_geom.cell_count
            if x_t.ndim == 3:
                if self.spin != 0:
                    raise ValueError(
                        f"spin={self.spin} block requires 4D tangent-bundle tensor [B, N, C, 2]"
                    )
                if x_t.shape[0] < 1 or x_t.shape[1] != n_expected or x_t.shape[2] != self.embed_dim:
                    raise ValueError(
                        f"x must have shape [B, {n_expected}, {self.embed_dim}], got {tuple(x_t.shape)}"
                    )
            elif x_t.ndim == 4:
                if (
                    x_t.shape[0] < 1
                    or x_t.shape[1] != n_expected
                    or x_t.shape[2] != self.embed_dim
                    or x_t.shape[3] != 2
                ):
                    raise ValueError(
                        f"x must have shape [B, {n_expected}, {self.embed_dim}, 2], got {tuple(x_t.shape)}"
                    )
            else:
                raise ValueError(
                    f"x must be 3D [B, N, C] (spin=0) or 4D [B, N, C, 2], got shape {tuple(x_t.shape)}"
                )

            h = x_t + self.attn(self._apply_norm(self.norm1, x_t), geom=active_geom)
            out = h + self.ffn(self._apply_norm(self.norm2, h))

            if do_conserve:
                weights_np = active_geom.areas / float(np.sum(active_geom.areas))
                weights = torch.as_tensor(weights_np, device=out.device, dtype=out.dtype)
                dx = out - x_t
                if dx.ndim == 3:
                    mean_dx = (dx * weights[None, :, None]).sum(dim=1, keepdim=True)
                else:
                    mean_dx = (dx * weights[None, :, None, None]).sum(dim=1, keepdim=True)
                out = x_t + (dx - mean_dx)

            if squeeze_mode == "1d":
                return out[0, :, 0]
            if squeeze_mode == "2d":
                return out[0]
            return out

    return {
        "TorchS2GaugeRoPEAttention": TorchS2GaugeRoPEAttention,
        "TorchAmrViTBlock": TorchAmrViTBlock,
    }


def __getattr__(name: str):
    if name in ("TorchS2GaugeRoPEAttention", "TorchAmrViTBlock"):
        if not _TORCH_CLASSES:
            _TORCH_CLASSES.update(_build_torch_classes())
        return _TORCH_CLASSES[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CANONICAL_FRAME_POLICY",
    "ANTIPODAL_DOT_TOLERANCE",
    "SphericalAttentionGeometry",
    "TokenizedField",
    "ConservativeAmrTokenizer",
    "TorchS2GaugeRoPEAttention",
    "TorchAmrViTBlock",
]
