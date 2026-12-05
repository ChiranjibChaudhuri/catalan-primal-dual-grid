"""O(N log N) Multigrid Spherical Optimal Transport on Catalan DGGS meshes.

Provides strict host-only NumPy solvers (ZERO PyTorch, tinygrad, or SciPy
import at module import time) plus lazy PyTorch CUDA accelerators:

1. `BeckmannW1Solver` / `TorchBeckmannW1`:
   Isotropic spherical Earth Mover's Distance (W1) via exact linear-exact
   3-column weighted least-squares spherical tangent gradient G and its
   exact mass-adjoint divergence div(m) = -M^{-1} G^T (M m), solved by
   Adaptive Chambolle-Pock PDHG with pointwise 2D Euclidean ball projection,
   plus (default) neighbour-edge constraints |phi_j - phi_i| <= d_ij.
2. `BenamouBrenierW2Solver` / `TorchBenamouBrenierW2`:
   Dynamic spherical Wasserstein-2 (W2) Benamou-Brenier optimal transport
   on S^2 x [0, 1] using the exact isotropic Voronoi-Delaunay kinetic energy
   identity, Papadakis-Peyre-Oudet (2014) proximal splitting with exact
   vectorized depressed-cubic perspective prox, pure-NumPy/PyTorch FFT-based
   orthonormal 1D DCT-II / IDCT-II space-time decoupling, and batched
   `ConservativeMultigrid` / `TorchConservativeMultigrid` spherical Helmholtz
   V-cycle solves (with batched Jacobi-PCG fallback when no multigrid is given).
3. Earth-science utilities:
   - `spherical_wasserstein_barycenter`: sharp W2 Frechet mean preserving
     displaced storm cores without Euclidean bimodal smearing.
   - `otda_analysis`: Optimal Transport Data Assimilation returning the
     McCann geodesic analysis state at t = weight plus displacement diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np

from .amr import AmrFiniteVolumeTopology
from .dec import DecComplex
from .metric import FiniteVolumeTopology
from .multigrid import ConservativeMultigrid, SparseFiniteVolumeLevel


# ---------------------------------------------------------------------------
# Strict scalar / array validation helpers (reject bools everywhere)
# ---------------------------------------------------------------------------


def _check_positive_int(value, name: str, *, minimum: int = 1, maximum: int = 2**31 - 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    ival = int(value)
    if ival < minimum or ival > maximum:
        raise ValueError(f"{name} must lie in [{minimum}, {maximum}]")
    return ival


def _check_float(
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


def _check_units(units: str) -> str:
    if not isinstance(units, str) or units not in ("unit-sphere", "physical"):
        raise ValueError("units must be 'unit-sphere' or 'physical'")
    return units


def _validate_centers(centers: np.ndarray, expected_n: int) -> np.ndarray:
    if isinstance(centers, (bool, np.bool_)):
        raise ValueError("centers must be a numeric [N, 3] array")
    arr = np.asarray(centers)
    if arr.dtype == np.bool_ or arr.dtype.kind not in "fiu":
        raise ValueError("centers must contain numeric values")
    arr = arr.astype(np.float64, copy=True)
    if arr.shape != (expected_n, 3):
        raise ValueError(f"centers must have shape ({expected_n}, 3), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("centers must be finite")
    norms = np.linalg.norm(arr, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("centers must be unit vectors on S^2")
    arr /= norms[:, None]
    return arr


def _to_host_if_tensor(x):
    """Duck-type PyTorch-like tensor (CPU/CUDA, possibly requires_grad) to NumPy without importing torch."""
    if hasattr(x, "detach") and callable(x.detach):
        t = x.detach()
        if hasattr(t, "cpu") and callable(t.cpu):
            t = t.cpu()
        if hasattr(t, "numpy") and callable(t.numpy):
            return t.numpy()
    return x


def _validate_density(
    density: np.ndarray,
    areas: np.ndarray,
    name: str,
) -> tuple[np.ndarray, float]:
    if isinstance(density, (bool, np.bool_)):
        raise ValueError(f"{name} must be a numeric 1D density array")
    arr = np.asarray(density)
    if arr.dtype == np.bool_ or arr.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain numeric values")
    arr = arr.astype(np.float64, copy=False)
    if arr.ndim != 1 or arr.shape[0] != len(areas):
        raise ValueError(f"{name} must have shape ({len(areas)},), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    if float(np.min(arr)) < 0.0:
        raise ValueError(f"{name} must be non-negative everywhere")
    mass = float(np.dot(areas, arr))
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"{name} must have strictly positive spherical mass")
    return arr.copy(), mass


def _prepare_pair(
    mu: np.ndarray,
    nu: np.ndarray,
    areas: np.ndarray,
    *,
    normalize: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    if not isinstance(normalize, bool):
        raise ValueError("normalize must be a bool")
    mu_arr, mass_mu = _validate_density(mu, areas, "mu")
    nu_arr, mass_nu = _validate_density(nu, areas, "nu")
    if normalize:
        return mu_arr / mass_mu, nu_arr / mass_nu, 1.0
    rel_diff = abs(mass_mu - mass_nu) / max(mass_mu, mass_nu)
    if rel_diff > 1e-6:
        raise ValueError(
            f"unnormalized densities must have equal spherical mass (got {mass_mu:.6e} vs {mass_nu:.6e})"
        )
    mass_scale = 0.5 * (mass_mu + mass_nu)
    return mu_arr / mass_mu, nu_arr / mass_nu, mass_scale


def _warn_iteration_cap(where: str, max_iter: int, tol: float, primal: float, dual: float) -> None:
    """Warn that an iterative solver stopped at `max_iter` without meeting its stopping test."""
    warnings.warn(
        f"{where} reached max_iter={max_iter} without meeting tol={tol:g} "
        f"(primal residual {float(primal):.3e}, dual residual / gap {float(dual):.3e}); "
        "the result is not converged (result.converged is False)",
        RuntimeWarning,
        stacklevel=3,
    )


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class OptimalTransportResult:
    """Result container for spherical W1 (Beckmann) and dynamic W2 (Benamou-Brenier) solves.

    `converged` is True when the solver's stopping test was met (possibly on the last allowed
    iteration). A solve that returns at `max_iter` without meeting it sets `converged=False`
    and emits a `RuntimeWarning`; `iterations == max_iter` alone does not tell the two apart.
    """

    distance: float
    squared_distance: float
    iterations: int
    primal_residual: float
    dual_residual: float
    mass_error: float
    potential: np.ndarray | None = None
    momentum: np.ndarray | None = None
    trajectory: np.ndarray | None = None
    # W1 with edge constraints only: mass carried along each neighbour pair (edge_u -> edge_v positive).
    edge_flux: np.ndarray | None = None
    # True when the solver's own stopping test was met before (or at) max_iter.
    converged: bool = False


# ---------------------------------------------------------------------------
# Pure-NumPy O(K log K) orthonormal 1D DCT-II / IDCT-II via np.fft.rfft
# ---------------------------------------------------------------------------


def _dct2_numpy(x: np.ndarray) -> np.ndarray:
    """Orthonormal 1D DCT-II along axis 0 using pure NumPy `rfft` (zero SciPy)."""
    k_len = x.shape[0]
    if k_len == 1:
        return x.astype(np.float64, copy=True)
    v = np.concatenate((x[0::2], x[1::2][::-1]), axis=0)
    spec = np.fft.rfft(v, axis=0)
    m_half = k_len // 2
    if k_len % 2 == 0:
        tail = np.conj(spec[1:m_half][::-1])
    else:
        tail = np.conj(spec[1 : m_half + 1][::-1])
    full = np.concatenate((spec, tail), axis=0)
    m = np.arange(k_len, dtype=np.float64)
    phase = np.exp(-1j * math.pi * m / (2.0 * k_len))
    scale = np.full(k_len, math.sqrt(2.0 / k_len), dtype=np.float64)
    scale[0] = math.sqrt(1.0 / k_len)
    factor = (scale * phase).reshape((-1,) + (1,) * (x.ndim - 1))
    return np.real(full * factor)


def _idct2_numpy(y: np.ndarray) -> np.ndarray:
    """Orthonormal 1D IDCT-II (DCT-III) along axis 0 using pure NumPy `irfft` (zero SciPy)."""
    k_len = y.shape[0]
    if k_len == 1:
        return y.astype(np.float64, copy=True)
    scale = np.full(k_len, math.sqrt(2.0 / k_len), dtype=np.float64)
    scale[0] = math.sqrt(1.0 / k_len)
    ys = y * scale.reshape((-1,) + (1,) * (y.ndim - 1))
    m_half = k_len // 2
    coeffs = np.empty((m_half + 1,) + y.shape[1:], dtype=np.complex128)
    coeffs[0] = k_len * ys[0]
    extra_shape = (-1,) + (1,) * (y.ndim - 1)
    if k_len % 2 == 0:
        if m_half > 1:
            m = np.arange(1, m_half, dtype=np.float64)
            ph = np.exp(1j * math.pi * m / (2.0 * k_len)).reshape(extra_shape)
            coeffs[1:m_half] = (0.5 * k_len) * (ys[1:m_half] - 1j * ys[k_len - 1 : m_half : -1]) * ph
        coeffs[m_half] = (k_len / math.sqrt(2.0)) * ys[m_half]
    else:
        if m_half >= 1:
            m = np.arange(1, m_half + 1, dtype=np.float64)
            ph = np.exp(1j * math.pi * m / (2.0 * k_len)).reshape(extra_shape)
            coeffs[1 : m_half + 1] = (0.5 * k_len) * (
                ys[1 : m_half + 1] - 1j * ys[k_len - 1 : m_half : -1]
            ) * ph
    v = np.fft.irfft(coeffs, n=k_len, axis=0)
    out = np.empty_like(v)
    n_even = (k_len + 1) // 2
    out[0::2] = v[:n_even]
    out[1::2] = v[n_even:][::-1]
    return out


# ---------------------------------------------------------------------------
# Exact vectorized depressed-cubic proximal operator for J(rho, m) = m^2 / (2 rho)
# ---------------------------------------------------------------------------


def _prox_perspective_numpy(a: np.ndarray, b: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized proximal operator of gamma * m^2 / (2 * rho) for rho > 0.

    Solves:
        argmin_{rho >= 0, m}  gamma * m^2 / (2 * rho) + 0.5*(rho - a)^2 + 0.5*(m - b)^2

    Uses closed-form Cardano / Viete depressed-cubic root selection followed by
    two safeguarded Newton polishing steps, achieving ~1e-15 KKT accuracy in FP64
    and handling rho <= 0 / b == 0 without NaNs or Inf.
    """
    active = (a + (b * b) / (2.0 * gamma)) > 0.0
    rho = np.zeros_like(a, dtype=np.float64)
    m = np.zeros_like(b, dtype=np.float64)
    if not np.any(active):
        return rho, m

    aa = a[active]
    bb = b[active]
    small_b = np.abs(bb) <= 1e-15 * np.maximum(1.0, np.abs(aa) + gamma)
    r_act = np.empty_like(aa)
    if np.any(small_b):
        r_act[small_b] = np.maximum(aa[small_b], 0.0)

    nb = ~small_b
    if np.any(nb):
        c = aa[nb] + gamma
        d = 0.5 * gamma * bb[nb] * bb[nb]
        c3_27 = (c * c * c) / 27.0
        disc = d * (0.25 * d + c3_27)
        x = np.empty_like(c)

        pos = disc >= 0.0
        if np.any(pos):
            cp = c[pos]
            dp = d[pos]
            sq = np.sqrt(disc[pos])
            # Whenever disc >= 0 and d > 0, half_neg_q = 0.5*d + c^3/27 >= 0.25*d > 0 strictly.
            half_neg_q = 0.5 * dp + (cp * cp * cp) / 27.0
            u = np.cbrt(half_neg_q + sq)
            v = (cp * cp) / (9.0 * u)
            x[pos] = cp / 3.0 + u + v

        neg = ~pos
        if np.any(neg):
            cn = c[neg]
            dn = d[neg]
            # disc < 0 and d > 0 implies cn < 0 strictly.
            ac = -cn
            cos_th = np.clip(-1.0 + 13.5 * dn / (ac * ac * ac), -1.0, 1.0)
            th = np.arccos(cos_th)
            x[neg] = (ac / 3.0) * (2.0 * np.cos(th / 3.0) - 1.0)

        for _ in range(2):
            fval = (x - c) * x * x - d
            fder = x * (3.0 * x - 2.0 * c)
            x = np.maximum(x - fval / np.maximum(fder, 1e-30), gamma)

        r_act[nb] = np.maximum(x - gamma, 0.0)

    m_act = (r_act * bb) / (r_act + gamma)
    rho[active] = r_act
    m[active] = m_act
    return rho, m


# ---------------------------------------------------------------------------
# CSR helper for fast host matvecs
# ---------------------------------------------------------------------------


def _csr_reduce(offsets: np.ndarray, values: np.ndarray, *, axis: int = 0) -> np.ndarray:
    """Fast segment sum over CSR rows along `axis` (values.shape[axis] == nnz)."""
    n_rows = len(offsets) - 1
    axis = axis % values.ndim
    out_shape = values.shape[:axis] + (n_rows,) + values.shape[axis + 1 :]
    if n_rows == 0 or values.shape[axis] == 0:
        return np.zeros(out_shape, dtype=values.dtype)
    counts = np.diff(offsets)
    if np.all(counts > 0):
        return np.add.reduceat(values, offsets[:-1], axis=axis)
    out = np.zeros(out_shape, dtype=values.dtype)
    row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), counts)
    if axis == 0:
        np.add.at(out, row_ids, values)
    else:
        moved_out = np.moveaxis(out, axis, 0)
        moved_val = np.moveaxis(values, axis, 0)
        np.add.at(moved_out, row_ids, moved_val)
    return out


def _build_transpose_csr(
    n_rows: int,
    n_cols: int,
    offsets: np.ndarray,
    cols: np.ndarray,
    vals1: np.ndarray,
    vals2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact CSR transpose for paired operator (G1, G2)."""
    row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(offsets))
    order = np.argsort(cols, kind="stable")
    t_rows = cols[order]
    t_cols = row_ids[order]
    t_v1 = vals1[order]
    t_v2 = vals2[order]
    counts = np.bincount(t_rows, minlength=n_cols)
    t_off = np.zeros(n_cols + 1, dtype=np.int64)
    np.cumsum(counts, out=t_off[1:])
    return t_off, t_cols, t_v1, t_v2


def _extract_full_domain_csr(
    topology: FiniteVolumeTopology | AmrFiniteVolumeTopology | DecComplex,
    centers: np.ndarray | None,
    units: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract `(areas, centers, offsets, neighbors, conductances, radius)` from FV/AMR/DEC topology."""
    units = _check_units(units)
    if isinstance(topology, DecComplex):
        n = topology.vertex_count
        areas = topology.star0.copy()
        pts = topology.sites.copy() if centers is None else _validate_centers(centers, n)
        v0 = topology.edges[:, 0]
        v1 = topology.edges[:, 1]
        rows = np.concatenate((v0, v1))
        cols = np.concatenate((v1, v0))
        conds = np.concatenate((topology.star1, topology.star1))
        order = np.lexsort((cols, rows))
        rows_s = rows[order]
        neighbors = cols[order].astype(np.int64, copy=True)
        conductances = conds[order].astype(np.float64, copy=True)
        counts = np.bincount(rows_s, minlength=n)
        if not np.all(counts > 0):
            raise ValueError("DecComplex contains isolated vertices (zero degree)")
        offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        radius = topology.radius_meters if units == "physical" else 1.0
        return areas, pts, offsets, neighbors, conductances, radius

    if isinstance(topology, AmrFiniteVolumeTopology):
        n = topology.cell_count
        areas = topology.areas.copy()
        pts = topology.sites.copy() if centers is None else _validate_centers(centers, n)
        offsets = topology.offsets.astype(np.int64, copy=True)
        if not np.all(np.diff(offsets) > 0):
            raise ValueError("AmrFiniteVolumeTopology contains isolated cells (zero degree)")
        neighbors = topology.neighbors.astype(np.int64, copy=True)
        conductances = topology.conductances.astype(np.float64, copy=True)
        radius = topology.radius_meters if units == "physical" else 1.0
        return areas, pts, offsets, neighbors, conductances, radius

    if isinstance(topology, FiniteVolumeTopology):
        if centers is None:
            raise ValueError("centers [N, 3] on S^2 are required when constructing from FiniteVolumeTopology")
        n = topology.output_count
        if topology.input_count != n or not np.array_equal(
            topology.topology.indices[:, 0], np.arange(n, dtype=topology.topology.indices.dtype)
        ):
            raise ValueError("FiniteVolumeTopology must be full-domain self-aligned (indices[:, 0] == arange(N))")
        areas = topology.output_areas.copy()
        pts = _validate_centers(centers, n)
        degrees = topology.topology.degrees.astype(np.int64)
        if not np.all(degrees > 0):
            raise ValueError("FiniteVolumeTopology contains isolated cells (zero degree)")
        offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(degrees, out=offsets[1:])
        active = topology.active
        neighbors = topology.topology.indices[:, 1:][active].astype(np.int64)
        conductances = topology.conductances[active].astype(np.float64)
        radius = topology.radius_meters if units == "physical" else 1.0
        return areas, pts, offsets, neighbors, conductances, radius

    raise TypeError("FiniteVolumeTopology, AmrFiniteVolumeTopology, or DecComplex required")


def _extract_undirected_edges(
    topology: FiniteVolumeTopology | SparseFiniteVolumeLevel | AmrFiniteVolumeTopology | DecComplex,
    units: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract `(areas, u_idx, v_idx, d_e, l_e, c_e, radius)` for canonical undirected edges u < v."""
    units = _check_units(units)
    if isinstance(topology, DecComplex):
        areas = topology.star0.copy()
        u_idx = topology.edges[:, 0].astype(np.int64, copy=True)
        v_idx = topology.edges[:, 1].astype(np.int64, copy=True)
        if len(u_idx) == 0:
            raise ValueError("DecComplex must contain at least one undirected edge")
        d_e = topology.primal_lengths.astype(np.float64, copy=True)
        l_e = topology.dual_lengths.astype(np.float64, copy=True)
        c_e = topology.star1.astype(np.float64, copy=True)
        radius = topology.radius_meters if units == "physical" else 1.0
        return areas, u_idx, v_idx, d_e, l_e, c_e, radius

    if isinstance(topology, AmrFiniteVolumeTopology):
        n = topology.cell_count
        areas = topology.areas.copy()
        degrees = topology.degrees.astype(np.int64)
        if not np.all(degrees > 0):
            raise ValueError("AmrFiniteVolumeTopology contains isolated cells (zero degree)")
        row_ids = np.repeat(np.arange(n, dtype=np.int64), degrees)
        keep = row_ids < topology.neighbors
        u_idx = row_ids[keep].astype(np.int64, copy=True)
        v_idx = topology.neighbors[keep].astype(np.int64, copy=True)
        if len(u_idx) == 0:
            raise ValueError("AmrFiniteVolumeTopology must contain at least one undirected edge")
        d_e = topology.edge_distances[keep].astype(np.float64, copy=True)
        l_e = topology.dual_lengths[keep].astype(np.float64, copy=True)
        c_e = topology.conductances[keep].astype(np.float64, copy=True)
        radius = topology.radius_meters if units == "physical" else 1.0
        return areas, u_idx, v_idx, d_e, l_e, c_e, radius

    if isinstance(topology, FiniteVolumeTopology):
        n = topology.output_count
        if topology.input_count != n or not np.array_equal(
            topology.topology.indices[:, 0], np.arange(n, dtype=topology.topology.indices.dtype)
        ):
            raise ValueError("FiniteVolumeTopology must be full-domain self-aligned (indices[:, 0] == arange(N))")
        areas = topology.output_areas.copy()
        degrees = topology.topology.degrees.astype(np.int64)
        if not np.all(degrees > 0):
            raise ValueError("FiniteVolumeTopology contains isolated cells (zero degree)")
        row_ids = np.repeat(np.arange(n, dtype=np.int64), degrees)
        active = topology.active
        nbrs = topology.topology.indices[:, 1:][active].astype(np.int64)
        dists = topology.edge_distances[active].astype(np.float64)
        lens = topology.dual_lengths[active].astype(np.float64)
        conds = topology.conductances[active].astype(np.float64)
        keep = row_ids < nbrs
        u_idx = row_ids[keep].copy()
        v_idx = nbrs[keep].copy()
        if len(u_idx) == 0:
            raise ValueError("FiniteVolumeTopology must contain at least one undirected edge")
        d_e = dists[keep].copy()
        l_e = lens[keep].copy()
        c_e = conds[keep].copy()
        radius = topology.radius_meters if units == "physical" else 1.0
        return areas, u_idx, v_idx, d_e, l_e, c_e, radius

    if isinstance(topology, SparseFiniteVolumeLevel):
        n = topology.n
        areas = topology.areas.copy()
        degrees = np.diff(topology.offsets).astype(np.int64)
        if not np.all(degrees > 0):
            raise ValueError("SparseFiniteVolumeLevel contains isolated cells (zero degree)")
        row_ids = np.repeat(np.arange(n, dtype=np.int64), degrees)
        keep = row_ids < topology.indices
        u_idx = row_ids[keep].astype(np.int64, copy=True)
        v_idx = topology.indices[keep].astype(np.int64, copy=True)
        if len(u_idx) == 0:
            raise ValueError("SparseFiniteVolumeLevel must contain at least one undirected edge")
        c_e = topology.conductances[keep].astype(np.float64, copy=True)
        if np.any(c_e <= 0.0):
            raise ValueError("SparseFiniteVolumeLevel conductances must be strictly positive for Benamou-Brenier W2")
        # Construct consistent edge lengths satisfying l_e / d_e == c_e and sum_e 0.5*d_e*l_e == sum_i A_i.
        # Notice kinetic energy d_e * l_e * (F_e / l_e)^2 / rho_e == (1 / c_e) * F_e^2 / rho_e is exact!
        deg_f = degrees.astype(np.float64)
        diamond_area = areas[u_idx] / deg_f[u_idx] + areas[v_idx] / deg_f[v_idx]
        l_e = np.sqrt(2.0 * diamond_area * c_e)
        d_e = np.sqrt(2.0 * diamond_area / c_e)
        radius = topology.radius if units == "physical" else 1.0
        return areas, u_idx, v_idx, d_e, l_e, c_e, radius

    raise TypeError(
        "FiniteVolumeTopology, SparseFiniteVolumeLevel, AmrFiniteVolumeTopology, or DecComplex required"
    )


# ---------------------------------------------------------------------------
# 1. Host-only Isotropic Spherical Beckmann W1 Solver
# ---------------------------------------------------------------------------


class BeckmannW1Solver:
    """Host-only isotropic spherical Beckmann W1 (Earth Mover's Distance) solver.

    Builds an orthonormal 2D tangent frame `(t1, t2)` at every cell center and
    the exact 3-column weighted least-squares spherical tangent gradient
    `G: R^N -> R^{N x 2}` (exact to machine precision on constants and all
    smooth linear ambient functions `phi(x) = a . x`) together with its exact
    mass-adjoint divergence `div(m) = -M^{-1} G^T (M m)`.

    Solves the Kantorovich-Beckmann saddle-point problem via Adaptive
    Chambolle-Pock PDHG with O(N) sparse CSR matvecs and pointwise 2D Euclidean
    ball projection.

    The least-squares gradient `G` cannot see patterns that alternate around a
    cell, so on its own the dual constraint `|G phi|_i <= 1` leaves the
    potential unbounded along those modes and over-estimates W1 for fields
    with grid-scale structure (point masses, blobs narrower than about one
    cell). With `edge_constraints=True` (default) a second dual block
    `|phi_j - phi_i| <= d_ij` is imposed on every pair of neighbouring cells,
    with `d_ij` the geodesic distance between their centres. In primal terms
    the transport may also move mass along grid edges at cost `d_ij |f_ij|`,
    and the divergence constraint sums the cell and edge fluxes. The value
    never exceeds the old one nor the cell-graph transport cost, and for
    well-resolved fields the edge block is nearly inactive.
    `edge_constraints=False` reproduces the cell-only solver exactly.
    """

    def __init__(
        self,
        fv_topo_or_amr: FiniteVolumeTopology | AmrFiniteVolumeTopology | DecComplex,
        centers: np.ndarray | None = None,
        *,
        units: str = "unit-sphere",
        edge_constraints: bool = True,
    ):
        if not isinstance(edge_constraints, bool):
            raise ValueError("edge_constraints must be a bool")
        areas, pts, offsets, neighbors, conductances, radius = _extract_full_domain_csr(
            fv_topo_or_amr, centers, units
        )
        self.edge_constraints = edge_constraints
        self.units = units
        self.radius = float(radius)
        self.n = len(areas)
        self.areas = areas
        self.inv_areas = 1.0 / areas
        self.total_area = float(np.sum(areas))
        self.centers = pts

        # Deterministic orthonormal tangent frame (t1, t2) on S^2 at every cell.
        t1 = np.empty((self.n, 3), dtype=np.float64)
        t2 = np.empty((self.n, 3), dtype=np.float64)
        min_axis = np.argmin(np.abs(pts), axis=1)
        basis = np.zeros((self.n, 3), dtype=np.float64)
        basis[np.arange(self.n), min_axis] = 1.0
        t1 = basis - np.sum(basis * pts, axis=1, keepdims=True) * pts
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(pts, t1)
        t2 /= np.linalg.norm(t2, axis=1, keepdims=True)
        self.t1 = t1
        self.t2 = t2

        # Assemble exact 3-column WLS spherical tangent gradient G in CSR form.
        # On every cell i: phi(x_j) - phi(x_i) = g1*(x_j . t1) + g2*(x_j . t2) + kappa*(x_j . x_i - 1)
        # is exact for ALL linear ambient functions phi(x) = c + a . x while enforcing G(1) == 0.
        g_offsets = np.zeros(self.n + 1, dtype=np.int64)
        g_cols_list: list[int] = []
        g1_list: list[float] = []
        g2_list: list[float] = []

        for i in range(self.n):
            a0, a1 = int(offsets[i]), int(offsets[i + 1])
            nb = neighbors[a0:a1]
            w = conductances[a0:a1]
            xi = pts[i]
            xj = pts[nb]
            d1 = xj @ t1[i]
            d2 = xj @ t2[i]
            dc = xj @ xi - 1.0
            scale_c = float(np.max(np.abs(dc)))
            solved = False
            if len(nb) >= 3 and scale_c > 1e-15:
                B3 = np.stack((d1, d2, dc / scale_c), axis=-1)
                BtW = B3.T * w[None, :]
                gram = BtW @ B3
                try:
                    C = np.linalg.solve(gram, BtW)[:2, :]
                    if np.isfinite(C).all():
                        solved = True
                except np.linalg.LinAlgError:
                    solved = False
            if not solved:
                B2 = np.stack((d1, d2), axis=-1)
                BtW = B2.T * w[None, :]
                C = np.linalg.pinv(BtW @ B2) @ BtW

            # Diagonal entry for phi_i (negative sum of neighbor weights -> G(1) == 0 identically).
            g_cols_list.append(i)
            g1_list.append(-float(np.sum(C[0])))
            g2_list.append(-float(np.sum(C[1])))
            for k in range(len(nb)):
                g_cols_list.append(int(nb[k]))
                g1_list.append(float(C[0, k]))
                g2_list.append(float(C[1, k]))
            g_offsets[i + 1] = len(g_cols_list)

        self._g_offsets = g_offsets
        self._g_cols = np.asarray(g_cols_list, dtype=np.int64)
        self._g1_vals = np.asarray(g1_list, dtype=np.float64)
        self._g2_vals = np.asarray(g2_list, dtype=np.float64)

        # Build exact CSR transpose for fast O(N) mass-adjoint divergence div(m) = -M^{-1} G^T (M m).
        (
            self._gt_offsets,
            self._gt_cols,
            self._gt1_vals,
            self._gt2_vals,
        ) = _build_transpose_csr(
            self.n, self.n, self._g_offsets, self._g_cols, self._g1_vals, self._g2_vals
        )

        # Undirected neighbour pairs u < v (union of both CSR directions) for the edge block
        # (E phi)_e = (phi_v - phi_u) / d_e, with dual constraint |E phi|_e <= 1. The edge
        # inner product weight w_e = A_u / deg_u + A_v / deg_v only preconditions the PDHG.
        row_ids = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(offsets))
        pairs = np.unique(
            np.stack((np.minimum(row_ids, neighbors), np.maximum(row_ids, neighbors)), axis=1), axis=0
        )
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        self.edge_u = pairs[:, 0].copy()
        self.edge_v = pairs[:, 1].copy()
        self.num_edges = len(self.edge_u)
        pu = pts[self.edge_u]
        pv = pts[self.edge_v]
        self.edge_lengths = 2.0 * np.arctan2(np.linalg.norm(pv - pu, axis=1), np.linalg.norm(pv + pu, axis=1))
        if edge_constraints and (self.num_edges == 0 or not np.all(self.edge_lengths > 0.0)):
            raise ValueError("neighbouring cells must have distinct centers (positive geodesic edge lengths)")
        deg = np.diff(offsets).astype(np.float64)
        self.edge_weights = areas[self.edge_u] / deg[self.edge_u] + areas[self.edge_v] / deg[self.edge_v]
        with np.errstate(divide="ignore"):
            self._inv_edge_lengths = 1.0 / self.edge_lengths

        # Estimate exact operator norm ||K||_{M -> M x W} via deterministic power iteration, where
        # K = G (cell block only) or K = (G; E) (stacked cell and edge blocks).
        self.operator_norm = self._estimate_operator_norm()

    def edge_gradient(self, phi: np.ndarray) -> np.ndarray:
        """Apply the edge difference quotient `(E phi)_e = (phi_v - phi_u) / d_e` -> `[num_edges]`."""
        p = np.asarray(phi, dtype=np.float64)
        if p.shape != (self.n,):
            raise ValueError(f"phi must have shape ({self.n},)")
        return (p[self.edge_v] - p[self.edge_u]) * self._inv_edge_lengths

    def edge_divergence(self, q: np.ndarray) -> np.ndarray:
        """Apply the M/W-adjoint edge divergence `div_E(q) = -M^{-1} E^T W q` -> `[N]`."""
        qv = np.asarray(q, dtype=np.float64)
        if qv.shape != (self.num_edges,):
            raise ValueError(f"q must have shape ({self.num_edges},)")
        t = self.edge_weights * qv * self._inv_edge_lengths
        return (
            np.bincount(self.edge_u, weights=t, minlength=self.n)
            - np.bincount(self.edge_v, weights=t, minlength=self.n)
        ) * self.inv_areas

    def _estimate_operator_norm(self, n_iter: int = 50) -> float:
        rng = np.random.default_rng(0)
        v = rng.normal(size=self.n)
        v -= float(np.dot(self.areas, v)) / self.total_area
        v_norm = math.sqrt(float(np.dot(self.areas, v * v)))
        if v_norm <= 0.0:
            return 1.0
        v /= v_norm
        lam = 1.0
        for _ in range(n_iter):
            gv = self.gradient(v)
            w = -self.divergence(gv)
            if self.edge_constraints:
                w = w - self.edge_divergence(self.edge_gradient(v))
            lam = math.sqrt(float(np.dot(self.areas, w * w)))
            if lam <= 1e-30:
                return 1.0
            v = w / lam
        # Safety margin of 1% to guarantee strict tau * sigma * ||G||^2 < 1.
        return 1.01 * math.sqrt(lam)

    def gradient(self, phi: np.ndarray) -> np.ndarray:
        """Apply unit-sphere tangent gradient `G phi` -> `[N, 2]`."""
        p = np.asarray(phi, dtype=np.float64)
        if p.shape != (self.n,):
            raise ValueError(f"phi must have shape ({self.n},)")
        gathered = p[self._g_cols]
        g1 = _csr_reduce(self._g_offsets, self._g1_vals * gathered)
        g2 = _csr_reduce(self._g_offsets, self._g2_vals * gathered)
        return np.stack((g1, g2), axis=-1)

    def divergence(self, m: np.ndarray) -> np.ndarray:
        """Apply exact M-adjoint divergence `div(m) = -M^{-1} G^T (M m)` -> `[N]`."""
        mv = np.asarray(m, dtype=np.float64)
        if mv.shape != (self.n, 2):
            raise ValueError(f"m must have shape ({self.n}, 2)")
        am1 = self.areas * mv[:, 0]
        am2 = self.areas * mv[:, 1]
        terms = self._gt1_vals * am1[self._gt_cols] + self._gt2_vals * am2[self._gt_cols]
        return -_csr_reduce(self._gt_offsets, terms) * self.inv_areas

    def solve(
        self,
        mu: np.ndarray,
        nu: np.ndarray,
        *,
        max_iter: int = 4000,
        tol: float = 1e-4,
        normalize: bool = True,
        return_fields: bool = True,
    ) -> OptimalTransportResult:
        """Compute isotropic spherical W1 distance between non-negative densities `mu` and `nu`."""
        max_iter = _check_positive_int(max_iter, "max_iter", minimum=1)
        tol = _check_float(tol, "tol", low=0.0, strict_low=True)
        if not isinstance(return_fields, bool):
            raise ValueError("return_fields must be a bool")
        mu_n, nu_n, mass_scale = _prepare_pair(mu, nu, self.areas, normalize=normalize)

        diff = mu_n - nu_n
        diff_norm = math.sqrt(float(np.dot(self.areas, diff * diff)))
        if diff_norm <= 1e-15:
            return OptimalTransportResult(
                distance=0.0,
                squared_distance=0.0,
                iterations=0,
                converged=True,
                primal_residual=0.0,
                dual_residual=0.0,
                mass_error=0.0,
                potential=np.zeros(self.n, dtype=np.float64) if return_fields else None,
                momentum=np.zeros((self.n, 2), dtype=np.float64) if return_fields else None,
                trajectory=None,
                edge_flux=(
                    np.zeros(self.num_edges, dtype=np.float64)
                    if return_fields and self.edge_constraints
                    else None
                ),
            )

        # Adaptive Chambolle-Pock PDHG on:
        #   min_{m,q} max_phi  sum_i A_i ||m_i||_2 + sum_e w_e |q_e| + <phi, mu - nu - div(m) - div_E(q)>_M
        # (the edge flux q and div_E only when edge_constraints=True).
        # Primal prox for ||m_i||_2 uses Moreau's identity with 2D Euclidean ball projection:
        #   m^{k+1} = z - tau * proj_{||.||_2 <= 1}(z / tau),   z = m^k - tau * G phi^k,
        # and likewise for q with the interval [-1, 1] in place of the unit ball.
        edges = self.edge_constraints
        l_g = self.operator_norm
        prod_ts = 0.98 / (l_g * l_g)
        # Scale initial step ratio to balance ||phi||_M ~ O(1) vs ||m||_M ~ O(diff_norm).
        ratio = max(1e-2, min(1e2, 0.5 / max(diff_norm, 1e-3)))
        tau = math.sqrt(prod_ts / ratio)
        sigma = prod_ts / tau
        adapt_alpha = 0.5

        m = np.zeros((self.n, 2), dtype=np.float64)
        phi = np.zeros(self.n, dtype=np.float64)
        g_phi = np.zeros((self.n, 2), dtype=np.float64)
        div_m = np.zeros(self.n, dtype=np.float64)
        q = np.zeros(self.num_edges, dtype=np.float64)
        e_phi = np.zeros(self.num_edges, dtype=np.float64)

        p_res = float("inf")
        d_res = float("inf")
        iters_done = max_iter
        converged = False

        for it in range(1, max_iter + 1):
            # 1. Primal momentum step via pointwise 2D Euclidean ball projection (Moreau).
            z = m - tau * g_phi
            z_over_tau = z / tau
            zn = np.linalg.norm(z_over_tau, axis=-1, keepdims=True)
            proj_ball = z_over_tau / np.maximum(zn, 1.0)
            m_new = z - tau * proj_ball

            # 2. Over-relaxation & dual Kantorovich potential step.
            div_m_new = self.divergence(m_new)
            if edges:
                zq = q - tau * e_phi
                q_new = zq - tau * np.clip(zq / tau, -1.0, 1.0)
                div_m_new = div_m_new + self.edge_divergence(q_new)
            div_m_bar = 2.0 * div_m_new - div_m
            phi_new = phi + sigma * (diff - div_m_bar)
            phi_new -= float(np.dot(self.areas, phi_new)) / self.total_area
            g_phi_new = self.gradient(phi_new)
            if edges:
                e_phi_new = self.edge_gradient(phi_new)

            if it % 20 == 0 or it == max_iter:
                # Adaptive Goldstein step-size balancing (keeps tau * sigma = prod_ts).
                dm = m_new - m
                dphi = phi_new - phi
                dg = g_phi_new - g_phi
                ddiv = div_m_new - div_m
                rp_vec = dm / tau - dg
                rd_vec = dphi / sigma + ddiv
                rp_sq = float(np.sum(self.areas[:, None] * (rp_vec * rp_vec)))
                if edges:
                    rq_vec = (q_new - q) / tau - (e_phi_new - e_phi)
                    rp_sq += float(np.dot(self.edge_weights, rq_vec * rq_vec))
                rp_step = math.sqrt(rp_sq)
                rd_step = math.sqrt(float(np.dot(self.areas, rd_vec * rd_vec)))
                if rp_step > 1.5 * rd_step and adapt_alpha > 1e-3:
                    tau_new = min(tau / (1.0 - adapt_alpha), 1e2 * math.sqrt(prod_ts))
                    sigma = prod_ts / tau_new
                    tau = tau_new
                    adapt_alpha *= 0.92
                elif rd_step > 1.5 * rp_step and adapt_alpha > 1e-3:
                    tau_new = max(tau * (1.0 - adapt_alpha), 1e-2 * math.sqrt(prod_ts))
                    sigma = prod_ts / tau_new
                    tau = tau_new
                    adapt_alpha *= 0.92

                # Check physical primal/dual optimality criteria.
                p_res = math.sqrt(float(np.dot(self.areas, (div_m_new - diff) ** 2))) / diff_norm
                p_obj = float(np.dot(self.areas, np.linalg.norm(m_new, axis=-1)))
                d_obj = float(np.dot(self.areas, phi_new * diff))
                g_max = float(np.max(np.linalg.norm(g_phi_new, axis=-1)))
                if edges:
                    p_obj += float(np.dot(self.edge_weights, np.abs(q_new)))
                    g_max = max(g_max, float(np.max(np.abs(e_phi_new))))
                dual_viol = max(0.0, g_max - 1.0)
                gap = abs(p_obj - d_obj) / max(abs(p_obj), abs(d_obj), 1e-12)
                d_res = max(dual_viol, gap)

                m = m_new
                phi = phi_new
                g_phi = g_phi_new
                div_m = div_m_new
                if edges:
                    q = q_new
                    e_phi = e_phi_new

                if p_res <= tol and d_res <= tol:
                    iters_done = it
                    converged = True
                    break
            else:
                m = m_new
                phi = phi_new
                g_phi = g_phi_new
                div_m = div_m_new
                if edges:
                    q = q_new
                    e_phi = e_phi_new

        p_obj = float(np.dot(self.areas, np.linalg.norm(m, axis=-1)))
        d_obj = float(np.dot(self.areas, phi * diff))
        # Use strictly feasible dual scaling if max |G phi| > 1 (or max |E phi| > 1).
        g_max = float(np.max(np.linalg.norm(g_phi, axis=-1)))
        if edges:
            p_obj += float(np.dot(self.edge_weights, np.abs(q)))
            g_max = max(g_max, float(np.max(np.abs(e_phi))))
        d_feas = d_obj / max(g_max, 1.0)
        w1_unit = max(0.0, 0.5 * (p_obj + max(d_feas, 0.0)))
        w1_dist = w1_unit * self.radius * mass_scale
        mass_error = abs(float(np.dot(self.areas, div_m))) * mass_scale

        if not converged:
            _warn_iteration_cap("BeckmannW1Solver.solve", max_iter, tol, p_res, d_res)
        return OptimalTransportResult(
            distance=w1_dist,
            squared_distance=w1_dist * w1_dist,
            iterations=iters_done,
            converged=converged,
            primal_residual=float(p_res),
            dual_residual=float(d_res),
            mass_error=float(mass_error),
            potential=(phi * self.radius) if return_fields else None,
            momentum=(m * mass_scale) if return_fields else None,
            trajectory=None,
            edge_flux=(
                (self.edge_weights * q * self._inv_edge_lengths * mass_scale) if return_fields and edges else None
            ),
        )


# ---------------------------------------------------------------------------
# 2. Host-only Dynamic Spherical Benamou-Brenier W2 Solver
# ---------------------------------------------------------------------------


class BenamouBrenierW2Solver:
    """Host-only dynamic spherical Benamou-Brenier W2 optimal transport solver.

    Solves the dynamic fluid-mechanics formulation on S^2 x [0, 1]:
        W_2^2(mu, nu) = min_{rho, m} int_0^1 sum_e d_e l_e m_e(t)^2 / rho_e(t) dt
        s.t.  d_t rho + div_h m = 0,   rho(0) = mu,  rho(1) = nu,  rho >= 0

    using Papadakis-Peyre-Oudet (2014) primal-dual proximal splitting:
      - Exact vectorized depressed-cubic proximal operator for m^2 / (2 rho)
      - Exact space-time Neumann Poisson projection (-d_tt - L) phi = r via
        pure-NumPy orthonormal 1D DCT-II / IDCT-II (`np.fft.rfft`, zero SciPy)
      - Batched `ConservativeMultigrid` V-cycle solves across all K modes
        simultaneously (with batched Jacobi-PCG fallback when `multigrid=None`).
    """

    def __init__(
        self,
        fv_topo_or_level_or_amr: (
            FiniteVolumeTopology | SparseFiniteVolumeLevel | AmrFiniteVolumeTopology | DecComplex
        ),
        *,
        multigrid: ConservativeMultigrid | None = None,
        num_time_steps: int = 16,
        units: str = "unit-sphere",
    ):
        num_time_steps = _check_positive_int(num_time_steps, "num_time_steps", minimum=2, maximum=4096)
        areas, u_idx, v_idx, d_e, l_e, c_e, radius = _extract_undirected_edges(fv_topo_or_level_or_amr, units)

        if multigrid is not None:
            if not isinstance(multigrid, ConservativeMultigrid):
                raise TypeError("multigrid must be a ConservativeMultigrid instance or None")
            if multigrid.levels[0].n != len(areas):
                raise ValueError(
                    f"multigrid fine cell count ({multigrid.levels[0].n}) != topology cell count ({len(areas)})"
                )
            if not np.allclose(multigrid.levels[0].areas, areas, rtol=1e-6, atol=0.0):
                raise ValueError("multigrid fine areas disagree with topology areas")

        self.units = units
        self.radius = float(radius)
        self.n = len(areas)
        self.areas = areas
        self.inv_areas = 1.0 / areas
        self.total_area = float(np.sum(areas))
        self.num_time_steps = num_time_steps
        self.dt = 1.0 / float(num_time_steps)
        self.multigrid = multigrid

        # Canonical undirected oriented edges u_idx < v_idx.
        self.u_idx = u_idx
        self.v_idx = v_idx
        self.edge_distances = d_e
        self.dual_lengths = l_e
        self.conductances = c_e
        self.edge_weights = d_e * l_e  # Exact Voronoi-Delaunay isotropic KE weight d_e * l_e
        self.num_edges = len(u_idx)

        # Build cell-incident CSR edge table for O(N) vectorized divergence and I_rho^* adjoint.
        cell_all = np.concatenate((u_idx, v_idx))
        edge_all = np.concatenate((np.arange(self.num_edges, dtype=np.int64), np.arange(self.num_edges, dtype=np.int64)))
        sign_all = np.concatenate((np.ones(self.num_edges, dtype=np.float64), -np.ones(self.num_edges, dtype=np.float64)))
        order = np.argsort(cell_all, kind="stable")
        self._inc_edges = edge_all[order]
        self._inc_signs = sign_all[order]
        self._inc_l_signed = self._inc_signs * l_e[self._inc_edges]
        self._inc_dl = self.edge_weights[self._inc_edges]
        counts = np.bincount(cell_all, minlength=self.n)
        if not np.all(counts > 0):
            raise ValueError("topology contains isolated cells with no incident undirected edges")
        self._inc_offsets = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(counts, out=self._inc_offsets[1:])
        # Exact mesh-dependent squared operator bound ||(I_rho, I_m, I_pos)||^2 <= _op_norm_sq.
        self._op_norm_sq = max(
            1.0,
            1.0 + float(np.max(_csr_reduce(self._inc_offsets, 0.5 * self._inc_dl) * self.inv_areas)),
        )

        # Unit-sphere SparseFiniteVolumeLevel for fallback Jacobi-PCG and exact residual checks.
        if isinstance(fv_topo_or_level_or_amr, FiniteVolumeTopology):
            self._unit_level = SparseFiniteVolumeLevel.from_metric(fv_topo_or_level_or_amr, units="unit-sphere")
        elif isinstance(fv_topo_or_level_or_amr, (AmrFiniteVolumeTopology, DecComplex)):
            self._unit_level = fv_topo_or_level_or_amr.to_sparse_level(units="unit-sphere")
        else:
            lvl_in = fv_topo_or_level_or_amr
            self._unit_level = SparseFiniteVolumeLevel(
                lvl_in.areas.copy(),
                lvl_in.offsets.copy(),
                lvl_in.indices.copy(),
                lvl_in.conductances.copy(),
                radius=1.0,
            )

        # DCT-II eigenvalues of -d_tt^{Neumann}: lambda_m = 4 K^2 sin^2(pi m / (2 K)).
        k_arr = np.arange(num_time_steps, dtype=np.float64)
        self._dct_eigenvalues = 4.0 * (num_time_steps ** 2) * (np.sin(math.pi * k_arr / (2.0 * num_time_steps)) ** 2)

        # Pre-invert coarsest multigrid systems for all K DCT-II modes simultaneously.
        # Notice: beta_mg = mg.levels[0].radius ** 2 cancels R^2 identically so physical-unit
        # multigrid hierarchies solve the dimensionless unit-sphere Helmholtz operator cleanly!
        self._mg_beta = 1.0
        self._coarse_invs: np.ndarray | None = None
        if self.multigrid is not None:
            self._mg_beta = float(self.multigrid.levels[0].radius ** 2)
            self._coarse_invs = self._build_coarse_inverses(self._dct_eigenvalues)

    def _build_coarse_inverses(self, lambdas: np.ndarray) -> np.ndarray:
        assert self.multigrid is not None
        a_c = self.multigrid._coarse_areas
        a_stiff = self._mg_beta * self.multigrid._coarse_stiffness
        nc = len(a_c)
        m0 = np.diag(a_c)
        invs = np.empty((len(lambdas), nc, nc), dtype=np.float64)
        for k, lam in enumerate(lambdas.tolist()):
            sys_mat = lam * m0 + a_stiff
            if lam == 0.0:
                sc = float(np.mean(np.diag(sys_mat)))
                sys_mat = sys_mat + sc * np.outer(a_c, a_c) / float(np.dot(a_c, a_c))
            invs[k] = np.linalg.inv(sys_mat)
        return invs

    def divergence(self, m: np.ndarray) -> np.ndarray:
        """Apply finite-volume divergence `div_h(m)` to `[E]` or `[K, E]` -> `[N]` or `[K, N]`."""
        mv = np.asarray(m, dtype=np.float64)
        if mv.ndim == 1:
            if mv.shape != (self.num_edges,):
                raise ValueError(f"m must have shape ({self.num_edges},)")
            vals = mv[self._inc_edges] * self._inc_l_signed
            return _csr_reduce(self._inc_offsets, vals) * self.inv_areas
        if mv.ndim == 2 and mv.shape[1] == self.num_edges:
            vals = mv[:, self._inc_edges] * self._inc_l_signed[None, :]
            return _csr_reduce(self._inc_offsets, vals, axis=1) * self.inv_areas[None, :]
        raise ValueError(f"m must have shape ({self.num_edges},) or (K, {self.num_edges})")

    def gradient(self, phi: np.ndarray) -> np.ndarray:
        """Apply primal-edge gradient `(nabla_h phi)_e = (phi_v - phi_u) / d_e`."""
        p = np.asarray(phi, dtype=np.float64)
        if p.ndim == 1:
            if p.shape != (self.n,):
                raise ValueError(f"phi must have shape ({self.n},)")
            return (p[self.v_idx] - p[self.u_idx]) / self.edge_distances
        if p.ndim == 2 and p.shape[1] == self.n:
            return (p[:, self.v_idx] - p[:, self.u_idx]) / self.edge_distances[None, :]
        raise ValueError(f"phi must have shape ({self.n},) or (K, {self.n})")

    def kinetic_energy(
        self,
        trajectory: np.ndarray,
        momentum: np.ndarray,
        *,
        rho_floor: float | None = None,
    ) -> float:
        """Evaluate discrete isotropic Benamou-Brenier action R^2 * int_0^1 sum_e d_e l_e m_e^2 / rho_e dt."""
        if isinstance(trajectory, (bool, np.bool_)) or isinstance(momentum, (bool, np.bool_)):
            raise ValueError("trajectory and momentum must be numeric 2D arrays")
        rho_raw = np.asarray(trajectory)
        m_raw = np.asarray(momentum)
        if (
            rho_raw.dtype == np.bool_
            or rho_raw.dtype.kind not in "fiu"
            or m_raw.dtype == np.bool_
            or m_raw.dtype.kind not in "fiu"
        ):
            raise ValueError("trajectory and momentum must contain numeric values")
        rho_full = rho_raw.astype(np.float64, copy=False)
        m = m_raw.astype(np.float64, copy=False)
        if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] != self.num_edges:
            raise ValueError(f"momentum must have shape (K, {self.num_edges}) with K >= 1, got {m.shape}")
        k_steps = m.shape[0]
        if rho_full.ndim != 2 or rho_full.shape != (k_steps + 1, self.n):
            raise ValueError(f"trajectory must have shape ({k_steps + 1}, {self.n}), got {rho_full.shape}")
        if not np.isfinite(rho_full).all() or not np.isfinite(m).all():
            raise ValueError("trajectory and momentum must be finite")
        dt = 1.0 / float(k_steps)
        r_edge = 0.25 * (
            rho_full[:-1, self.u_idx]
            + rho_full[1:, self.u_idx]
            + rho_full[:-1, self.v_idx]
            + rho_full[1:, self.v_idx]
        )
        if rho_floor is None:
            r_max = float(np.max(r_edge)) if r_edge.size else 0.0
            floor = max(1e-6 * r_max, 1e-12)
        else:
            floor = _check_float(rho_floor, "rho_floor", low=0.0)
        valid = r_edge > floor
        ratio = np.where(valid, (m * m) / np.maximum(r_edge, 1e-30), 0.0)
        return float(dt * np.sum(self.edge_weights[None, :] * ratio) * (self.radius ** 2))

    def _prox_kinetic_energy(self, pr: np.ndarray, b_eff: np.ndarray, gamma: float) -> float:
        """Singularity-free action dt * sum d_e l_e * pr * (b_eff / (pr + gamma))^2 from prox optimality."""
        vel = b_eff / (pr + gamma)
        return float(self.dt * np.sum(self.edge_weights[None, :] * pr * (vel * vel)))

    def _v_cycle_batched(
        self,
        u: np.ndarray,
        b: np.ndarray,
        lam_row: np.ndarray,
        coarse_invs: np.ndarray,
        zero_modes: tuple[int, ...],
        level_idx: int = 0,
    ) -> np.ndarray:
        assert self.multigrid is not None
        mg = self.multigrid
        if level_idx == len(mg.levels) - 1:
            a_c = mg._coarse_areas
            rhs = a_c[:, None] * b
            a_sum = float(a_c.sum())
            for zm in zero_modes:
                rhs[:, zm] -= a_c * (float(np.sum(rhs[:, zm])) / a_sum)
            return np.einsum("kij,jk->ik", coarse_invs, rhs)

        lvl = mg.levels[level_idx]
        beta = self._mg_beta
        inv_diag = mg.omega / (lam_row - beta * lvl.diag_laplacian[:, None])
        for _ in range(mg.pre_smooth):
            res = b - (lam_row * u - beta * lvl.laplacian(u))
            u = u + inv_diag * res
        res = b - (lam_row * u - beta * lvl.laplacian(u))
        tr = mg.transfers[level_idx]
        res_c = tr.restrict(res)
        err_c = self._v_cycle_batched(
            np.zeros_like(res_c), res_c, lam_row, coarse_invs, zero_modes, level_idx + 1
        )
        u = u + tr.prolong(err_c)
        for _ in range(mg.post_smooth):
            res = b - (lam_row * u - beta * lvl.laplacian(u))
            u = u + inv_diag * res
        return u

    def _solve_helmholtz_batch(
        self,
        rhs_hat: np.ndarray,
        lambdas: np.ndarray,
        *,
        coarse_invs: np.ndarray | None = None,
        u0: np.ndarray | None = None,
        tol: float = 1e-11,
        max_cycles: int = 12,
        pcg_max_iter: int = 250,
    ) -> np.ndarray:
        """Solve `(lambda_k I - L_unit) u[:, k] = rhs_hat[:, k]` for all columns simultaneously."""
        b = rhs_hat.copy()
        zero_modes = tuple(int(k) for k in np.flatnonzero(lambdas == 0.0).tolist())
        for zm in zero_modes:
            b[:, zm] -= float(np.dot(self.areas, b[:, zm])) / self.total_area

        b_norm = float(np.linalg.norm(b))
        if b_norm == 0.0:
            return np.zeros_like(b)

        lam_row = lambdas[None, :]
        if self.multigrid is not None:
            invs = self._coarse_invs if coarse_invs is None else coarse_invs
            assert invs is not None
            u = np.zeros_like(b) if u0 is None else u0.copy()
            lv0 = self.multigrid.levels[0]
            beta = self._mg_beta
            for _ in range(max_cycles):
                u = self._v_cycle_batched(u, b, lam_row, invs, zero_modes, 0)
                res = b - (lam_row * u - beta * lv0.laplacian(u))
                if float(np.linalg.norm(res)) <= tol * b_norm:
                    break
            for zm in zero_modes:
                u[:, zm] -= float(np.dot(self.areas, u[:, zm])) / self.total_area
            return u

        # Matrix-free M-weighted batched Jacobi-PCG fallback when multigrid is None.
        # Normalize columns by ||b[:, k]||_2 so tiny perturbations never freeze on absolute floors.
        lv = self._unit_level
        col_norm = np.linalg.norm(b, axis=0)
        active_col = col_norm > 0.0
        col_scale = np.where(active_col, col_norm, 1.0)
        b_scaled = b / col_scale[None, :]
        areas_col = self.areas[:, None]
        rhs_m = areas_col * b_scaled
        if u0 is None:
            u = np.zeros_like(b_scaled)
        else:
            u = np.where(active_col[None, :], u0 / col_scale[None, :], 0.0)
        for zm in zero_modes:
            u[:, zm] -= float(np.dot(self.areas, u[:, zm])) / self.total_area

        def apply_sym(x: np.ndarray) -> np.ndarray:
            return areas_col * (lam_row * x - lv.laplacian(x))

        diag_m = areas_col * (lam_row - lv.diag_laplacian[:, None])
        valid_diag = diag_m > 0.0
        inv_diag = np.where(valid_diag, 1.0 / np.where(valid_diag, diag_m, 1.0), 0.0)

        r = rhs_m - apply_sym(u)
        for zm in zero_modes:
            r[:, zm] -= self.areas * (float(np.sum(r[:, zm])) / self.total_area)
        z = inv_diag * r
        for zm in zero_modes:
            z[:, zm] -= float(np.dot(self.areas, z[:, zm])) / self.total_area
        p = z.copy()
        rz = np.sum(r * z, axis=0)
        b_m_sq = np.sum(rhs_m * rhs_m, axis=0)
        tol2 = tol * tol

        for _ in range(pcg_max_iter):
            r_sq = np.sum(r * r, axis=0)
            active = active_col & (r_sq > tol2 * b_m_sq)
            if not bool(np.any(active)):
                break
            ap = apply_sym(p)
            pap = np.sum(p * ap, axis=0)
            valid_pap = active & (pap > 0.0)
            safe_pap = np.where(valid_pap, pap, 1.0)
            alpha = np.where(valid_pap, rz / safe_pap, 0.0)
            u = u + p * alpha[None, :]
            r = r - ap * alpha[None, :]
            for zm in zero_modes:
                r[:, zm] -= self.areas * (float(np.sum(r[:, zm])) / self.total_area)
            z = inv_diag * r
            for zm in zero_modes:
                z[:, zm] -= float(np.dot(self.areas, z[:, zm])) / self.total_area
            rz_new = np.sum(r * z, axis=0)
            valid_rz = active & (rz > 0.0)
            safe_rz = np.where(valid_rz, rz, 1.0)
            beta_cg = np.where(valid_rz, rz_new / safe_rz, 0.0)
            p = z + p * beta_cg[None, :]
            rz = rz_new

        for zm in zero_modes:
            u[:, zm] -= float(np.dot(self.areas, u[:, zm])) / self.total_area
        return u * np.where(active_col, col_scale, 0.0)[None, :]

    def _project_continuity(
        self,
        rho_int: np.ndarray,
        m: np.ndarray,
        mu: np.ndarray,
        nu: np.ndarray,
        *,
        phi_hat_warm: np.ndarray | None = None,
        cycles: int = 8,
        tol: float = 1e-11,
        pcg_max_iter: int = 250,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact orthogonal projection onto {d_t rho + div_h m = 0, rho(0)=mu, rho(1)=nu}."""
        k_steps = self.num_time_steps
        rho_full = np.empty((k_steps + 1, self.n), dtype=np.float64)
        rho_full[0] = mu
        rho_full[1:k_steps] = rho_int
        rho_full[k_steps] = nu
        rhs = (rho_full[1:] - rho_full[:-1]) / self.dt + self.divergence(m)
        rhs_hat = _dct2_numpy(rhs).T  # [N, K]
        phi_hat = self._solve_helmholtz_batch(
            rhs_hat,
            self._dct_eigenvalues,
            u0=phi_hat_warm,
            tol=tol,
            max_cycles=cycles,
            pcg_max_iter=pcg_max_iter,
        )
        phi = _idct2_numpy(phi_hat.T)  # [K, N]
        rho_out = rho_int + (phi[1:] - phi[:-1]) / self.dt
        m_out = m + self.gradient(phi)
        return rho_out, m_out, phi, phi_hat

    def _finalize_physical_trajectory(
        self,
        rho_int: np.ndarray,
        m: np.ndarray,
        mu: np.ndarray,
        nu: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project tiny numerical undershoots onto {rho >= 0, int rho = 1} and restore exact continuity."""
        k_steps = self.num_time_steps
        rho_full = np.empty((k_steps + 1, self.n), dtype=np.float64)
        rho_full[0] = mu
        rho_full[k_steps] = nu
        for k in range(1, k_steps):
            rk = np.maximum(rho_int[k - 1], 0.0)
            mk = float(np.dot(self.areas, rk))
            if mk > 0.0:
                rk *= 1.0 / mk
            else:
                t = k / float(k_steps)
                rk = (1.0 - t) * mu + t * nu
            rho_full[k] = rk

        # Restore exact continuity d_t rho + div_h m = 0 at fixed non-negative rho via K spatial Poisson solves.
        rhs = (rho_full[1:] - rho_full[:-1]) / self.dt + self.divergence(m)  # [K, N], exact zero-mean per k
        zeros_lam = np.zeros(k_steps, dtype=np.float64)
        invs_zero = self._build_coarse_inverses(zeros_lam) if self.multigrid is not None else None
        psi = self._solve_helmholtz_batch(
            rhs.T,
            zeros_lam,
            coarse_invs=invs_zero,
            tol=1e-12,
            max_cycles=35,
            pcg_max_iter=400,
        ).T
        m_clean = m + self.gradient(psi)
        return rho_full, m_clean

    def _interp_rho(self, rho_int: np.ndarray, b_rho: np.ndarray) -> np.ndarray:
        k_steps = self.num_time_steps
        rf = np.zeros((k_steps + 1, self.n), dtype=np.float64)
        rf[1:k_steps] = rho_int
        return (
            0.25
            * (
                rf[:-1, self.u_idx]
                + rf[1:, self.u_idx]
                + rf[:-1, self.v_idx]
                + rf[1:, self.v_idx]
            )
            + b_rho
        )

    def _interp_rho_adjoint(self, w_rho: np.ndarray) -> np.ndarray:
        ws = w_rho[:-1] + w_rho[1:]  # [K-1, E]
        vals = ws[:, self._inc_edges] * self._inc_dl[None, :]
        return 0.25 * _csr_reduce(self._inc_offsets, vals, axis=1) * self.inv_areas[None, :]

    def solve(
        self,
        mu: np.ndarray,
        nu: np.ndarray,
        *,
        max_iter: int = 300,
        tol: float = 1e-4,
        normalize: bool = True,
        return_fields: bool = True,
    ) -> OptimalTransportResult:
        """Compute dynamic spherical W2 distance, McCann geodesic trajectory, and momentum."""
        max_iter = _check_positive_int(max_iter, "max_iter", minimum=1)
        tol = _check_float(tol, "tol", low=0.0, strict_low=True)
        if not isinstance(return_fields, bool):
            raise ValueError("return_fields must be a bool")
        mu_n, nu_n, mass_scale = _prepare_pair(mu, nu, self.areas, normalize=normalize)

        k_steps = self.num_time_steps
        diff_norm = math.sqrt(float(np.dot(self.areas, (mu_n - nu_n) ** 2)))
        if diff_norm <= 1e-15:
            traj = np.broadcast_to(mu_n[None, :], (k_steps + 1, self.n)).copy() * mass_scale
            return OptimalTransportResult(
                distance=0.0,
                squared_distance=0.0,
                iterations=0,
                converged=True,
                primal_residual=0.0,
                dual_residual=0.0,
                mass_error=0.0,
                potential=np.zeros((k_steps, self.n), dtype=np.float64) if return_fields else None,
                momentum=np.zeros((k_steps, self.num_edges), dtype=np.float64) if return_fields else None,
                trajectory=traj if return_fields else None,
            )

        # Initialize on the continuity-projected linear displacement path.
        t_int = np.linspace(0.0, 1.0, k_steps + 1, dtype=np.float64)[1:-1, None]
        rho_int = (1.0 - t_int) * mu_n[None, :] + t_int * nu_n[None, :]
        m = np.zeros((k_steps, self.num_edges), dtype=np.float64)
        rho_int, m, phi, _ = self._project_continuity(rho_int, m, mu_n, nu_n, cycles=25, tol=1e-12)
        phi_hat_warm: np.ndarray | None = None

        rho_bar = rho_int.copy()
        m_bar = m.copy()
        w_rho = np.zeros((k_steps, self.num_edges), dtype=np.float64)
        w_m = np.zeros((k_steps, self.num_edges), dtype=np.float64)
        q_pos = np.zeros((k_steps - 1, self.n), dtype=np.float64)

        b_rho = np.zeros((k_steps, self.num_edges), dtype=np.float64)
        b_rho[0] = 0.25 * (mu_n[self.u_idx] + mu_n[self.v_idx])
        b_rho[k_steps - 1] = 0.25 * (nu_n[self.u_idx] + nu_n[self.v_idx])

        # Exact mesh-dependent operator bound: ||(I_rho, I_m, I_pos)||^2 <= self._op_norm_sq.
        prod_ts = 0.96 / self._op_norm_sq
        # Well-balanced initial step sizes for probability densities on S^2.
        tau = 0.06
        sigma = prod_ts / tau
        adapt_alpha = 0.4

        phi_opt = np.zeros((k_steps, self.n), dtype=np.float64)
        prev_w2 = float("inf")
        p_res = float("inf")
        d_res = float("inf")
        iters_done = max_iter
        converged = False

        for it in range(1, max_iter + 1):
            r_edge = self._interp_rho(rho_bar, b_rho)

            # Dual update for perspective functional J^* via Moreau + depressed-cubic prox.
            zr = w_rho + sigma * r_edge
            zm = w_m + sigma * m_bar
            b_eff = zm / sigma
            gamma = 1.0 / sigma
            pr, pm = _prox_perspective_numpy(zr / sigma, b_eff, gamma)
            w_rho_new = zr - sigma * pr
            w_m_new = zm - sigma * pm

            # Dual update for non-negativity indicator iota_{>= 0}^*.
            q_pos_new = np.minimum(q_pos + sigma * rho_bar, 0.0)

            # Primal step: adjoint I^* followed by warm-started DCT-II + Multigrid projection.
            adj_r = self._interp_rho_adjoint(w_rho_new) + q_pos_new
            cycles = 10 if (it % 20 == 0 or it == max_iter) else 4
            rho_new, m_new, phi, phi_hat_warm = self._project_continuity(
                rho_int - tau * adj_r,
                m - tau * w_m_new,
                mu_n,
                nu_n,
                phi_hat_warm=phi_hat_warm,
                cycles=cycles,
                tol=1e-11,
            )

            if it % 20 == 0 or it == max_iter:
                # Capture true Kantorovich/HJB potential BEFORE adaptive tau mutation.
                phi_opt = phi / tau

                # Exact dual-first Goldstein PDHG residuals:
                #   p = -du / tau,   d = -dw / sigma + K(u_bar - u_new).
                dr = rho_new - rho_int
                dm = m_new - m
                dwr = w_rho_new - w_rho
                dwm = w_m_new - w_m
                dq = q_pos_new - q_pos

                pr_r = -dr / tau
                pr_m = -dm / tau
                pr_norm = math.sqrt(
                    self.dt
                    * (
                        float(np.sum(self.areas[None, :] * (pr_r * pr_r)))
                        + float(np.sum(self.edge_weights[None, :] * (pr_m * pr_m)))
                    )
                )

                diff_r = rho_bar - rho_new
                diff_m = m_bar - m_new
                rf_d = np.zeros((k_steps + 1, self.n), dtype=np.float64)
                rf_d[1:k_steps] = diff_r
                ir_d = 0.25 * (
                    rf_d[:-1, self.u_idx]
                    + rf_d[1:, self.u_idx]
                    + rf_d[:-1, self.v_idx]
                    + rf_d[1:, self.v_idx]
                )
                du_r = -dwr / sigma + ir_d
                du_m = -dwm / sigma + diff_m
                du_q = -dq / sigma + diff_r
                du_norm = math.sqrt(
                    self.dt
                    * (
                        float(np.sum(self.edge_weights[None, :] * (du_r * du_r + du_m * du_m)))
                        + float(np.sum(self.areas[None, :] * (du_q * du_q)))
                    )
                )

                tau_old = tau
                sigma_old = sigma
                if pr_norm > 1.5 * du_norm and adapt_alpha > 1e-3:
                    tau_new = min(tau / (1.0 - adapt_alpha), 10.0)
                    sigma = prod_ts / tau_new
                    tau = tau_new
                    adapt_alpha *= 0.9
                elif du_norm > 1.5 * pr_norm and adapt_alpha > 1e-3:
                    tau_new = max(tau * (1.0 - adapt_alpha), 5e-3)
                    sigma = prod_ts / tau_new
                    tau = tau_new
                    adapt_alpha *= 0.9
                if phi_hat_warm is not None and tau != tau_old:
                    phi_hat_warm = phi_hat_warm * (tau / tau_old)

                # Monitor relative change in W2 distance and primal/dual step residuals.
                u_scale = max(
                    math.sqrt(
                        self.dt
                        * (
                            float(np.sum(self.areas[None, :] * (rho_new * rho_new)))
                            + float(np.sum(self.edge_weights[None, :] * (m_new * m_new)))
                        )
                    ),
                    1e-12,
                )
                w_scale = max(
                    math.sqrt(
                        self.dt
                        * (
                            float(np.sum(self.edge_weights[None, :] * (w_rho_new * w_rho_new + w_m_new * w_m_new)))
                            + float(np.sum(self.areas[None, :] * (q_pos_new * q_pos_new)))
                        )
                    ),
                    1e-12,
                )
                p_res = pr_norm / (u_scale / tau_old + w_scale)
                d_res = du_norm / (w_scale / sigma_old + u_scale)

                w2_cur = math.sqrt(max(self._prox_kinetic_energy(pr, b_eff, gamma), 0.0))
                rel_w2 = abs(w2_cur - prev_w2) / max(w2_cur, 1e-12)
                prev_w2 = w2_cur

                rho_bar = 2.0 * rho_new - rho_int
                m_bar = 2.0 * m_new - m
                rho_int, m = rho_new, m_new
                w_rho, w_m, q_pos = w_rho_new, w_m_new, q_pos_new

                if it >= 60 and p_res <= tol and d_res <= tol and rel_w2 <= tol:
                    iters_done = it
                    converged = True
                    break
            else:
                rho_bar = 2.0 * rho_new - rho_int
                m_bar = 2.0 * m_new - m
                rho_int, m = rho_new, m_new
                w_rho, w_m, q_pos = w_rho_new, w_m_new, q_pos_new

        # Final exact projection + singularity-free proximal action + non-negative mass-conserving cleanup.
        rho_int, m, _, _ = self._project_continuity(rho_int, m, mu_n, nu_n, cycles=30, tol=1e-12)
        r_edge_fin = self._interp_rho(rho_int, b_rho)
        b_eff_fin = (w_m + sigma * m) / sigma
        gamma_fin = 1.0 / sigma
        pr_fin, _ = _prox_perspective_numpy((w_rho + sigma * r_edge_fin) / sigma, b_eff_fin, gamma_fin)
        w2_sq_unit = self._prox_kinetic_energy(pr_fin, b_eff_fin, gamma_fin)

        rho_full, m_clean = self._finalize_physical_trajectory(rho_int, m, mu_n, nu_n)
        w2_sq = w2_sq_unit * (self.radius ** 2) * mass_scale
        w2_dist = math.sqrt(max(w2_sq, 0.0))

        masses = rho_full @ self.areas
        mass_error = float(np.max(np.abs(masses - 1.0))) * mass_scale
        cont_res = float(np.max(np.abs((rho_full[1:] - rho_full[:-1]) / self.dt + self.divergence(m_clean))))

        if not converged:
            _warn_iteration_cap("BenamouBrenierW2Solver.solve", max_iter, tol, p_res, d_res)
        return OptimalTransportResult(
            distance=w2_dist,
            squared_distance=w2_sq,
            iterations=iters_done,
            converged=converged,
            primal_residual=max(float(p_res), cont_res),
            dual_residual=float(d_res),
            mass_error=mass_error,
            potential=(phi_opt * (self.radius ** 2)) if return_fields else None,
            momentum=(m_clean * mass_scale) if return_fields else None,
            trajectory=(rho_full * mass_scale) if return_fields else None,
        )

    def _solve_star_barycenter(
        self,
        norm_densities: list[np.ndarray],
        weights: np.ndarray,
        *,
        max_iter: int = 300,
        tol: float = 1e-4,
    ) -> tuple[np.ndarray, dict]:
        """Exact joint star-graph Benamou-Brenier W2 barycenter for M >= 2 distributions."""
        m_cnt = len(norm_densities)
        k_steps = self.num_time_steps
        n = self.n
        e_cnt = self.num_edges
        dt = self.dt
        w_col = weights[:, None, None]  # [M, 1, 1]

        # Build exact 1D time eigendecomposition for the weighted mean mode (Dirichlet at t=0, Neumann at t=1):
        # T_DN has (2, -1) on row 0, (-1, 2, -1) interior, (-1, 1) on row K-1, scaled by 1/dt^2.
        t_dn = np.zeros((k_steps, k_steps), dtype=np.float64)
        for k in range(k_steps):
            t_dn[k, k] = 2.0 if k < k_steps - 1 else 1.0
            if k > 0:
                t_dn[k, k - 1] = -1.0
            if k < k_steps - 1:
                t_dn[k, k + 1] = -1.0
        t_dn /= dt * dt
        lam_dn, q_dn = np.linalg.eigh(t_dn)  # q_dn[:, m] are orthonormal eigenvectors
        lam_dn = np.maximum(lam_dn, 1e-12)
        invs_dn = self._build_coarse_inverses(lam_dn) if self.multigrid is not None else None

        mus = np.stack(norm_densities, axis=0)  # [M, N]

        def project_star(
            rho0: np.ndarray,
            rho_int: np.ndarray,
            mom: np.ndarray,
            warm_mean: np.ndarray | None = None,
            warm_diffs: list[np.ndarray | None] | None = None,
            cycles: int = 4,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
            # rho0: [N], rho_int: [M, K-1, N], mom: [M, K, E]
            rhs = np.empty((m_cnt, k_steps, n), dtype=np.float64)
            for j in range(m_cnt):
                rf = np.empty((k_steps + 1, n), dtype=np.float64)
                rf[0] = rho0
                rf[1:k_steps] = rho_int[j]
                rf[k_steps] = mus[j]
                rhs[j] = (rf[1:] - rf[:-1]) / dt + self.divergence(mom[j])

            # Decompose into weighted mean mode (T_DN) + M difference modes (T_NN via DCT-II).
            rhs_mean = np.tensordot(weights, rhs, axes=(0, 0))  # [K, N]
            rhs_diff = rhs - rhs_mean[None, :, :]  # [M, K, N]

            # Solve mean mode via T_DN eigendecomposition.
            rhs_mean_hat = (q_dn.T @ rhs_mean).T  # [N, K]
            phi_mean_hat = self._solve_helmholtz_batch(
                rhs_mean_hat, lam_dn, coarse_invs=invs_dn, u0=warm_mean, tol=1e-11, max_cycles=cycles
            )
            phi_mean = q_dn @ phi_mean_hat.T  # [K, N]

            # Solve each difference mode via DCT-II Neumann Helmholtz.
            phi_all = np.empty_like(rhs)
            next_diffs: list[np.ndarray] = []
            for j in range(m_cnt):
                rd_hat = _dct2_numpy(rhs_diff[j]).T  # [N, K]
                u0_j = None if warm_diffs is None else warm_diffs[j]
                pd_hat = self._solve_helmholtz_batch(
                    rd_hat, self._dct_eigenvalues, u0=u0_j, tol=1e-11, max_cycles=cycles
                )
                next_diffs.append(pd_hat)
                phi_all[j] = phi_mean + _idct2_numpy(pd_hat.T)

            phi0_mean = np.tensordot(weights, phi_all[:, 0, :], axes=(0, 0))  # [N]
            rho0_out = rho0 + phi0_mean / dt
            rho_int_out = rho_int + (phi_all[:, 1:, :] - phi_all[:, :-1, :]) / dt
            mom_out = np.empty_like(mom)
            for j in range(m_cnt):
                mom_out[j] = mom[j] + self.gradient(phi_all[j])
            return rho0_out, rho_int_out, mom_out, phi_mean_hat, next_diffs

        # Initialize from weighted Euclidean mean and project onto star continuity manifold.
        rho0 = np.tensordot(weights, mus, axes=(0, 0))
        t_int = np.linspace(0.0, 1.0, k_steps + 1, dtype=np.float64)[1:-1]
        rho_int = np.empty((m_cnt, k_steps - 1, n), dtype=np.float64)
        for j in range(m_cnt):
            rho_int[j] = (1.0 - t_int[:, None]) * rho0[None, :] + t_int[:, None] * mus[j][None, :]
        mom = np.zeros((m_cnt, k_steps, e_cnt), dtype=np.float64)
        rho0, rho_int, mom, _, _ = project_star(rho0, rho_int, mom, cycles=20)
        warm_mean: np.ndarray | None = None
        warm_diffs: list[np.ndarray | None] | None = None

        rho0_bar = rho0.copy()
        rho_int_bar = rho_int.copy()
        mom_bar = mom.copy()
        w_rho = np.zeros((m_cnt, k_steps, e_cnt), dtype=np.float64)
        w_m = np.zeros((m_cnt, k_steps, e_cnt), dtype=np.float64)
        q_pos0 = np.zeros(n, dtype=np.float64)
        q_pos = np.zeros((m_cnt, k_steps - 1, n), dtype=np.float64)

        b_end = np.zeros((m_cnt, e_cnt), dtype=np.float64)
        for j in range(m_cnt):
            b_end[j] = 0.25 * (mus[j, self.u_idx] + mus[j, self.v_idx])

        prod_ts = 0.94 / self._op_norm_sq
        tau = 0.08
        sigma = prod_ts / tau
        adapt_alpha = 0.35
        prev_obj = float("inf")
        iters_done = max_iter
        converged = False

        for it in range(1, max_iter + 1):
            q_pos0_new = np.minimum(q_pos0 + sigma * rho0_bar, 0.0)
            adj_r0 = q_pos0_new.copy()
            adj_r_int = np.empty_like(rho_int)
            w_rho_new = np.empty_like(w_rho)
            w_m_new = np.empty_like(w_m)
            q_pos_new = np.empty_like(q_pos)
            gamma = 1.0 / sigma
            step_obj = 0.0
            for j in range(m_cnt):
                rf = np.zeros((k_steps + 1, n), dtype=np.float64)
                rf[0] = rho0_bar
                rf[1:k_steps] = rho_int_bar[j]
                re = 0.25 * (
                    rf[:-1, self.u_idx]
                    + rf[1:, self.u_idx]
                    + rf[:-1, self.v_idx]
                    + rf[1:, self.v_idx]
                )
                re[k_steps - 1] += b_end[j]

                zr = w_rho[j] + sigma * re
                zm = w_m[j] + sigma * mom_bar[j]
                b_eff = zm / sigma
                pr, pm = _prox_perspective_numpy(zr / sigma, b_eff, gamma)
                w_rho_new[j] = zr - sigma * pr
                w_m_new[j] = zm - sigma * pm
                q_pos_new[j] = np.minimum(q_pos[j] + sigma * rho_int_bar[j], 0.0)

                adj_r_int[j] = self._interp_rho_adjoint(w_rho_new[j]) + q_pos_new[j]
                # Contribution of path j's k=0 slab to shared barycenter rho0 (weighted by w_j).
                vals0 = w_rho_new[j, 0, self._inc_edges] * self._inc_dl
                adj_r0 += weights[j] * (0.25 * _csr_reduce(self._inc_offsets, vals0) * self.inv_areas)
                if it % 20 == 0 or it == max_iter:
                    step_obj += float(weights[j]) * self._prox_kinetic_energy(pr, b_eff, gamma)

            cycles = 10 if (it % 20 == 0 or it == max_iter) else 4
            rho0_new, rho_int_new, mom_new, warm_mean, warm_diffs = project_star(
                rho0 - tau * adj_r0,
                rho_int - tau * adj_r_int,
                mom - tau * w_m_new,
                warm_mean=warm_mean,
                warm_diffs=warm_diffs,
                cycles=cycles,
            )
            if it % 20 == 0 or it == max_iter:
                dr0 = rho0_new - rho0
                dri = rho_int_new - rho_int
                dm = mom_new - mom
                pr_n = math.sqrt(
                    dt
                    * (
                        float(np.dot(self.areas, dr0 * dr0))
                        + float(np.sum(w_col * self.areas[None, None, :] * (dri * dri)))
                        + float(np.sum(w_col * self.edge_weights[None, None, :] * (dm * dm)))
                    )
                ) / tau
                dwr = w_rho_new - w_rho
                dwm = w_m_new - w_m
                dq0 = q_pos0_new - q_pos0
                dqi = q_pos_new - q_pos
                diff_r0 = rho0_bar - rho0_new
                diff_ri = rho_int_bar - rho_int_new
                diff_m = mom_bar - mom_new
                du_q0 = -dq0 / sigma + diff_r0
                du_sq_sum = float(np.dot(self.areas, du_q0 * du_q0))
                for j in range(m_cnt):
                    rf_d = np.zeros((k_steps + 1, n), dtype=np.float64)
                    rf_d[0] = diff_r0
                    rf_d[1:k_steps] = diff_ri[j]
                    ir_d = 0.25 * (
                        rf_d[:-1, self.u_idx]
                        + rf_d[1:, self.u_idx]
                        + rf_d[:-1, self.v_idx]
                        + rf_d[1:, self.v_idx]
                    )
                    du_rj = -dwr[j] / sigma + ir_d
                    du_mj = -dwm[j] / sigma + diff_m[j]
                    du_qj = -dqi[j] / sigma + diff_ri[j]
                    du_sq_sum += float(weights[j]) * (
                        float(np.sum(self.edge_weights[None, :] * (du_rj * du_rj + du_mj * du_mj)))
                        + float(np.sum(self.areas[None, :] * (du_qj * du_qj)))
                    )
                du_n = math.sqrt(dt * du_sq_sum)
                tau_old = tau
                if pr_n > 1.5 * du_n and adapt_alpha > 1e-3:
                    tau_new = min(tau / (1.0 - adapt_alpha), 5.0)
                    sigma = prod_ts / tau_new
                    tau = tau_new
                    adapt_alpha *= 0.9
                elif du_n > 1.5 * pr_n and adapt_alpha > 1e-3:
                    tau_new = max(tau * (1.0 - adapt_alpha), 1e-2)
                    sigma = prod_ts / tau_new
                    tau = tau_new
                    adapt_alpha *= 0.9
                if tau != tau_old:
                    sc_t = tau / tau_old
                    if warm_mean is not None:
                        warm_mean = warm_mean * sc_t
                    if warm_diffs is not None:
                        warm_diffs = [wd * sc_t for wd in warm_diffs]

                rel = abs(step_obj - prev_obj) / max(step_obj, 1e-12)
                prev_obj = step_obj
                rho0_bar = 2.0 * rho0_new - rho0
                rho_int_bar = 2.0 * rho_int_new - rho_int
                mom_bar = 2.0 * mom_new - mom
                rho0, rho_int, mom = rho0_new, rho_int_new, mom_new
                w_rho, w_m, q_pos, q_pos0 = w_rho_new, w_m_new, q_pos_new, q_pos0_new
                if it >= 80 and rel <= tol and pr_n < 1e-2:
                    iters_done = it
                    converged = True
                    break
            else:
                rho0_bar = 2.0 * rho0_new - rho0
                rho_int_bar = 2.0 * rho_int_new - rho_int
                mom_bar = 2.0 * mom_new - mom
                rho0, rho_int, mom = rho0_new, rho_int_new, mom_new
                w_rho, w_m, q_pos, q_pos0 = w_rho_new, w_m_new, q_pos_new, q_pos0_new

        bary = np.maximum(rho0, 0.0)
        b_mass = float(np.dot(self.areas, bary))
        if b_mass > 0.0:
            bary /= b_mass
        else:
            bary = np.tensordot(weights, mus, axes=(0, 0))
            b_mass = float(np.dot(self.areas, bary))
            if b_mass > 0.0:
                bary /= b_mass
        if not converged:
            _warn_iteration_cap("spherical_wasserstein_barycenter (star)", max_iter, tol, pr_n, rel)
        return bary, {
            "iterations": iters_done,
            "converged": converged,
            "barycenter_objective": prev_obj * (self.radius ** 2),
            "mass_error": abs(float(np.dot(self.areas, bary)) - 1.0),
        }


# ---------------------------------------------------------------------------
# 3. Earth-Science Utilities: Spherical Wasserstein Barycenter & OTDA
# ---------------------------------------------------------------------------


def spherical_wasserstein_barycenter(
    solver: BenamouBrenierW2Solver | "TorchBenamouBrenierW2",
    densities: list[np.ndarray] | tuple[np.ndarray, ...] | np.ndarray,
    weights: list[float] | tuple[float, ...] | np.ndarray | None = None,
    *,
    max_iter: int = 300,
    tol: float = 1e-4,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Compute the sharp spherical W2 Wasserstein barycenter of an ensemble of fields.

    Unlike the Euclidean mean (which smears displaced storm cores into a flat
    bimodal double peak), the spherical W2 Frechet mean translates and merges
    coherent structures along McCann geodesics, preserving peak sharpness.
    Each input is normalized to unit spherical mass first and the returned
    barycenter has unit mass, whatever the input masses (rescale it yourself
    if a different total is wanted).

    With `return_info=True` the info dict carries `iterations`, `barycenter_objective`,
    `mass_error` and `converged` (False, with a `RuntimeWarning`, when the iterative solve
    stopped at `max_iter` without meeting its stopping test).
    """
    if not isinstance(solver, (BenamouBrenierW2Solver, TorchBenamouBrenierW2)):
        raise TypeError("solver must be BenamouBrenierW2Solver or TorchBenamouBrenierW2")
    max_iter = _check_positive_int(max_iter, "max_iter", minimum=1)
    tol = _check_float(tol, "tol", low=0.0, strict_low=True)
    if not isinstance(return_info, bool):
        raise ValueError("return_info must be a bool")

    host_solver = solver.host_solver if isinstance(solver, TorchBenamouBrenierW2) else solver
    densities_host = _to_host_if_tensor(densities)
    if isinstance(densities_host, np.ndarray):
        if densities_host.ndim != 2:
            raise ValueError("densities ndarray must have shape [M, N]")
        density_list = [densities_host[i] for i in range(densities_host.shape[0])]
    elif isinstance(densities_host, (list, tuple)):
        density_list = list(densities_host)
    else:
        raise TypeError("densities must be a sequence or 2D array of [N] density fields")
    if len(density_list) < 1:
        raise ValueError("at least one density field is required")

    norm_densities: list[np.ndarray] = []
    masses: list[float] = []
    for idx, d in enumerate(density_list):
        arr, m_val = _validate_density(_to_host_if_tensor(d), host_solver.areas, f"densities[{idx}]")
        norm_densities.append(arr / m_val)
        masses.append(m_val)

    m_cnt = len(norm_densities)
    if weights is None:
        w = np.full(m_cnt, 1.0 / m_cnt, dtype=np.float64)
    else:
        weights_host = _to_host_if_tensor(weights)
        if isinstance(weights_host, (bool, np.bool_)):
            raise ValueError("weights must be numeric")
        w_raw = np.asarray(weights_host)
        if w_raw.dtype == np.bool_ or w_raw.dtype.kind not in "fiu":
            raise ValueError("weights must contain numeric values")
        w = w_raw.astype(np.float64, copy=True)
        if w.ndim != 1 or len(w) != m_cnt or not np.isfinite(w).all() or np.any(w < 0.0):
            raise ValueError("weights must be finite, non-negative, and match len(densities)")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError("weights must sum to a positive value")
        w /= w_sum

    # Prune zero-weight members so inactive ensemble entries are skipped.
    nz_idx = np.flatnonzero(w > 0.0)
    if len(nz_idx) < m_cnt:
        norm_densities = [norm_densities[int(i)] for i in nz_idx]
        w = w[nz_idx]
        w /= float(np.sum(w))
        m_cnt = len(norm_densities)

    if m_cnt == 1:
        bary = norm_densities[0].copy()
        info = {"iterations": 0, "barycenter_objective": 0.0, "mass_error": 0.0, "converged": True}
        return (bary, info) if return_info else bary

    # Short-circuit identical densities.
    ref = norm_densities[0]
    max_diff_norm = max(
        math.sqrt(float(np.dot(host_solver.areas, (d - ref) ** 2)))
        for d in norm_densities[1:]
    )
    if max_diff_norm <= 1e-15:
        bary = ref.copy()
        info = {"iterations": 0, "barycenter_objective": 0.0, "mass_error": 0.0, "converged": True}
        if m_cnt == 2:
            info["w2_distance"] = 0.0
        return (bary, info) if return_info else bary

    # Exact 2-member barycenter IS the McCann geodesic slice at t = w[1]!
    if m_cnt == 2:
        t_pos = float(w[1])
        if t_pos <= 0.0:
            bary = norm_densities[0].copy()
            info = {"iterations": 0, "barycenter_objective": 0.0, "mass_error": 0.0, "converged": True}
            return (bary, info) if return_info else bary
        if t_pos >= 1.0:
            bary = norm_densities[1].copy()
            info = {"iterations": 0, "barycenter_objective": 0.0, "mass_error": 0.0, "converged": True}
            return (bary, info) if return_info else bary

        res = solver.solve(norm_densities[0], norm_densities[1], max_iter=max_iter, tol=tol, normalize=True)
        assert res.trajectory is not None
        k_steps = host_solver.num_time_steps
        s = t_pos * k_steps
        k0 = int(math.floor(s))
        k1 = min(k0 + 1, k_steps)
        frac = s - k0
        bary = (1.0 - frac) * res.trajectory[k0] + frac * res.trajectory[k1]
        bary = np.maximum(bary, 0.0)
        b_mass = float(np.dot(host_solver.areas, bary))
        if b_mass > 0.0:
            bary /= b_mass
        else:
            bary = float(w[0]) * norm_densities[0] + float(w[1]) * norm_densities[1]
        # Exact W2 barycenter objective: w0 * (w1 * W2)^2 + w1 * (w0 * W2)^2 = w0 * w1 * W2^2.
        info = {
            "iterations": res.iterations,
            "converged": res.converged,
            "barycenter_objective": float(w[0] * w[1]) * res.squared_distance,
            "w2_distance": res.distance,
            "mass_error": abs(float(np.dot(host_solver.areas, bary)) - 1.0),
        }
        return (bary, info) if return_info else bary

    bary, info = host_solver._solve_star_barycenter(norm_densities, w, max_iter=max_iter, tol=tol)
    return (bary, info) if return_info else bary


def otda_analysis(
    solver: BenamouBrenierW2Solver | "TorchBenamouBrenierW2",
    background: np.ndarray,
    observation: np.ndarray,
    weight: float = 0.5,
    *,
    max_iter: int = 300,
    tol: float = 1e-4,
    normalize: bool = True,
) -> dict:
    """Optimal Transport Data Assimilation (OTDA) via McCann geodesic interpolation.

    Computes the dynamic W2 displacement geodesic from `background` (t=0) to
    `observation` (t=1) and evaluates the McCann geodesic analysis state at
    `t = weight` (0 = pure background, 1 = pure observation), returning the
    analysis field together with displacement and mass-conservation diagnostics.
    With `normalize=True` (default) both inputs are normalized to unit spherical
    mass and the analysis has unit mass; with `normalize=False` the inputs must
    have equal mass and the analysis keeps that mass.
    """
    if not isinstance(solver, (BenamouBrenierW2Solver, TorchBenamouBrenierW2)):
        raise TypeError("solver must be BenamouBrenierW2Solver or TorchBenamouBrenierW2")
    weight = _check_float(weight, "weight", low=0.0, high=1.0)
    max_iter = _check_positive_int(max_iter, "max_iter", minimum=1)
    tol = _check_float(tol, "tol", low=0.0, strict_low=True)
    if not isinstance(normalize, bool):
        raise ValueError("normalize must be a bool")

    host_solver = solver.host_solver if isinstance(solver, TorchBenamouBrenierW2) else solver
    res = solver.solve(background, observation, max_iter=max_iter, tol=tol, normalize=normalize, return_fields=True)
    assert res.trajectory is not None
    k_steps = host_solver.num_time_steps
    s = weight * k_steps
    k0 = int(math.floor(s))
    k1 = min(k0 + 1, k_steps)
    frac = s - k0
    analysis = (1.0 - frac) * res.trajectory[k0] + frac * res.trajectory[k1]
    analysis = np.maximum(analysis, 0.0)
    target_mass = float(np.dot(host_solver.areas, res.trajectory[0]))
    a_mass = float(np.dot(host_solver.areas, analysis))
    if a_mass > 0.0:
        analysis *= target_mass / a_mass
    mass_error = abs(float(np.dot(host_solver.areas, analysis)) - target_mass)

    # McCann geodesic distance identities: W2(bg, analysis) = weight * W2, W2(analysis, obs) = (1-weight) * W2.
    return {
        "analysis": analysis,
        "weight": weight,
        "w2_distance": res.distance,
        "background_to_analysis_distance": weight * res.distance,
        "analysis_to_observation_distance": (1.0 - weight) * res.distance,
        "mass_error": mass_error,
        "result": res,
    }


# ---------------------------------------------------------------------------
# 4. Lazy PyTorch CUDA Accelerators (strict host-only import isolation!)
# ---------------------------------------------------------------------------


def _resolve_torch_device_dtype(device, dtype):
    import torch

    if isinstance(device, torch.device):
        dev = device
    elif isinstance(device, str) and device.upper() == "CUDA":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            warnings.warn(
                "device='cuda' requested but CUDA is not available; falling back to CPU",
                RuntimeWarning,
                stacklevel=3,
            )
            dev = torch.device("cpu")
    elif isinstance(device, str) and device.upper() == "CPU":
        dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    if dtype is None:
        dt = torch.float64
    elif isinstance(dtype, torch.dtype):
        dt = dtype
    else:
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float64": torch.float64,
            "fp64": torch.float64,
        }
        if dtype not in mapping:
            raise ValueError(f"unsupported torch dtype for optimal transport: {dtype!r}")
        dt = mapping[dtype]
    return dev, dt


def _make_sparse_csr_quiet(crow_indices, col_indices, values, size: tuple[int, int]):
    import torch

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


def _convert_csr_tensor(mat, device, dtype):
    vals = mat.values().to(device=device, dtype=dtype)
    crow = mat.crow_indices().to(device=device)
    col = mat.col_indices().to(device=device)
    return _make_sparse_csr_quiet(crow, col, vals, tuple(mat.shape))


def _dct2_torch(x):
    """Orthonormal 1D DCT-II along axis 0 in PyTorch via `torch.fft.rfft`."""
    import torch

    k_len = x.shape[0]
    if k_len == 1:
        return x.clone()
    v = torch.cat((x[0::2], torch.flip(x[1::2], dims=(0,))), dim=0)
    spec = torch.fft.rfft(v, dim=0)
    m_half = k_len // 2
    if k_len % 2 == 0:
        tail = torch.conj(torch.flip(spec[1:m_half], dims=(0,)))
    else:
        tail = torch.conj(torch.flip(spec[1 : m_half + 1], dims=(0,)))
    full = torch.cat((spec, tail), dim=0)
    m = torch.arange(k_len, device=x.device, dtype=x.dtype)
    angle = -math.pi * m / (2.0 * k_len)
    phase = torch.complex(torch.cos(angle), torch.sin(angle))
    scale = torch.full((k_len,), math.sqrt(2.0 / k_len), device=x.device, dtype=x.dtype)
    scale[0] = math.sqrt(1.0 / k_len)
    factor = (phase * scale).reshape((-1,) + (1,) * (x.ndim - 1))
    return (full * factor).real


def _idct2_torch(y):
    """Orthonormal 1D IDCT-II along axis 0 in PyTorch via `torch.fft.irfft`."""
    import torch

    k_len = y.shape[0]
    if k_len == 1:
        return y.clone()
    scale = torch.full((k_len,), math.sqrt(2.0 / k_len), device=y.device, dtype=y.dtype)
    scale[0] = math.sqrt(1.0 / k_len)
    extra_shape = (-1,) + (1,) * (y.ndim - 1)
    ys = y * scale.reshape(extra_shape)
    m_half = k_len // 2
    cdtype = torch.complex128 if y.dtype == torch.float64 else torch.complex64
    coeffs = torch.empty((m_half + 1,) + tuple(y.shape[1:]), device=y.device, dtype=cdtype)
    coeffs[0] = (k_len * ys[0]).to(cdtype)
    if k_len % 2 == 0:
        if m_half > 1:
            m = torch.arange(1, m_half, device=y.device, dtype=y.dtype)
            ang = math.pi * m / (2.0 * k_len)
            ph = torch.complex(torch.cos(ang), torch.sin(ang)).reshape(extra_shape)
            ys_rev = torch.flip(ys[m_half + 1 :], dims=(0,))
            coeffs[1:m_half] = (0.5 * k_len) * torch.complex(ys[1:m_half], -ys_rev) * ph
        coeffs[m_half] = ((k_len / math.sqrt(2.0)) * ys[m_half]).to(cdtype)
    else:
        if m_half >= 1:
            m = torch.arange(1, m_half + 1, device=y.device, dtype=y.dtype)
            ang = math.pi * m / (2.0 * k_len)
            ph = torch.complex(torch.cos(ang), torch.sin(ang)).reshape(extra_shape)
            ys_rev = torch.flip(ys[m_half + 1 :], dims=(0,))
            coeffs[1 : m_half + 1] = (0.5 * k_len) * torch.complex(ys[1 : m_half + 1], -ys_rev) * ph
    v = torch.fft.irfft(coeffs, n=k_len, dim=0)
    out = torch.empty_like(v)
    n_even = (k_len + 1) // 2
    out[0::2] = v[:n_even]
    out[1::2] = torch.flip(v[n_even:], dims=(0,))
    return out


def _prox_perspective_torch(a, b, gamma: float):
    """Exact vectorized depressed-cubic proximal operator in PyTorch (CPU & CUDA)."""
    import torch

    active = (a + (b * b) / (2.0 * gamma)) > 0.0
    zero = torch.zeros_like(a)
    c = a + gamma
    d = 0.5 * gamma * b * b
    c3_27 = (c * c * c) / 27.0
    disc = d * (0.25 * d + c3_27)

    # Branch 1: disc >= 0 (Cardano, strictly positive radicand when active & b != 0).
    sq = torch.sqrt(torch.clamp(disc, min=0.0))
    hq = 0.5 * d + c3_27
    u_arg = torch.clamp(hq + sq, min=1e-30)
    u = torch.pow(u_arg, 1.0 / 3.0)
    x_pos = c / 3.0 + u + (c * c) / (9.0 * u)

    # Branch 2: disc < 0 (Viete, c < 0 strictly).
    ac = torch.clamp(-c, min=1e-30)
    cos_th = torch.clamp(-1.0 + 13.5 * d / (ac * ac * ac), min=-1.0, max=1.0)
    th = torch.acos(cos_th)
    x_neg = (ac / 3.0) * (2.0 * torch.cos(th / 3.0) - 1.0)

    x = torch.where(disc >= 0.0, x_pos, x_neg)
    for _ in range(2):
        fval = (x - c) * x * x - d
        fder = torch.clamp(x * (3.0 * x - 2.0 * c), min=1e-30)
        x = torch.clamp(x - fval / fder, min=gamma)

    small_b = b.abs() <= (1e-14 if a.dtype == torch.float64 else 1e-6) * torch.clamp(a.abs() + gamma, min=1.0)
    r_cand = torch.where(small_b, torch.clamp(a, min=0.0), torch.clamp(x - gamma, min=0.0))
    m_cand = (r_cand * b) / (r_cand + gamma)

    rho = torch.where(active, r_cand, zero)
    m = torch.where(active, m_cand, zero)
    return rho, m


class TorchBeckmannW1:
    """Lazy PyTorch CUDA/CPU accelerator for spherical Beckmann W1 optimal transport.

    Imports `torch` strictly inside `__init__` and methods, preserving complete
    host-only import isolation of `catalan_dggs_gpu.optimal_transport`.
    """

    def __init__(
        self,
        host_solver: BeckmannW1Solver,
        *,
        device="cuda",
        dtype=None,
    ):
        if not isinstance(host_solver, BeckmannW1Solver):
            raise TypeError("BeckmannW1Solver required")
        import torch

        dev, dt = _resolve_torch_device_dtype(device, dtype)
        self.host_solver = host_solver
        self.n = host_solver.n
        self.radius = host_solver.radius
        self.units = host_solver.units
        self.total_area = host_solver.total_area
        self.operator_norm = host_solver.operator_norm
        self._device = dev
        self._dtype = dt

        self.areas = torch.as_tensor(host_solver.areas.copy(), dtype=dt, device=dev)
        self.inv_areas = torch.as_tensor(host_solver.inv_areas.copy(), dtype=dt, device=dev)

        g_crow = torch.as_tensor(host_solver._g_offsets.copy(), dtype=torch.int64, device=dev)
        g_col = torch.as_tensor(host_solver._g_cols.copy(), dtype=torch.int64, device=dev)
        self._G1 = _make_sparse_csr_quiet(
            g_crow, g_col, torch.as_tensor(host_solver._g1_vals.copy(), dtype=dt, device=dev), (self.n, self.n)
        )
        self._G2 = _make_sparse_csr_quiet(
            g_crow, g_col, torch.as_tensor(host_solver._g2_vals.copy(), dtype=dt, device=dev), (self.n, self.n)
        )

        # Pre-bake mass-adjoint divergence matrices D_k = -M^{-1} G_k^T M so div(m) = D1 m1 + D2 m2.
        gt_crow = torch.as_tensor(host_solver._gt_offsets.copy(), dtype=torch.int64, device=dev)
        gt_col = torch.as_tensor(host_solver._gt_cols.copy(), dtype=torch.int64, device=dev)
        row_ids = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(host_solver._gt_offsets))
        scale = -host_solver.inv_areas[row_ids] * host_solver.areas[host_solver._gt_cols]
        d1_vals = host_solver._gt1_vals * scale
        d2_vals = host_solver._gt2_vals * scale
        self._D1 = _make_sparse_csr_quiet(
            gt_crow, gt_col, torch.as_tensor(d1_vals, dtype=dt, device=dev), (self.n, self.n)
        )
        self._D2 = _make_sparse_csr_quiet(
            gt_crow, gt_col, torch.as_tensor(d2_vals, dtype=dt, device=dev), (self.n, self.n)
        )

        # Edge block (shared with the host solver): E phi = (phi_v - phi_u) / d_e and its
        # adjoint divergence div_E(q) = -M^{-1} E^T W q, both as CSR matrices.
        self.edge_constraints = host_solver.edge_constraints
        self.num_edges = host_solver.num_edges
        self._E = None
        self._DE = None
        self.edge_weights = None
        if self.edge_constraints:
            n_e = self.num_edges
            e_off = np.arange(0, 2 * n_e + 1, 2, dtype=np.int64)
            e_cols = np.stack((host_solver.edge_u, host_solver.edge_v), axis=1).reshape(-1)
            inv_len = host_solver._inv_edge_lengths
            e_vals = np.stack((-inv_len, inv_len), axis=1).reshape(-1)
            self._E = _make_sparse_csr_quiet(
                torch.as_tensor(e_off, dtype=torch.int64, device=dev),
                torch.as_tensor(e_cols, dtype=torch.int64, device=dev),
                torch.as_tensor(e_vals, dtype=dt, device=dev),
                (n_e, self.n),
            )
            et_off, et_cols, et_vals, _ = _build_transpose_csr(n_e, self.n, e_off, e_cols, e_vals, e_vals)
            et_rows = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(et_off))
            de_vals = -host_solver.inv_areas[et_rows] * host_solver.edge_weights[et_cols] * et_vals
            self._DE = _make_sparse_csr_quiet(
                torch.as_tensor(et_off, dtype=torch.int64, device=dev),
                torch.as_tensor(et_cols, dtype=torch.int64, device=dev),
                torch.as_tensor(de_vals, dtype=dt, device=dev),
                (self.n, n_e),
            )
            self.edge_weights = torch.as_tensor(host_solver.edge_weights.copy(), dtype=dt, device=dev)

    @property
    def device(self):
        return self._device

    @property
    def dtype(self):
        return self._dtype

    def to(self, device=None, dtype=None) -> "TorchBeckmannW1":
        import torch

        if isinstance(device, torch.dtype):
            if dtype is not None:
                raise TypeError("dtype specified both positionally and by keyword")
            dtype = device
            device = None
        dev, dt = _resolve_torch_device_dtype(
            self._device if device is None else device,
            self._dtype if dtype is None else dtype,
        )
        self._device = dev
        self._dtype = dt
        self.areas = self.areas.to(device=dev, dtype=dt)
        self.inv_areas = self.inv_areas.to(device=dev, dtype=dt)
        self._G1 = _convert_csr_tensor(self._G1, dev, dt)
        self._G2 = _convert_csr_tensor(self._G2, dev, dt)
        self._D1 = _convert_csr_tensor(self._D1, dev, dt)
        self._D2 = _convert_csr_tensor(self._D2, dev, dt)
        if self.edge_constraints:
            self._E = _convert_csr_tensor(self._E, dev, dt)
            self._DE = _convert_csr_tensor(self._DE, dev, dt)
            self.edge_weights = self.edge_weights.to(device=dev, dtype=dt)
        return self

    def cpu(self) -> "TorchBeckmannW1":
        return self.to(device="cpu")

    def cuda(self) -> "TorchBeckmannW1":
        return self.to(device="cuda")

    def float(self) -> "TorchBeckmannW1":
        import torch

        return self.to(dtype=torch.float32)

    def double(self) -> "TorchBeckmannW1":
        import torch

        return self.to(dtype=torch.float64)

    def _gradient(self, phi):
        import torch

        p = phi.unsqueeze(-1)
        g1 = torch.sparse.mm(self._G1, p).squeeze(-1)
        g2 = torch.sparse.mm(self._G2, p).squeeze(-1)
        return torch.stack((g1, g2), dim=-1)

    def _divergence(self, m):
        import torch

        return (
            torch.sparse.mm(self._D1, m[:, 0:1]) + torch.sparse.mm(self._D2, m[:, 1:2])
        ).squeeze(-1)

    def _edge_gradient(self, phi):
        import torch

        return torch.sparse.mm(self._E, phi.unsqueeze(-1)).squeeze(-1)

    def _edge_divergence(self, q):
        import torch

        return torch.sparse.mm(self._DE, q.unsqueeze(-1)).squeeze(-1)

    def solve(
        self,
        mu,
        nu,
        *,
        max_iter: int = 4000,
        tol: float = 1e-4,
        normalize: bool = True,
        return_fields: bool = True,
    ) -> OptimalTransportResult:
        import torch

        max_iter = _check_positive_int(max_iter, "max_iter", minimum=1)
        tol = _check_float(tol, "tol", low=0.0, strict_low=True)
        if not isinstance(return_fields, bool):
            raise ValueError("return_fields must be a bool")
        mu_np = mu.detach().cpu().numpy() if isinstance(mu, torch.Tensor) else mu
        nu_np = nu.detach().cpu().numpy() if isinstance(nu, torch.Tensor) else nu
        mu_n, nu_n, mass_scale = _prepare_pair(mu_np, nu_np, self.host_solver.areas, normalize=normalize)

        diff_np = mu_n - nu_n
        diff_norm = math.sqrt(float(np.dot(self.host_solver.areas, diff_np * diff_np)))
        if diff_norm <= 1e-15:
            return OptimalTransportResult(
                distance=0.0,
                squared_distance=0.0,
                iterations=0,
                converged=True,
                primal_residual=0.0,
                dual_residual=0.0,
                mass_error=0.0,
                potential=np.zeros(self.n, dtype=np.float64) if return_fields else None,
                momentum=np.zeros((self.n, 2), dtype=np.float64) if return_fields else None,
                trajectory=None,
                edge_flux=(
                    np.zeros(self.num_edges, dtype=np.float64)
                    if return_fields and self.edge_constraints
                    else None
                ),
            )

        edges = self.edge_constraints
        with torch.no_grad():
            diff = torch.as_tensor(diff_np, dtype=self._dtype, device=self._device)
            l_g = self.operator_norm
            prod_ts = 0.98 / (l_g * l_g)
            ratio = max(1e-2, min(1e2, 0.5 / max(diff_norm, 1e-3)))
            tau = math.sqrt(prod_ts / ratio)
            sigma = prod_ts / tau
            adapt_alpha = 0.5

            m = torch.zeros((self.n, 2), dtype=self._dtype, device=self._device)
            phi = torch.zeros(self.n, dtype=self._dtype, device=self._device)
            g_phi = torch.zeros((self.n, 2), dtype=self._dtype, device=self._device)
            div_m = torch.zeros(self.n, dtype=self._dtype, device=self._device)
            q = torch.zeros(self.num_edges, dtype=self._dtype, device=self._device)
            e_phi = torch.zeros(self.num_edges, dtype=self._dtype, device=self._device)
            p_res = float("inf")
            d_res = float("inf")
            iters_done = max_iter
            converged = False

            for it in range(1, max_iter + 1):
                z = m - tau * g_phi
                z_over_tau = z / tau
                zn = torch.linalg.norm(z_over_tau, dim=-1, keepdim=True)
                m_new = z - tau * (z_over_tau / torch.clamp(zn, min=1.0))

                div_m_new = self._divergence(m_new)
                if edges:
                    zq = q - tau * e_phi
                    q_new = zq - tau * torch.clamp(zq / tau, min=-1.0, max=1.0)
                    div_m_new = div_m_new + self._edge_divergence(q_new)
                div_m_bar = 2.0 * div_m_new - div_m
                phi_new = phi + sigma * (diff - div_m_bar)
                phi_new = phi_new - torch.dot(self.areas, phi_new) / self.total_area
                g_phi_new = self._gradient(phi_new)
                if edges:
                    e_phi_new = self._edge_gradient(phi_new)

                if it % 20 == 0 or it == max_iter:
                    dm = m_new - m
                    dphi = phi_new - phi
                    dg = g_phi_new - g_phi
                    ddiv = div_m_new - div_m
                    rp_vec = dm / tau - dg
                    rd_vec = dphi / sigma + ddiv
                    rp_sq = float((self.areas[:, None] * rp_vec * rp_vec).sum().item())
                    if edges:
                        rq_vec = (q_new - q) / tau - (e_phi_new - e_phi)
                        rp_sq += float((self.edge_weights * rq_vec * rq_vec).sum().item())
                    rp_step = math.sqrt(rp_sq)
                    rd_step = math.sqrt(float((self.areas * rd_vec * rd_vec).sum().item()))
                    if rp_step > 1.5 * rd_step and adapt_alpha > 1e-3:
                        tau_new = min(tau / (1.0 - adapt_alpha), 1e2 * math.sqrt(prod_ts))
                        sigma = prod_ts / tau_new
                        tau = tau_new
                        adapt_alpha *= 0.92
                    elif rd_step > 1.5 * rp_step and adapt_alpha > 1e-3:
                        tau_new = max(tau * (1.0 - adapt_alpha), 1e-2 * math.sqrt(prod_ts))
                        sigma = prod_ts / tau_new
                        tau = tau_new
                        adapt_alpha *= 0.92

                    p_res = math.sqrt(float((self.areas * (div_m_new - diff).square()).sum().item())) / diff_norm
                    p_obj = float((self.areas * torch.linalg.norm(m_new, dim=-1)).sum().item())
                    d_obj = float((self.areas * phi_new * diff).sum().item())
                    g_max = float(torch.linalg.norm(g_phi_new, dim=-1).max().item())
                    if edges:
                        p_obj += float((self.edge_weights * q_new.abs()).sum().item())
                        g_max = max(g_max, float(e_phi_new.abs().max().item()))
                    dual_viol = max(0.0, g_max - 1.0)
                    gap = abs(p_obj - d_obj) / max(abs(p_obj), abs(d_obj), 1e-12)
                    d_res = max(dual_viol, gap)

                    m, phi, g_phi, div_m = m_new, phi_new, g_phi_new, div_m_new
                    if edges:
                        q, e_phi = q_new, e_phi_new
                    if p_res <= tol and d_res <= tol:
                        iters_done = it
                        converged = True
                        break
                else:
                    m, phi, g_phi, div_m = m_new, phi_new, g_phi_new, div_m_new
                    if edges:
                        q, e_phi = q_new, e_phi_new

            p_obj = float((self.areas * torch.linalg.norm(m, dim=-1)).sum().item())
            d_obj = float((self.areas * phi * diff).sum().item())
            g_max = float(torch.linalg.norm(g_phi, dim=-1).max().item())
            if edges:
                p_obj += float((self.edge_weights * q.abs()).sum().item())
                g_max = max(g_max, float(e_phi.abs().max().item()))
            d_feas = d_obj / max(g_max, 1.0)
            w1_unit = max(0.0, 0.5 * (p_obj + max(d_feas, 0.0)))
            w1_dist = w1_unit * self.radius * mass_scale
            mass_error = abs(float((self.areas * div_m).sum().item())) * mass_scale

            phi_out = (phi.detach().cpu().numpy().astype(np.float64) * self.radius) if return_fields else None
            m_out = (m.detach().cpu().numpy().astype(np.float64) * mass_scale) if return_fields else None
            flux_out = None
            if return_fields and edges:
                flux_out = (
                    self.host_solver.edge_weights
                    * q.detach().cpu().numpy().astype(np.float64)
                    * self.host_solver._inv_edge_lengths
                    * mass_scale
                )

        if not converged:
            _warn_iteration_cap("TorchBeckmannW1.solve", max_iter, tol, p_res, d_res)
        return OptimalTransportResult(
            distance=w1_dist,
            squared_distance=w1_dist * w1_dist,
            iterations=iters_done,
            converged=converged,
            primal_residual=float(p_res),
            dual_residual=float(d_res),
            mass_error=float(mass_error),
            potential=phi_out,
            momentum=m_out,
            trajectory=None,
            edge_flux=flux_out,
        )


class TorchBenamouBrenierW2:
    """Lazy PyTorch CUDA/CPU accelerator for dynamic spherical Benamou-Brenier W2.

    Runs vectorized depressed-cubic prox, FFT-based orthonormal DCT-II / IDCT-II,
    and batched `TorchConservativeMultigrid` V-cycle solves natively on CUDA
    (with batched GPU Jacobi-PCG fallback when no multigrid hierarchy is attached).
    """

    def __init__(
        self,
        host_solver: BenamouBrenierW2Solver,
        *,
        device="cuda",
        dtype=None,
    ):
        if not isinstance(host_solver, BenamouBrenierW2Solver):
            raise TypeError("BenamouBrenierW2Solver required")
        import torch

        dev, dt = _resolve_torch_device_dtype(device, dtype)
        self.host_solver = host_solver
        self.n = host_solver.n
        self.num_edges = host_solver.num_edges
        self.num_time_steps = host_solver.num_time_steps
        self.dt = host_solver.dt
        self.radius = host_solver.radius
        self.units = host_solver.units
        self.total_area = host_solver.total_area
        self._op_norm_sq = host_solver._op_norm_sq
        self._device = dev
        self._dtype = dt

        self.areas = torch.as_tensor(host_solver.areas.copy(), dtype=dt, device=dev)
        self.inv_areas = torch.as_tensor(host_solver.inv_areas.copy(), dtype=dt, device=dev)
        self.u_idx = torch.as_tensor(host_solver.u_idx.copy(), dtype=torch.int64, device=dev)
        self.v_idx = torch.as_tensor(host_solver.v_idx.copy(), dtype=torch.int64, device=dev)
        self.edge_distances = torch.as_tensor(host_solver.edge_distances.copy(), dtype=dt, device=dev)
        self.dual_lengths = torch.as_tensor(host_solver.dual_lengths.copy(), dtype=dt, device=dev)
        self.edge_weights = torch.as_tensor(host_solver.edge_weights.copy(), dtype=dt, device=dev)
        self.dct_eigenvalues = torch.as_tensor(host_solver._dct_eigenvalues.copy(), dtype=dt, device=dev)

        # Build sparse CSR divergence matrix Div [N, E] and adjoint interpolation matrix Adj [N, E]
        # so both div(m) and I_rho^*(w_rho) execute as single fused GPU SpMM calls!
        inc_crow = torch.as_tensor(host_solver._inc_offsets.copy(), dtype=torch.int64, device=dev)
        inc_col = torch.as_tensor(host_solver._inc_edges.copy(), dtype=torch.int64, device=dev)
        row_ids = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(host_solver._inc_offsets))
        div_vals = host_solver._inc_l_signed * host_solver.inv_areas[row_ids]
        adj_vals = 0.25 * host_solver._inc_dl * host_solver.inv_areas[row_ids]
        self._Div_mat = _make_sparse_csr_quiet(
            inc_crow, inc_col, torch.as_tensor(div_vals, dtype=dt, device=dev), (self.n, self.num_edges)
        )
        self._Adj_mat = _make_sparse_csr_quiet(
            inc_crow, inc_col, torch.as_tensor(adj_vals, dtype=dt, device=dev), (self.n, self.num_edges)
        )

        # Attach TorchConservativeMultigrid when host_solver has a multigrid hierarchy.
        self._mg_beta = host_solver._mg_beta
        if host_solver.multigrid is not None:
            from .torch_ops import TorchConservativeMultigrid

            self.torch_mg = TorchConservativeMultigrid(host_solver.multigrid, device=dev, dtype=dt)
            assert host_solver._coarse_invs is not None
            self._coarse_invs = torch.as_tensor(host_solver._coarse_invs.copy(), dtype=dt, device=dev)
            zeros_lam = np.zeros(self.num_time_steps, dtype=np.float64)
            self._coarse_invs_zero = torch.as_tensor(
                host_solver._build_coarse_inverses(zeros_lam), dtype=dt, device=dev
            )
            self._L_unit_mat = None
            self._diag_L_unit = None
        else:
            self.torch_mg = None
            self._coarse_invs = None
            self._coarse_invs_zero = None
            lv = host_solver._unit_level
            r_ids = np.repeat(np.arange(lv.n, dtype=np.int64), np.diff(lv.offsets))
            off_vals = lv.conductances * lv.inv_scale[r_ids]
            d_idx = np.arange(lv.n, dtype=np.int64)
            all_r = np.concatenate((r_ids, d_idx))
            all_c = np.concatenate((lv.indices, d_idx))
            all_v = np.concatenate((off_vals, lv.diag_laplacian))
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Sparse CSR tensor support is in beta state",
                    category=UserWarning,
                )
                self._L_unit_mat = torch.sparse_coo_tensor(
                    torch.as_tensor(np.stack((all_r, all_c)), dtype=torch.int64, device=dev),
                    torch.as_tensor(all_v, dtype=dt, device=dev),
                    size=(lv.n, lv.n),
                    device=dev,
                    dtype=dt,
                ).coalesce().to_sparse_csr()
            self._diag_L_unit = torch.as_tensor(lv.diag_laplacian.copy(), dtype=dt, device=dev)

    @property
    def device(self):
        return self._device

    @property
    def dtype(self):
        return self._dtype

    def to(self, device=None, dtype=None) -> "TorchBenamouBrenierW2":
        import torch

        if isinstance(device, torch.dtype):
            if dtype is not None:
                raise TypeError("dtype specified both positionally and by keyword")
            dtype = device
            device = None
        dev, dt = _resolve_torch_device_dtype(
            self._device if device is None else device,
            self._dtype if dtype is None else dtype,
        )
        self._device = dev
        self._dtype = dt
        self.areas = self.areas.to(device=dev, dtype=dt)
        self.inv_areas = self.inv_areas.to(device=dev, dtype=dt)
        self.u_idx = self.u_idx.to(device=dev)
        self.v_idx = self.v_idx.to(device=dev)
        self.edge_distances = self.edge_distances.to(device=dev, dtype=dt)
        self.dual_lengths = self.dual_lengths.to(device=dev, dtype=dt)
        self.edge_weights = self.edge_weights.to(device=dev, dtype=dt)
        self.dct_eigenvalues = self.dct_eigenvalues.to(device=dev, dtype=dt)
        self._Div_mat = _convert_csr_tensor(self._Div_mat, dev, dt)
        self._Adj_mat = _convert_csr_tensor(self._Adj_mat, dev, dt)
        if self.torch_mg is not None:
            self.torch_mg.to(device=dev, dtype=dt)
            self._coarse_invs = self._coarse_invs.to(device=dev, dtype=dt)
            self._coarse_invs_zero = self._coarse_invs_zero.to(device=dev, dtype=dt)
        else:
            self._L_unit_mat = _convert_csr_tensor(self._L_unit_mat, dev, dt)
            self._diag_L_unit = self._diag_L_unit.to(device=dev, dtype=dt)
        return self

    def cpu(self) -> "TorchBenamouBrenierW2":
        return self.to(device="cpu")

    def cuda(self) -> "TorchBenamouBrenierW2":
        return self.to(device="cuda")

    def float(self) -> "TorchBenamouBrenierW2":
        import torch

        return self.to(dtype=torch.float32)

    def double(self) -> "TorchBenamouBrenierW2":
        import torch

        return self.to(dtype=torch.float64)

    def _divergence(self, m):
        import torch

        # m: [K, E] -> [K, N]
        return torch.sparse.mm(self._Div_mat, m.transpose(0, 1)).transpose(0, 1)

    def _gradient(self, phi):
        # phi: [K, N] -> [K, E]
        return (phi[:, self.v_idx] - phi[:, self.u_idx]) / self.edge_distances[None, :]

    def _interp_rho(self, rho_int, b_rho):
        import torch

        rf = torch.zeros((self.num_time_steps + 1, self.n), dtype=self._dtype, device=self._device)
        rf[1 : self.num_time_steps] = rho_int
        return (
            0.25
            * (
                rf[:-1, self.u_idx]
                + rf[1:, self.u_idx]
                + rf[:-1, self.v_idx]
                + rf[1:, self.v_idx]
            )
            + b_rho
        )

    def _interp_rho_adjoint(self, w_rho):
        import torch

        ws = w_rho[:-1] + w_rho[1:]  # [K-1, E]
        return torch.sparse.mm(self._Adj_mat, ws.transpose(0, 1)).transpose(0, 1)

    def _v_cycle_batched(self, u, b, lam_row, coarse_invs, all_zero: bool, level_idx: int = 0):
        import torch

        mg = self.torch_mg
        assert mg is not None
        if level_idx == mg.num_levels - 1:
            a_c = mg.coarse_areas
            rhs = a_c[:, None] * b
            a_sum = a_c.sum()
            if all_zero:
                rhs = rhs - a_c[:, None] * (rhs.sum(dim=0, keepdim=True) / a_sum)
            else:
                rhs[:, 0] = rhs[:, 0] - a_c * (rhs[:, 0].sum() / a_sum)
            return torch.einsum("kij,jk->ik", coarse_invs, rhs)

        l_mat = mg._L_mats[level_idx]
        diag_l = getattr(mg, f"_diag_L_{level_idx}")
        beta = self._mg_beta
        inv_diag = mg.omega / (lam_row - beta * diag_l[:, None])
        for _ in range(mg.pre_smooth):
            res = b - (lam_row * u - beta * torch.sparse.mm(l_mat, u))
            u = u + inv_diag * res
        res = b - (lam_row * u - beta * torch.sparse.mm(l_mat, u))
        res_c = torch.sparse.mm(mg._R_mats[level_idx], res)
        err_c = self._v_cycle_batched(torch.zeros_like(res_c), res_c, lam_row, coarse_invs, all_zero, level_idx + 1)
        u = u + torch.sparse.mm(mg._P_mats[level_idx], err_c)
        for _ in range(mg.post_smooth):
            res = b - (lam_row * u - beta * torch.sparse.mm(l_mat, u))
            u = u + inv_diag * res
        return u

    def _solve_helmholtz_batch(
        self,
        rhs_hat,
        lam_vec,
        *,
        all_zero: bool = False,
        u0=None,
        cycles: int = 10,
        tol: float = 1e-11,
        pcg_max_iter: int = 250,
    ):
        import torch

        b = rhs_hat.clone()
        if all_zero:
            b = b - (self.areas[:, None] * b).sum(dim=0, keepdim=True) / self.total_area
        else:
            b[:, 0] = b[:, 0] - torch.dot(self.areas, b[:, 0]) / self.total_area

        b_norm = float(torch.linalg.norm(b).item())
        if b_norm == 0.0:
            return torch.zeros_like(b)

        lam_row = lam_vec[None, :]
        eff_tol = max(tol, 1e-5) if self._dtype == torch.float32 else tol

        if self.torch_mg is not None:
            mg = self.torch_mg
            invs = self._coarse_invs_zero if all_zero else self._coarse_invs
            u = torch.zeros_like(b) if u0 is None else u0.clone()
            l0 = mg._L_mats[0]
            beta = self._mg_beta
            for c_idx in range(cycles):
                u = self._v_cycle_batched(u, b, lam_row, invs, all_zero, 0)
                if (c_idx + 1) % 2 == 0 or c_idx + 1 == cycles:
                    res = b - (lam_row * u - beta * torch.sparse.mm(l0, u))
                    if float(torch.linalg.norm(res).item()) <= eff_tol * b_norm:
                        break
            if all_zero:
                u = u - (self.areas[:, None] * u).sum(dim=0, keepdim=True) / self.total_area
            else:
                u[:, 0] = u[:, 0] - torch.dot(self.areas, u[:, 0]) / self.total_area
            return u

        # GPU Jacobi-PCG fallback when no multigrid hierarchy is attached.
        # Normalize columns by ||b[:, k]||_2 so tiny perturbations never freeze on absolute floors.
        col_norm = torch.linalg.norm(b, dim=0)
        active_col = col_norm > 0.0
        col_scale = torch.where(active_col, col_norm, torch.ones_like(col_norm))
        b_scaled = b / col_scale[None, :]
        areas_col = self.areas[:, None]
        rhs_m = areas_col * b_scaled
        if u0 is None:
            u = torch.zeros_like(b_scaled)
        else:
            u = torch.where(active_col[None, :], u0 / col_scale[None, :], torch.zeros_like(b_scaled))
        if all_zero:
            u = u - (areas_col * u).sum(dim=0, keepdim=True) / self.total_area
        else:
            u[:, 0] = u[:, 0] - torch.dot(self.areas, u[:, 0]) / self.total_area

        def apply_sym(x):
            return areas_col * (lam_row * x - torch.sparse.mm(self._L_unit_mat, x))

        diag_m = areas_col * (lam_row - self._diag_L_unit[:, None])
        valid_diag = diag_m > 0.0
        inv_diag = torch.where(
            valid_diag,
            1.0 / torch.where(valid_diag, diag_m, torch.ones_like(diag_m)),
            torch.zeros_like(diag_m),
        )
        r = rhs_m - apply_sym(u)
        if all_zero:
            r = r - areas_col * (r.sum(dim=0, keepdim=True) / self.total_area)
        else:
            r[:, 0] = r[:, 0] - self.areas * (r[:, 0].sum() / self.total_area)
        z = inv_diag * r
        if all_zero:
            z = z - (areas_col * z).sum(dim=0, keepdim=True) / self.total_area
        else:
            z[:, 0] = z[:, 0] - torch.dot(self.areas, z[:, 0]) / self.total_area
        p = z.clone()
        rz = (r * z).sum(dim=0)
        b_m_sq = (rhs_m * rhs_m).sum(dim=0)
        tol2 = eff_tol * eff_tol

        for cg_it in range(pcg_max_iter):
            r_sq = (r * r).sum(dim=0)
            active = active_col & (r_sq > tol2 * b_m_sq)
            if cg_it % 15 == 0 and not bool(active.any().item()):
                break
            ap = apply_sym(p)
            pap = (p * ap).sum(dim=0)
            valid_pap = active & (pap > 0.0)
            safe_pap = torch.where(valid_pap, pap, torch.ones_like(pap))
            alpha = torch.where(valid_pap, rz / safe_pap, torch.zeros_like(pap))
            u = u + p * alpha[None, :]
            r = r - ap * alpha[None, :]
            if all_zero:
                r = r - areas_col * (r.sum(dim=0, keepdim=True) / self.total_area)
            else:
                r[:, 0] = r[:, 0] - self.areas * (r[:, 0].sum() / self.total_area)
            z = inv_diag * r
            if all_zero:
                z = z - (areas_col * z).sum(dim=0, keepdim=True) / self.total_area
            else:
                z[:, 0] = z[:, 0] - torch.dot(self.areas, z[:, 0]) / self.total_area
            rz_new = (r * z).sum(dim=0)
            valid_rz = active & (rz > 0.0)
            safe_rz = torch.where(valid_rz, rz, torch.ones_like(rz))
            beta_cg = torch.where(valid_rz, rz_new / safe_rz, torch.zeros_like(rz))
            p = z + p * beta_cg[None, :]
            rz = rz_new

        if all_zero:
            u = u - (areas_col * u).sum(dim=0, keepdim=True) / self.total_area
        else:
            u[:, 0] = u[:, 0] - torch.dot(self.areas, u[:, 0]) / self.total_area
        return u * torch.where(active_col, col_scale, torch.zeros_like(col_scale))[None, :]

    def _project_continuity(
        self,
        rho_int,
        m,
        mu,
        nu,
        *,
        phi_hat_warm=None,
        cycles: int = 8,
        tol: float = 1e-11,
        pcg_max_iter: int = 250,
    ):
        import torch

        k_steps = self.num_time_steps
        rho_full = torch.empty((k_steps + 1, self.n), dtype=self._dtype, device=self._device)
        rho_full[0] = mu
        rho_full[1:k_steps] = rho_int
        rho_full[k_steps] = nu
        rhs = (rho_full[1:] - rho_full[:-1]) / self.dt + self._divergence(m)
        rhs_hat = _dct2_torch(rhs).transpose(0, 1)  # [N, K]
        phi_hat = self._solve_helmholtz_batch(
            rhs_hat,
            self.dct_eigenvalues,
            all_zero=False,
            u0=phi_hat_warm,
            cycles=cycles,
            tol=tol,
            pcg_max_iter=pcg_max_iter,
        )
        phi = _idct2_torch(phi_hat.transpose(0, 1))
        rho_out = rho_int + (phi[1:] - phi[:-1]) / self.dt
        m_out = m + self._gradient(phi)
        return rho_out, m_out, phi, phi_hat

    def _prox_kinetic_energy_torch(self, pr, b_eff, gamma: float) -> float:
        vel = b_eff / (pr + gamma)
        return float((self.dt * (self.edge_weights[None, :] * pr * (vel * vel)).sum()).item())

    def solve(
        self,
        mu,
        nu,
        *,
        max_iter: int = 300,
        tol: float = 1e-4,
        normalize: bool = True,
        return_fields: bool = True,
    ) -> OptimalTransportResult:
        import torch

        max_iter = _check_positive_int(max_iter, "max_iter", minimum=1)
        tol = _check_float(tol, "tol", low=0.0, strict_low=True)
        if not isinstance(return_fields, bool):
            raise ValueError("return_fields must be a bool")
        mu_np = mu.detach().cpu().numpy() if isinstance(mu, torch.Tensor) else mu
        nu_np = nu.detach().cpu().numpy() if isinstance(nu, torch.Tensor) else nu
        mu_n, nu_n, mass_scale = _prepare_pair(mu_np, nu_np, self.host_solver.areas, normalize=normalize)

        k_steps = self.num_time_steps
        diff_norm = math.sqrt(float(np.dot(self.host_solver.areas, (mu_n - nu_n) ** 2)))
        if diff_norm <= 1e-15:
            traj = np.broadcast_to(mu_n[None, :], (k_steps + 1, self.n)).copy() * mass_scale
            return OptimalTransportResult(
                distance=0.0,
                squared_distance=0.0,
                iterations=0,
                converged=True,
                primal_residual=0.0,
                dual_residual=0.0,
                mass_error=0.0,
                potential=np.zeros((k_steps, self.n), dtype=np.float64) if return_fields else None,
                momentum=np.zeros((k_steps, self.num_edges), dtype=np.float64) if return_fields else None,
                trajectory=traj if return_fields else None,
            )

        with torch.no_grad():
            mu_t = torch.as_tensor(mu_n, dtype=self._dtype, device=self._device)
            nu_t = torch.as_tensor(nu_n, dtype=self._dtype, device=self._device)

            t_int = torch.linspace(0.0, 1.0, k_steps + 1, dtype=self._dtype, device=self._device)[1:-1, None]
            rho_int = (1.0 - t_int) * mu_t[None, :] + t_int * nu_t[None, :]
            m = torch.zeros((k_steps, self.num_edges), dtype=self._dtype, device=self._device)
            rho_int, m, phi, _ = self._project_continuity(rho_int, m, mu_t, nu_t, cycles=25, tol=1e-12)
            phi_hat_warm = None

            rho_bar = rho_int.clone()
            m_bar = m.clone()
            w_rho = torch.zeros((k_steps, self.num_edges), dtype=self._dtype, device=self._device)
            w_m = torch.zeros((k_steps, self.num_edges), dtype=self._dtype, device=self._device)
            q_pos = torch.zeros((k_steps - 1, self.n), dtype=self._dtype, device=self._device)

            b_rho = torch.zeros((k_steps, self.num_edges), dtype=self._dtype, device=self._device)
            b_rho[0] = 0.25 * (mu_t[self.u_idx] + mu_t[self.v_idx])
            b_rho[k_steps - 1] = 0.25 * (nu_t[self.u_idx] + nu_t[self.v_idx])

            prod_ts = 0.96 / self._op_norm_sq
            tau = 0.06
            sigma = prod_ts / tau
            adapt_alpha = 0.4
            phi_opt = torch.zeros((k_steps, self.n), dtype=self._dtype, device=self._device)
            prev_w2 = float("inf")
            p_res = float("inf")
            d_res = float("inf")
            iters_done = max_iter
            converged = False

            for it in range(1, max_iter + 1):
                r_edge = self._interp_rho(rho_bar, b_rho)
                zr = w_rho + sigma * r_edge
                zm = w_m + sigma * m_bar
                b_eff = zm / sigma
                gamma = 1.0 / sigma
                pr, pm = _prox_perspective_torch(zr / sigma, b_eff, gamma)
                w_rho_new = zr - sigma * pr
                w_m_new = zm - sigma * pm
                q_pos_new = torch.clamp(q_pos + sigma * rho_bar, max=0.0)

                adj_r = self._interp_rho_adjoint(w_rho_new) + q_pos_new
                cycles = 10 if (it % 20 == 0 or it == max_iter) else 4
                rho_new, m_new, phi, phi_hat_warm = self._project_continuity(
                    rho_int - tau * adj_r,
                    m - tau * w_m_new,
                    mu_t,
                    nu_t,
                    phi_hat_warm=phi_hat_warm,
                    cycles=cycles,
                    tol=1e-11,
                )

                if it % 20 == 0 or it == max_iter:
                    # Capture true Kantorovich/HJB potential BEFORE adaptive tau mutation.
                    phi_opt = phi / tau

                    # Exact dual-first Goldstein PDHG residuals:
                    #   p = -du / tau,   d = -dw / sigma + K(u_bar - u_new).
                    dr = rho_new - rho_int
                    dm = m_new - m
                    dwr = w_rho_new - w_rho
                    dwm = w_m_new - w_m
                    dq = q_pos_new - q_pos

                    pr_r = -dr / tau
                    pr_m = -dm / tau
                    pr_norm = math.sqrt(
                        self.dt
                        * float(
                            (
                                (self.areas[None, :] * pr_r * pr_r).sum()
                                + (self.edge_weights[None, :] * pr_m * pr_m).sum()
                            ).item()
                        )
                    )

                    diff_r = rho_bar - rho_new
                    diff_m = m_bar - m_new
                    rf_d = torch.zeros((k_steps + 1, self.n), dtype=self._dtype, device=self._device)
                    rf_d[1:k_steps] = diff_r
                    ir_d = 0.25 * (
                        rf_d[:-1, self.u_idx]
                        + rf_d[1:, self.u_idx]
                        + rf_d[:-1, self.v_idx]
                        + rf_d[1:, self.v_idx]
                    )
                    du_r = -dwr / sigma + ir_d
                    du_m = -dwm / sigma + diff_m
                    du_q = -dq / sigma + diff_r
                    du_norm = math.sqrt(
                        self.dt
                        * float(
                            (
                                (self.edge_weights[None, :] * (du_r * du_r + du_m * du_m)).sum()
                                + (self.areas[None, :] * du_q * du_q).sum()
                            ).item()
                        )
                    )

                    tau_old = tau
                    sigma_old = sigma
                    if pr_norm > 1.5 * du_norm and adapt_alpha > 1e-3:
                        tau_new = min(tau / (1.0 - adapt_alpha), 10.0)
                        sigma = prod_ts / tau_new
                        tau = tau_new
                        adapt_alpha *= 0.9
                    elif du_norm > 1.5 * pr_norm and adapt_alpha > 1e-3:
                        tau_new = max(tau * (1.0 - adapt_alpha), 5e-3)
                        sigma = prod_ts / tau_new
                        tau = tau_new
                        adapt_alpha *= 0.9
                    if phi_hat_warm is not None and tau != tau_old:
                        phi_hat_warm = phi_hat_warm * (tau / tau_old)

                    u_scale = max(
                        math.sqrt(
                            self.dt
                            * float(
                                (
                                    (self.areas[None, :] * rho_new * rho_new).sum()
                                    + (self.edge_weights[None, :] * m_new * m_new).sum()
                                ).item()
                            )
                        ),
                        1e-12,
                    )
                    w_scale = max(
                        math.sqrt(
                            self.dt
                            * float(
                                (
                                    (self.edge_weights[None, :] * (w_rho_new * w_rho_new + w_m_new * w_m_new)).sum()
                                    + (self.areas[None, :] * q_pos_new * q_pos_new).sum()
                                ).item()
                            )
                        ),
                        1e-12,
                    )
                    p_res = pr_norm / (u_scale / tau_old + w_scale)
                    d_res = du_norm / (w_scale / sigma_old + u_scale)

                    w2_cur = math.sqrt(max(self._prox_kinetic_energy_torch(pr, b_eff, gamma), 0.0))
                    rel_w2 = abs(w2_cur - prev_w2) / max(w2_cur, 1e-12)
                    prev_w2 = w2_cur

                    rho_bar = 2.0 * rho_new - rho_int
                    m_bar = 2.0 * m_new - m
                    rho_int, m = rho_new, m_new
                    w_rho, w_m, q_pos = w_rho_new, w_m_new, q_pos_new
                    if it >= 60 and p_res <= tol and d_res <= tol and rel_w2 <= tol:
                        iters_done = it
                        converged = True
                        break
                else:
                    rho_bar = 2.0 * rho_new - rho_int
                    m_bar = 2.0 * m_new - m
                    rho_int, m = rho_new, m_new
                    w_rho, w_m, q_pos = w_rho_new, w_m_new, q_pos_new

            # Final exact projection + singularity-free proximal action + non-negative mass-conserving cleanup.
            rho_int, m, _, _ = self._project_continuity(rho_int, m, mu_t, nu_t, cycles=30, tol=1e-12)
            r_edge_fin = self._interp_rho(rho_int, b_rho)
            b_eff_fin = (w_m + sigma * m) / sigma
            gamma_fin = 1.0 / sigma
            pr_fin, _ = _prox_perspective_torch((w_rho + sigma * r_edge_fin) / sigma, b_eff_fin, gamma_fin)
            w2_sq_unit = self._prox_kinetic_energy_torch(pr_fin, b_eff_fin, gamma_fin)

            rho_full = torch.empty((k_steps + 1, self.n), dtype=self._dtype, device=self._device)
            rho_full[0] = mu_t
            rho_full[k_steps] = nu_t
            r_pos = torch.clamp(rho_int, min=0.0)
            r_masses = (r_pos * self.areas[None, :]).sum(dim=1, keepdim=True)
            has_mass = r_masses > 0.0
            safe_masses = torch.where(has_mass, r_masses, torch.ones_like(r_masses))
            r_blend = (1.0 - t_int) * mu_t[None, :] + t_int * nu_t[None, :]
            rho_full[1:k_steps] = torch.where(has_mass, r_pos / safe_masses, r_blend)

            rhs_clean = (rho_full[1:] - rho_full[:-1]) / self.dt + self._divergence(m)
            zeros_lam = torch.zeros(k_steps, dtype=self._dtype, device=self._device)
            psi = self._solve_helmholtz_batch(
                rhs_clean.transpose(0, 1),
                zeros_lam,
                all_zero=True,
                cycles=35,
                tol=1e-12,
                pcg_max_iter=400,
            ).transpose(0, 1)
            m_clean = m + self._gradient(psi)

            w2_sq = w2_sq_unit * (self.radius ** 2) * mass_scale
            w2_dist = math.sqrt(max(w2_sq, 0.0))

            masses = (rho_full * self.areas[None, :]).sum(dim=1)
            mass_error = float((masses - 1.0).abs().max().item()) * mass_scale
            cont_res = float(((rho_full[1:] - rho_full[:-1]) / self.dt + self._divergence(m_clean)).abs().max().item())

            phi_out = (phi_opt.detach().cpu().numpy().astype(np.float64) * (self.radius ** 2)) if return_fields else None
            m_out = (m_clean.detach().cpu().numpy().astype(np.float64) * mass_scale) if return_fields else None
            traj_out = (rho_full.detach().cpu().numpy().astype(np.float64) * mass_scale) if return_fields else None

        if not converged:
            _warn_iteration_cap("TorchBenamouBrenierW2.solve", max_iter, tol, p_res, d_res)
        return OptimalTransportResult(
            distance=w2_dist,
            squared_distance=w2_sq,
            iterations=iters_done,
            converged=converged,
            primal_residual=max(float(p_res), cont_res),
            dual_residual=float(d_res),
            mass_error=mass_error,
            potential=phi_out,
            momentum=m_out,
            trajectory=traj_out,
        )


__all__ = [
    "OptimalTransportResult",
    "BeckmannW1Solver",
    "BenamouBrenierW2Solver",
    "spherical_wasserstein_barycenter",
    "otda_analysis",
    "TorchBeckmannW1",
    "TorchBenamouBrenierW2",
]
