"""Conservative geometric multigrid, area-orthogonal wavelets, and 2nd-order remapping.

Host-only NumPy reference implementations (no tinygrad or PyTorch import required)
consuming the exact validated `FiniteVolumeTopology` and `GeometricTopology`
interchange objects from `catalan-dggs`.

Mathematical properties enforced:
1. Exact mass-adjoint prolongation:
     R_{I, j} = |C_I cap F_j| / |C_I|
     P_{j, I} = |C_I cap F_j| / |F_j| = (M_f^{-1} R^T M_c)_{j, I}
   so M_c R = (M_f P)^T identically (discrete L^2 adjointness).
2. Galerkin coarse finite-volume operator:
     A_f = -M_f L_f  (symmetric positive semi-definite stiffness)
     A_c = P^T A_f P (automatically symmetric positive semi-definite)
     L_c = -M_c^{-1} A_c = R L_f P
   preserving exact mass conservation (1^T M_c L_c = 0) and constant kernel (L_c 1 = 0).
3. Area-orthogonal lifting wavelet:
     c = R u_f  (exact coarse cell averages)
     tilde_c = (R P)^{-1} c
     d = u_f - P tilde_c  =>  R d = 0 identically on every coarse cell!
     u_f = P tilde_c + d  (exact reconstruction to machine precision).
4. Barth-Jespersen slope-limited 2nd-order conservative remapping:
     exact global integral conservation + discrete maximum principle + O(h^2) accuracy.
"""
from __future__ import annotations

import math
import numpy as np
from .geometric import GeometricTopology
from .metric import FiniteVolumeTopology


def _build_restriction_matrix(geo: GeometricTopology) -> np.ndarray:
    """Build dense/sparse-ready restriction matrix R [n_coarse, n_fine] from children overlap."""
    if not isinstance(geo, GeometricTopology) or geo.relation != "children":
        raise TypeError("GeometricTopology with relation='children' (fine -> coarse) required")
    nc, nf = geo.output_count, geo.input_count
    # Store as lightweight CSR tuple (offsets, indices, weights_f64) for O(nnz) matvec.
    w = np.empty(len(geo.csr_indices), dtype=np.float64)
    for i, (a, b) in enumerate(zip(geo.offsets, geo.offsets[1:])):
        w[a:b] = geo.overlap_areas[a:b] / geo.output_areas[i]
    return w


def _csr_row_sum(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Sum CSR row segments safely, including empty rows."""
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


def _csr_matvec(offsets: np.ndarray, indices: np.ndarray, values: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Apply CSR matrix to vector/matrix x [n_in, ...]."""
    gathered = x[indices]
    weighted = gathered * values.reshape((-1,) + (1,) * (x.ndim - 1))
    return _csr_row_sum(weighted, offsets)


class TransferPair:
    """Exact mass-adjoint area-conservative restriction R and prolongation P."""

    def __init__(self, geo_children: GeometricTopology):
        if not isinstance(geo_children, GeometricTopology) or geo_children.relation != "children":
            raise TypeError("GeometricTopology(relation='children') required")
        self.geometry = geo_children
        self.coarse_count = geo_children.output_count
        self.fine_count = geo_children.input_count
        self.coarse_areas = geo_children.output_areas.copy()
        self.fine_areas = geo_children.input_areas.copy()

        # R: [nc, nf] in CSR form with exact FP64 weights |C_I cap F_j| / |C_I|.
        self.r_offsets = geo_children.offsets.astype(np.int64)
        self.r_indices = geo_children.csr_indices.astype(np.int64)
        self.r_values = _build_restriction_matrix(geo_children)

        # P = M_f^{-1} R^T M_c: [nf, nc] in CSR form with weights |C_I cap F_j| / |F_j|.
        row_ids = np.repeat(np.arange(self.coarse_count, dtype=np.int64), np.diff(self.r_offsets))
        col_ids = self.r_indices
        order = np.argsort(col_ids, kind="stable")
        p_rows = col_ids[order]
        p_cols = row_ids[order]
        p_overlaps = geo_children.overlap_areas[order]
        counts = np.bincount(p_rows, minlength=self.fine_count)
        self.p_offsets = np.empty(self.fine_count + 1, dtype=np.int64)
        self.p_offsets[0] = 0
        np.cumsum(counts, out=self.p_offsets[1:])
        self.p_indices = p_cols
        self.p_values = p_overlaps / self.fine_areas[p_rows]

    def restrict(self, u_fine: np.ndarray) -> np.ndarray:
        """Area-conservative restriction R u_fine -> coarse field."""
        u = np.asarray(u_fine, dtype=np.float64)
        if u.shape[0] != self.fine_count:
            raise ValueError("fine field length mismatch")
        return _csr_matvec(self.r_offsets, self.r_indices, self.r_values, u)

    def prolong(self, u_coarse: np.ndarray) -> np.ndarray:
        """Mass-adjoint prolongation P u_coarse -> fine field."""
        u = np.asarray(u_coarse, dtype=np.float64)
        if u.shape[0] != self.coarse_count:
            raise ValueError("coarse field length mismatch")
        return _csr_matvec(self.p_offsets, self.p_indices, self.p_values, u)


class SparseFiniteVolumeLevel:
    """Host CSR representation of a positive finite-volume Laplacian L = -M^{-1} A."""

    def __init__(self, areas: np.ndarray, row_offsets: np.ndarray, col_indices: np.ndarray,
                 conductances: np.ndarray, radius: float = 1.0):
        self.n = len(areas)
        self.areas = np.asarray(areas, dtype=np.float64)
        self.offsets = np.asarray(row_offsets, dtype=np.int64)
        self.indices = np.asarray(col_indices, dtype=np.int64)
        self.conductances = np.asarray(conductances, dtype=np.float64)  # off-diag c_{ij} > 0
        self.radius = float(radius)
        self.diag_conductance = _csr_row_sum(self.conductances, self.offsets)
        self.inv_scale = 1.0 / (self.areas * (self.radius ** 2))
        self.diag_laplacian = -self.diag_conductance * self.inv_scale

    @classmethod
    def from_metric(cls, metric: FiniteVolumeTopology, units: str = "unit-sphere") -> "SparseFiniteVolumeLevel":
        if not isinstance(metric, FiniteVolumeTopology):
            raise TypeError("FiniteVolumeTopology required")
        if units not in ("unit-sphere", "physical"):
            raise ValueError("units must be 'unit-sphere' or 'physical'")
        no = metric.output_count
        if (
            metric.input_count != no
            or not np.array_equal(metric.topology.indices[:, 0], np.arange(no, dtype=metric.topology.indices.dtype))
        ):
            raise ValueError("SparseFiniteVolumeLevel requires a full-domain self-aligned FiniteVolumeTopology")
        radius = metric.radius_meters if units == "physical" else 1.0
        degrees = metric.topology.degrees.astype(np.int64)
        offsets = np.empty(no + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(degrees, out=offsets[1:])
        active = metric.active
        cols = metric.topology.indices[:, 1:][active].astype(np.int64)
        cond = metric.conductances[active].astype(np.float64)
        return cls(metric.output_areas, offsets, cols, cond, radius=radius)

    def laplacian(self, u: np.ndarray) -> np.ndarray:
        """Evaluate (L u)_i = (1 / (A_i R^2)) sum_j c_{ij} (u_j - u_i)."""
        u = np.asarray(u, dtype=np.float64)
        neighbor_sum = _csr_matvec(self.offsets, self.indices, self.conductances, u)
        scale = self.inv_scale.reshape((-1,) + (1,) * (u.ndim - 1))
        diag = self.diag_conductance.reshape((-1,) + (1,) * (u.ndim - 1))
        return (neighbor_sum - diag * u) * scale

    def apply_shifted(self, u: np.ndarray, *, alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
        """Evaluate (alpha * I - beta * L) u."""
        return alpha * u - beta * self.laplacian(u)

    def diagonal_shifted(self, *, alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
        """Exact diagonal of (alpha * I - beta * L)."""
        return alpha - beta * self.diag_laplacian

    def dense_stiffness(self) -> np.ndarray:
        """Dense symmetric positive semi-definite stiffness A = -M L (for coarse solves)."""
        A = np.diag(self.diag_conductance / (self.radius ** 2))
        row_ids = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(self.offsets))
        np.add.at(A, (row_ids, self.indices), -self.conductances / (self.radius ** 2))
        return A


class GalerkinCoarsener:
    """Builds exact mass-conservative Galerkin coarse operators A_c = P^T A_f P."""

    @staticmethod
    def coarsen_stiffness(fine_level: SparseFiniteVolumeLevel, transfer: TransferPair) -> SparseFiniteVolumeLevel:
        """Return sparse Galerkin coarse finite-volume level with exact A_c = P^T A_f P."""
        nc = transfer.coarse_count
        # Apply A_f = -M_f L_f to each column of P using O(nnz) sparse ops without forming dense A_f.
        # Assemble dimensionless conductances c_ij so physical-unit R^2 scaling never causes valid
        # entries to fall below the numerical sparsity cutoff, then propagate fine_level.radius.
        row_ids = np.repeat(np.arange(fine_level.n, dtype=np.int64), np.diff(fine_level.offsets))
        # Build dict-of-dicts for dimensionless stiffness sum_{edges (i,j)} c_ij (p_i - p_j)(p_i - p_j)^T.
        # Notice EVERY edge contributes a rank-1 positive semi-definite outer product -> guarantees
        # exact symmetry, exact zero row sums (L_c 1 = 0), and positive semi-definiteness!
        p_off = transfer.p_offsets
        p_idx = transfer.p_indices
        p_val = transfer.p_values
        entries: dict[tuple[int, int], float] = {}
        # Each undirected edge appears twice in CSR (i->j and j->i); visit each once (j > i).
        for i, j, c_ij in zip(row_ids.tolist(), fine_level.indices.tolist(), fine_level.conductances.tolist()):
            if j <= i:
                continue
            w = c_ij
            # Sparse difference vector v = p_i - p_j over coarse cells.
            diff: dict[int, float] = {}
            for k in range(p_off[i], p_off[i + 1]):
                c = int(p_idx[k])
                diff[c] = diff.get(c, 0.0) + float(p_val[k])
            for k in range(p_off[j], p_off[j + 1]):
                c = int(p_idx[k])
                diff[c] = diff.get(c, 0.0) - float(p_val[k])
            items = [(c, v) for c, v in diff.items() if abs(v) > 0.0]
            for ca, va in items:
                for cb, vb in items:
                    entries[(ca, cb)] = entries.get((ca, cb), 0.0) + w * va * vb
        # Convert to sparse CSR representation (separating off-diagonal -A_c[a,b] as conductances).
        rows_list: list[list[tuple[int, float]]] = [[] for _ in range(nc)]
        for (a, b), val in entries.items():
            if a != b and abs(val) > 1e-18:
                rows_list[a].append((b, -val))
        offsets = np.zeros(nc + 1, dtype=np.int64)
        cols = []
        conds = []
        for a in range(nc):
            rows_list[a].sort(key=lambda t: t[0])
            for b, c_ab in rows_list[a]:
                cols.append(b)
                conds.append(c_ab)
            offsets[a + 1] = len(cols)
        return SparseFiniteVolumeLevel(
            transfer.coarse_areas,
            offsets,
            np.asarray(cols, dtype=np.int64),
            np.asarray(conds, dtype=np.float64),
            radius=fine_level.radius,
        )


class ConservativeMultigrid:
    """Area-conservative V-cycle geometric multigrid solver on spherical DGGS hierarchies.

    Solves `(alpha * I - beta * L) u = b` (implicit diffusion `alpha=1, beta=dt`,
    or screened Poisson `alpha=lam, beta=1`) with mesh-independent O(1) convergence.
    """

    def __init__(self, fine_metric: FiniteVolumeTopology, transfers: list[TransferPair],
                 *, units: str = "unit-sphere", omega: float = 0.72,
                 pre_smooth: int = 3, post_smooth: int = 3, galerkin: bool = True,
                 coarse_metrics: list[FiniteVolumeTopology] | None = None):
        """Construct hierarchy from finest `fine_metric` down through `transfers` (fine -> coarse).

        `transfers[0]` maps finest level L -> L-1, ..., `transfers[-1]` maps level 1 -> 0.
        If `galerkin=True` (default), coarse Laplacians are exact Galerkin operators
        L_c = R L_f P; otherwise `coarse_metrics` must supply geometric FV metrics per level.

        `omega` is the damped-Jacobi smoothing weight. Validation accepts (0, 2), but the
        smoother only damps every mode when `omega < 2 / lambda_max(D^{-1} A)`; on the hex4
        hierarchies `lambda_max` is about 1.6, so the usable range is about (0, 1.24). Larger
        values make the V-cycle diverge (hex4 level 3 Poisson: `omega=1.3` diverges). The
        default 0.72 is well inside the range.
        """
        if units not in ("unit-sphere", "physical"):
            raise ValueError("units must be 'unit-sphere' or 'physical'")
        if isinstance(omega, bool) or not isinstance(omega, (int, float)) or not math.isfinite(omega) or not (0.0 < float(omega) < 2.0):
            raise ValueError("omega must be a finite number strictly in (0, 2)")
        if isinstance(pre_smooth, bool) or not isinstance(pre_smooth, int) or pre_smooth < 0:
            raise ValueError("pre_smooth must be a non-negative integer")
        if isinstance(post_smooth, bool) or not isinstance(post_smooth, int) or post_smooth < 0:
            raise ValueError("post_smooth must be a non-negative integer")
        if pre_smooth + post_smooth < 1:
            raise ValueError("pre_smooth + post_smooth must be >= 1")
        if type(galerkin) is not bool:
            raise ValueError("galerkin must be bool")
        self.transfers = list(transfers)
        self.omega = float(omega)
        self.pre_smooth = int(pre_smooth)
        self.post_smooth = int(post_smooth)
        levels = [SparseFiniteVolumeLevel.from_metric(fine_metric, units=units)]
        if galerkin:
            for tr in self.transfers:
                levels.append(GalerkinCoarsener.coarsen_stiffness(levels[-1], tr))
        else:
            if coarse_metrics is None or len(coarse_metrics) != len(self.transfers):
                raise ValueError("coarse_metrics must match len(transfers) when galerkin=False")
            for m in coarse_metrics:
                levels.append(SparseFiniteVolumeLevel.from_metric(m, units=units))
        self.levels = levels  # levels[0] is finest, levels[-1] is coarsest.
        self._coarse_stiffness = levels[-1].dense_stiffness()
        self._coarse_areas = levels[-1].areas

    @staticmethod
    def _validate_coeffs(alpha: float, beta: float) -> tuple[float, float]:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or float(alpha) < 0.0:
            raise ValueError("alpha must be a finite nonnegative number")
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or float(beta) < 0.0:
            raise ValueError("beta must be a finite nonnegative number")
        a, b = float(alpha), float(beta)
        if a + b <= 0.0:
            raise ValueError("alpha + beta must be strictly positive")
        return a, b

    def _smooth(self, level_idx: int, u: np.ndarray, b: np.ndarray,
                alpha: float, beta: float, steps: int) -> np.ndarray:
        lvl = self.levels[level_idx]
        diag = lvl.diagonal_shifted(alpha=alpha, beta=beta)
        inv_diag = (self.omega / diag).reshape((-1,) + (1,) * (u.ndim - 1))
        for _ in range(steps):
            r = b - lvl.apply_shifted(u, alpha=alpha, beta=beta)
            u = u + inv_diag * r
        return u

    def _solve_coarsest(self, b: np.ndarray, alpha: float, beta: float) -> np.ndarray:
        # Solve M_0 (alpha I - beta L_0) u = (alpha M_0 + beta A_0) u = M_0 b.
        M0 = np.diag(self._coarse_areas)
        sys_mat = alpha * M0 + beta * self._coarse_stiffness
        rhs = self._coarse_areas.reshape((-1,) + (1,) * (b.ndim - 1)) * b
        if alpha == 0.0:
            # Pure Poisson (zero-mean gauge): pin mean via rank-1 mass projection
            # scaled to the stiffness diagonal so cond(sys_mat) = O(1) in physical units.
            a = self._coarse_areas
            scale = float(np.mean(np.diag(sys_mat)))
            sys_mat = sys_mat + scale * np.outer(a, a) / float(np.dot(a, a))
            rhs = rhs - a.reshape((-1,) + (1,) * (b.ndim - 1)) * (
                np.sum(rhs, axis=0, keepdims=True) / float(a.sum())
            )
        return np.linalg.solve(sys_mat, rhs)

    def v_cycle(self, u: np.ndarray, b: np.ndarray, *, alpha: float = 1.0, beta: float = 1.0,
                level_idx: int = 0) -> np.ndarray:
        alpha, beta = self._validate_coeffs(alpha, beta)
        if level_idx == len(self.levels) - 1:
            return self._solve_coarsest(b, alpha, beta)
        u = self._smooth(level_idx, u, b, alpha, beta, self.pre_smooth)
        res = b - self.levels[level_idx].apply_shifted(u, alpha=alpha, beta=beta)
        tr = self.transfers[level_idx]
        res_c = tr.restrict(res)
        err_c = self.v_cycle(np.zeros_like(res_c), res_c, alpha=alpha, beta=beta, level_idx=level_idx + 1)
        u = u + tr.prolong(err_c)
        u = self._smooth(level_idx, u, b, alpha, beta, self.post_smooth)
        return u

    def solve(self, b: np.ndarray, *, alpha: float = 1.0, beta: float = 1.0,
              tol: float = 1e-10, max_cycles: int = 40, u0: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """Solve `(alpha * I - beta * L) u = b` and return `(u, convergence_info)`.

        With `alpha == 0` (pure Poisson) the operator is singular: `b` must have zero
        area-weighted mean (per channel, up to `1e-8` of its area-weighted RMS, which is
        then projected out), otherwise `ValueError` is raised. The returned `u` then has
        zero area-weighted mean.
        """
        alpha, beta = self._validate_coeffs(alpha, beta)
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or float(tol) <= 0.0:
            raise ValueError("tol must be a finite positive number")
        tol = float(tol)
        if isinstance(max_cycles, bool) or not isinstance(max_cycles, int) or max_cycles < 1:
            raise ValueError("max_cycles must be an integer >= 1")
        raw_b = np.asarray(b)
        if raw_b.dtype.kind not in "fiu":
            raise ValueError("b must be a numeric array")
        b = raw_b.astype(np.float64, copy=False)
        if b.ndim not in (1, 2) or b.shape[0] != self.levels[0].n or (b.ndim == 2 and b.shape[1] == 0):
            raise ValueError("b must have shape [fine_cells] or [fine_cells, channels]")
        if not np.isfinite(b).all():
            raise ValueError("b must contain finite values")
        if u0 is None:
            u = np.zeros_like(b)
        else:
            raw_u0 = np.asarray(u0)
            if raw_u0.dtype.kind not in "fiu":
                raise ValueError("u0 must be a numeric array")
            u = raw_u0.astype(np.float64, copy=True)
            if u.shape != b.shape or not np.isfinite(u).all():
                raise ValueError("u0 must be finite and match shape of b")
        areas = self.levels[0].areas
        total_area = float(np.sum(areas))
        if alpha == 0.0:
            # Pure Poisson: -beta L u = b is solvable only for zero area-weighted mean b (per channel).
            b_mean = (areas @ b) / total_area
            b_rms = np.sqrt((areas @ (b * b)) / total_area)
            if np.any(np.abs(b_mean) > 1e-8 * b_rms):
                raise ValueError(
                    "right-hand side is incompatible with the pure-Poisson operator (alpha=0): its "
                    "area-weighted mean is not zero; project it first with "
                    "b - (areas @ b) / areas.sum() using the fine-level cell areas"
                )
            b = b - b_mean
        b_norm = float(np.linalg.norm(b))
        if b_norm == 0.0:
            if alpha == 0.0:
                u = u - (areas @ u) / total_area
            return u, {"cycles": 0, "relative_residual": 0.0, "history": [0.0]}
        history = []
        for cycle in range(1, max_cycles + 1):
            u = self.v_cycle(u, b, alpha=alpha, beta=beta)
            res = b - self.levels[0].apply_shifted(u, alpha=alpha, beta=beta)
            rel = float(np.linalg.norm(res)) / b_norm
            history.append(rel)
            if rel <= tol:
                break
        if alpha == 0.0:
            # Zero-mean gauge for the returned solution.
            u = u - (areas @ u) / total_area
        return u, {"cycles": len(history), "relative_residual": history[-1], "history": history}


class ConservativeWavelet:
    """Area-orthogonal lifting-scheme wavelet transform on spherical hex hierarchies.

    For any fine signal `u_f`, computes:
      - `coarse = R u_f` (exact area-conservative coarse cell averages)
      - `detail = u_f - P (R P)^{-1} coarse`
    guaranteeing:
      1. `R detail = 0` identically on every coarse cell (zero coarse integral!)
      2. `reconstruct(coarse, detail) == u_f` to machine precision
      3. Thresholding `detail` preserves the exact global spherical integral.
    """

    def __init__(self, transfer: TransferPair, *, cg_tol: float = 1e-14, cg_max_iter: int = 80):
        if not isinstance(transfer, TransferPair):
            raise TypeError("TransferPair required")
        if isinstance(cg_tol, bool) or not isinstance(cg_tol, (int, float)) or not math.isfinite(cg_tol) or float(cg_tol) <= 0.0:
            raise ValueError("cg_tol must be a finite positive number")
        if isinstance(cg_max_iter, bool) or not isinstance(cg_max_iter, int) or cg_max_iter < 1:
            raise ValueError("cg_max_iter must be an integer >= 1")
        self.transfer = transfer
        self.cg_tol = float(cg_tol)
        self.cg_max_iter = int(cg_max_iter)

    def _solve_gram(self, rhs: np.ndarray) -> np.ndarray:
        """Solve the symmetric positive-definite coarse Gram system (M_c R P) x = M_c rhs via CG."""
        # Note: M_c (R P) = (M_f P)^T P = P^T M_f P is strictly SPD with condition number < 3!
        raw = np.asarray(rhs)
        if raw.dtype.kind not in "fiu":
            raise ValueError("Gram RHS must be a numeric array")
        rhs_arr = raw.astype(np.float64, copy=False)
        if rhs_arr.shape[0] != self.transfer.coarse_count:
            raise ValueError("coarse field length mismatch")
        if not np.isfinite(rhs_arr).all():
            raise ValueError("Gram RHS must contain finite values")

        scale = np.max(np.abs(rhs_arr), axis=0, keepdims=True)
        if bool(np.all(scale == 0.0)):
            return np.zeros_like(rhs_arr)
        safe_scale = np.where(scale > 0.0, scale, 1.0)
        rhs_s = rhs_arr / safe_scale

        mc_raw = self.transfer.coarse_areas
        mc_norm = (mc_raw / float(np.mean(mc_raw))).reshape((-1,) + (1,) * (rhs_s.ndim - 1))
        b = mc_norm * rhs_s
        x = rhs_s.copy()

        def apply_sym(v):
            return mc_norm * self.transfer.restrict(self.transfer.prolong(v))

        r = b - apply_sym(x)
        p = r.copy()
        rs_old = np.sum(r * r, axis=0, keepdims=True)
        b_norm = np.sum(b * b, axis=0, keepdims=True)
        tol2 = self.cg_tol ** 2
        converged = bool(np.all(rs_old <= tol2 * b_norm))
        for _ in range(self.cg_max_iter):
            if converged:
                break
            ap = apply_sym(p)
            denom = np.sum(p * ap, axis=0, keepdims=True)
            active = (rs_old > tol2 * b_norm) & (denom > 0.0)
            safe_denom = np.where(active, denom, 1.0)
            alpha = np.where(active, rs_old / safe_denom, 0.0)
            x = x + alpha * p
            r = r - alpha * ap
            rs_new = np.sum(r * r, axis=0, keepdims=True)
            safe_rs = np.where(rs_old > 0.0, rs_old, 1.0)
            beta = np.where(active & (rs_old > 0.0), rs_new / safe_rs, 0.0)
            p = r + beta * p
            rs_old = rs_new
            if bool(np.all(rs_old <= tol2 * b_norm)):
                converged = True
                break
        if not converged:
            rel = float(np.max(np.sqrt(rs_old / np.where(b_norm > 0.0, b_norm, 1.0))))
            raise RuntimeError(
                f"ConservativeWavelet Gram CG did not converge in {self.cg_max_iter} iterations (rel_res={rel:.3e})"
            )
        out = np.where(scale > 0.0, x * safe_scale, 0.0)
        if not np.isfinite(out).all():
            raise ValueError("ConservativeWavelet Gram solve produced non-finite values")
        return out

    def analyze(self, u_fine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward wavelet transform -> `(coarse_averages, area_orthogonal_detail)`."""
        raw = np.asarray(u_fine)
        if raw.dtype.kind not in "fiu":
            raise ValueError("u_fine must be a numeric array")
        u = raw.astype(np.float64, copy=False)
        if not np.isfinite(u).all():
            raise ValueError("u_fine must contain finite values")
        coarse = self.transfer.restrict(u)
        tilde_c = self._solve_gram(coarse)
        detail = u - self.transfer.prolong(tilde_c)
        return coarse, detail

    def reconstruct(self, coarse: np.ndarray, detail: np.ndarray) -> np.ndarray:
        """Inverse wavelet transform -> reconstructed fine field."""
        raw_d = np.asarray(detail)
        if raw_d.dtype.kind not in "fiu":
            raise ValueError("detail must be a numeric array")
        d = raw_d.astype(np.float64, copy=False)
        if not np.isfinite(d).all():
            raise ValueError("detail must contain finite values")
        tilde_c = self._solve_gram(coarse)
        return self.transfer.prolong(tilde_c) + d

    def compress(self, u_fine: np.ndarray, threshold: float) -> tuple[np.ndarray, float]:
        """Hard-threshold details while preserving exact global integral on every coarse cell."""
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or float(threshold) < 0.0:
            raise ValueError("threshold must be a finite nonnegative number")
        coarse, detail = self.analyze(u_fine)
        kept = np.where(np.abs(detail) >= threshold, detail, 0.0)
        # Re-project kept detail onto ker(R) so coarse integrals remain exact even after sparsifying!
        residual_c = self.transfer.restrict(kept)
        kept_orth = kept - self.transfer.prolong(self._solve_gram(residual_c))
        reconstructed = self.reconstruct(coarse, kept_orth)
        sparsity = float(np.mean(np.abs(detail) < threshold))
        return reconstructed, sparsity


def second_order_conservative_remap(
    values: np.ndarray,
    source_centers: np.ndarray,
    target_centers: np.ndarray,
    source_fv: FiniteVolumeTopology,
    geo: GeometricTopology,
    *,
    limiter: bool = True,
) -> np.ndarray:
    """2nd-order slope-limited conservative spherical remapping between levels.

    Uses tangent least-squares gradient reconstruction on each source cell's
    1-ring (from `source_fv`), Barth-Jespersen monotonicity limiting, and exact
    mass-corrected linear integration over `geo` overlap areas:
      - Exact global integral preservation: sum_I |T_I| u_out[I] == sum_j |S_j| u_in[j]
      - Discrete maximum principle when `limiter=True`
      - O(h^2) accuracy on smooth spherical fields (vs O(h) for 1st-order piecewise constant).

    Note: the tangent overlap-centroid displacement approximation
    `0.5 * (tgt_x - src_x)` is specifically tailored to symmetric straddling
    hierarchies (such as Catalan A3/A4 parent-child grids).
    """
    if type(limiter) is not bool:
        raise ValueError("limiter must be bool")
    raw_u = np.asarray(values)
    if raw_u.dtype.kind not in "fiu":
        raise ValueError("values must be a numeric array")
    u = raw_u.astype(np.float64, copy=False)
    if u.ndim not in (1, 2):
        raise ValueError("values must be a 1D or 2D array")
    if not np.isfinite(u).all():
        raise ValueError("values must be finite")
    squeeze = u.ndim == 1
    if squeeze:
        u = u[:, None]
    n_src, channels = u.shape
    raw_src = np.asarray(source_centers)
    raw_tgt = np.asarray(target_centers)
    if raw_src.dtype.kind not in "fiu" or raw_tgt.dtype.kind not in "fiu":
        raise ValueError("source_centers and target_centers must be numeric arrays")
    src_x = raw_src.astype(np.float64, copy=False)
    tgt_x = raw_tgt.astype(np.float64, copy=False)
    if src_x.shape != (n_src, 3) or tgt_x.shape != (geo.output_count, 3):
        raise ValueError("source/target center shape mismatch")
    if not np.isfinite(src_x).all() or not np.isfinite(tgt_x).all():
        raise ValueError("source_centers and target_centers must be finite")
    if not np.allclose(np.linalg.norm(src_x, axis=-1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("source_centers must be unit vectors on S^2")
    if not np.allclose(np.linalg.norm(tgt_x, axis=-1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("target_centers must be unit vectors on S^2")
    if source_fv.input_count != n_src or source_fv.output_count != n_src or geo.input_count != n_src:
        raise ValueError("source topology count mismatch")
    if (
        not np.array_equal(source_fv.topology.indices[:, 0], np.arange(n_src, dtype=source_fv.topology.indices.dtype))
        or source_fv.topology.input_ranks != geo.input_ranks
        or source_fv.topology.output_ranks != geo.input_ranks
    ):
        raise ValueError("source_fv must be full-domain rank-aligned with geo.input_ranks")

    # 1. Reconstruct 3D tangent gradients g_j (g_j . src_x[j] = 0) via 1-ring weighted least squares.
    nbr_idx = source_fv.topology.indices[:, 1:]  # [n_src, 6]
    grads = np.zeros((n_src, 3, channels), dtype=np.float64)

    for j in range(n_src):
        deg = int(source_fv.topology.degrees[j])
        nb = nbr_idx[j, :deg]
        xj = src_x[j]
        # Project neighbor displacements onto tangent plane at xj.
        dx = src_x[nb] - xj[None, :]
        dx = dx - (dx @ xj)[:, None] * xj[None, :]
        du = u[nb] - u[j][None, :]  # [deg, C]
        # Build orthonormal tangent frame (e1, e2) at xj.
        e1 = dx[0]
        e1_norm = float(np.linalg.norm(e1))
        if e1_norm <= 1e-15:
            continue
        e1 = e1 / e1_norm
        e2 = np.cross(xj, e1)
        e2 = e2 / float(np.linalg.norm(e2))
        A = np.stack((dx @ e1, dx @ e2), axis=-1)  # [deg, 2]
        # Normal equations (2x2 SPD) with inverse-distance weights.
        w = 1.0 / np.maximum(np.sum(A * A, axis=-1), 1e-24)
        AtW = A.T * w[None, :]
        G = AtW @ A
        rhs = AtW @ du  # [2, C]
        try:
            g2 = np.linalg.solve(G, rhs)  # [2, C]
        except np.linalg.LinAlgError:
            continue
        g3 = e1[:, None] * g2[0:1, :] + e2[:, None] * g2[1:2, :]  # [3, C]
        if limiter:
            # Barth-Jespersen limiter against 1-ring min/max across neighbor midpoints.
            u_min = np.minimum(u[j], np.min(u[nb], axis=0))
            u_max = np.maximum(u[j], np.max(u[nb], axis=0))
            delta = 0.5 * (dx @ g3)  # [deg, C]
            alpha = np.ones(channels, dtype=np.float64)
            for c in range(channels):
                d_c = delta[:, c]
                for val in d_c:
                    if val > 1e-15:
                        alpha[c] = min(alpha[c], (u_max[c] - u[j, c]) / val)
                    elif val < -1e-15:
                        alpha[c] = min(alpha[c], (u_min[c] - u[j, c]) / val)
            alpha = np.clip(alpha, 0.0, 1.0)
            g3 = g3 * alpha[None, :]
        grads[j] = g3

    # 2. Evaluate slope-corrected overlap integral on each target cell, with exact zero-mean
    #    correction over each source cell's outgoing overlaps so global mass is preserved identically!
    n_tgt = geo.output_count
    row_ids = np.repeat(np.arange(n_tgt, dtype=np.int64), np.diff(geo.offsets))
    col_ids = geo.csr_indices.astype(np.int64)
    ov = geo.overlap_areas  # [nnz]

    # Tangent displacement from source center to overlap sub-cell centroid
    # (~0.5*(tgt_x - src_x), which simultaneously matches the geometric centroid
    # of edge-straddling overlaps AND cancels the O(h^2) Hermite curvature error
    # on symmetric child pairs!).
    disp = 0.5 * (tgt_x[row_ids] - src_x[col_ids])
    disp = disp - np.sum(disp * src_x[col_ids], axis=-1, keepdims=True) * src_x[col_ids]
    # Exact per-source centroid shift removal: sum_{I} ov_{I,j} * disp_{I,j} = 0 -> guarantees
    # sum_{I} ov_{I,j} * (g_j . disp_corr_{I,j}) == 0 identically for EVERY source cell j!
    sum_ov = np.bincount(col_ids, weights=ov, minlength=n_src)
    mean_disp = np.zeros((n_src, 3), dtype=np.float64)
    for d in range(3):
        mean_disp[:, d] = np.bincount(col_ids, weights=ov * disp[:, d], minlength=n_src) / np.maximum(sum_ov, 1e-30)
    disp_corr = disp - mean_disp[col_ids]

    slope_term = np.einsum("ek,ekc->ec", disp_corr, grads[col_ids])  # [nnz, C]
    edge_vals = u[col_ids] + slope_term
    if limiter:
        # Clamp per-edge value to local neighborhood bounds while keeping exact conservation
        # via a single scalar blend beta in [0, 1] per source cell.
        # Compute local source cell min/max over its 1-ring.
        s_min = np.empty((n_src, channels), dtype=np.float64)
        s_max = np.empty((n_src, channels), dtype=np.float64)
        for j in range(n_src):
            deg = int(source_fv.topology.degrees[j])
            nb = nbr_idx[j, :deg]
            s_min[j] = np.minimum(u[j], np.min(u[nb], axis=0))
            s_max[j] = np.maximum(u[j], np.max(u[nb], axis=0))
        beta = np.ones((n_src, channels), dtype=np.float64)
        hi_excess = edge_vals > s_max[col_ids] + 1e-15
        lo_excess = edge_vals < s_min[col_ids] - 1e-15
        if np.any(hi_excess) or np.any(lo_excess):
            for e in np.flatnonzero(np.any(hi_excess | lo_excess, axis=1)):
                j = int(col_ids[e])
                for c in range(channels):
                    s_val = slope_term[e, c]
                    if s_val > 1e-15 and edge_vals[e, c] > s_max[j, c]:
                        beta[j, c] = min(beta[j, c], max(0.0, (s_max[j, c] - u[j, c]) / s_val))
                    elif s_val < -1e-15 and edge_vals[e, c] < s_min[j, c]:
                        beta[j, c] = min(beta[j, c], max(0.0, (s_min[j, c] - u[j, c]) / s_val))
            edge_vals = u[col_ids] + beta[col_ids] * slope_term

    weighted = edge_vals * ov[:, None]
    out = np.add.reduceat(weighted, geo.offsets[:-1], axis=0) / geo.output_areas[:, None]
    return out[:, 0] if squeeze else out
