//! Conservation-guaranteed spherical wavelet codec and Zarr-V3-compatible shard framing.
//!
//! For any multi-level Catalan spherical hierarchy with exact area-overlap
//! restriction $R$ ($R_{I, j} = |C_I \cap F_j| / |C_I|$) and mass-adjoint
//! prolongation $P = M_f^{-1} R^T M_c$ ($P_{j, I} = |C_I \cap F_j| / |F_j|$):
//!
//! - Area-orthogonal lifting wavelet decomposition:
//!   $$c = R u_f, \qquad \tilde{c} = (R P)^{-1} c, \qquad d = u_f - P \tilde{c}$$
//!   guarantees $R d = 0$ identically on every coarse cell $I$.
//! - Exact conservation under arbitrary lossy quantization $\hat{d} = Q_\Delta(d)$:
//!   reconstructing via
//!   $$\hat{u}_f = P (R P)^{-1} (c - R \hat{d}) + \hat{d}$$
//!   projects $\hat{d}$ onto $\ker(R)$ so that $R \hat{u}_f = c$ on every coarse
//!   cell to `< 1e-14` and global spherical mass $\sum_j A_j \hat{u}_{f, j}$ is
//!   preserved to `< 1e-14`.
//! - Simultaneous hard $L_\infty$ error bound $\|\hat{u}_f - u_f\|_\infty \le \epsilon$:
//!   Iterative Projected Exception Refinement (IPER) stores a sparse FP64 residual
//!   table projected through $\Pi_{\text{total}} = I - P_{\text{total}} (R_{\text{total}} P_{\text{total}})^{-1} R_{\text{total}}$,
//!   which is strictly $M_f$-orthogonal and monotonically reduces $L^2(M_f)$ error
//!   at every step until every cell satisfies $|\hat{u}_j - u_j| \le \epsilon$.
//! - Progressive Level-of-Detail (LoD) & region streaming:
//!   the self-describing `CATWSHD1` binary shard stores the coarse base band first
//!   (with its own integrity digest for prefix-only Range GETs), followed by
//!   Hilbert-ordered quantized detail blocks, a sparse exception table, a
//!   Zarr-V3-style trailing byte-offset shard index, and a full SHA-256 digest.

use crate::hex_a3::{Aperture, HexA3, HexCell, HexError};
use crate::native::{
    Family, GeometricHierarchyStencil, HierarchyRelation, NativeError, NativeGrid,
};
use crate::spatiotemporal::{
    SpacetimeConfig, SpacetimeCurve, SpacetimeKey, SpacetimeRegime, hilbert_encode,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// 8-byte binary shard magic (`"CATWSHD1"`).
pub const SHARD_MAGIC: &[u8; 8] = b"CATWSHD1";

/// Format schema identifier for Catalan conservative wavelet shards.
pub const SHARD_SCHEMA: &str = "catalan-wavelet-shard-v1";

/// Zarr V3 codec identifier for conservative spherical wavelet encoding.
pub const ZARR_CODEC_NAME: &str = "catalan-conservative-wavelet-v1";

/// Binary shard format version.
pub const SHARD_VERSION: u8 = 1;

const HEADER_BYTES: usize = 44;
const LEVEL_META_BYTES: usize = 16;
const ORDERING_DIGEST_BYTES: usize = 8;
const FOOTER_BYTES: usize = 48; // exception_offset (u64) + index_offset (u64) + sha256 (32)
const FLAG_INDEX_U64: u8 = 0x01;
const FLAG_ORDERING_DIGEST: u8 = 0x02;

const MODE_LOSSLESS: u8 = 0;
const MODE_ERROR_BOUNDED: u8 = 1;

const BLOCK_CODEC_RLE_VARINT: u8 = 1;
const BLOCK_CODEC_BITPACK: u8 = 2;
const BLOCK_CODEC_RICE: u8 = 3;

const DEFAULT_CG_TOL: f64 = 1e-15;
const DEFAULT_CG_MAX_ITER: usize = 250;
const CSR_CLOSURE_TOL: f64 = 1e-6;
const MAX_QUANT_INT: i64 = 1i64 << 58;

/// Typed errors returned by spherical wavelet decomposition and shard encoding/decoding.
#[derive(Debug, thiserror::Error)]
pub enum CodecError {
    #[error("invalid codec parameter: {0}")]
    InvalidParameter(String),
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("corrupt wavelet shard: {0}")]
    CorruptShard(String),
    #[error("shard SHA-256 checksum mismatch")]
    ChecksumMismatch,
    #[error("L-infinity error bound exceeded: max_error={max_error:.3e} > abs_tol={abs_tol:.3e}")]
    ErrorBoundExceeded { max_error: f64, abs_tol: f64 },
    #[error("Gram CG solver failed to converge: residual={residual:.3e} after {iterations} iters")]
    ConvergenceFailure { residual: f64, iterations: usize },
    #[error(transparent)]
    Native(#[from] NativeError),
    #[error(transparent)]
    Hex(#[from] HexError),
}

/// Explicit CSR description of one coarse-to-fine spherical area-overlap transition.
#[derive(Clone, Debug)]
pub struct CsrOverlapLevel {
    pub coarse_count: usize,
    pub fine_count: usize,
    pub coarse_areas: Vec<f64>,
    pub fine_areas: Vec<f64>,
    pub r_offsets: Vec<usize>,
    pub r_indices: Vec<usize>,
    pub overlap_areas: Vec<f64>,
    /// Optional Hilbert/spatial permutation (`position -> fine_cell_index`) of length `fine_count`.
    pub fine_order: Option<Vec<usize>>,
}

/// Single coarse-to-fine conservative transfer pair $(R, P)$ with exact mass adjointness.
#[derive(Clone, Debug)]
pub struct WaveletLevel {
    coarse_count: usize,
    fine_count: usize,
    coarse_areas: Vec<f64>,
    fine_areas: Vec<f64>,
    r_offsets: Vec<usize>,
    r_indices: Vec<usize>,
    r_values: Vec<f64>,
    p_offsets: Vec<usize>,
    p_indices: Vec<usize>,
    p_values: Vec<f64>,
    fine_hilbert_order: Vec<usize>,
    fine_rank_to_hilbert: Vec<usize>,
}

impl WaveletLevel {
    #[allow(clippy::too_many_arguments)]
    fn build(
        coarse_count: usize,
        fine_count: usize,
        coarse_areas: Vec<f64>,
        fine_areas: Vec<f64>,
        r_offsets: Vec<usize>,
        r_indices: Vec<usize>,
        overlap_areas: &[f64],
        fine_order: Option<Vec<usize>>,
    ) -> Result<Self, CodecError> {
        if coarse_count == 0 || fine_count == 0 {
            return Err(CodecError::InvalidParameter(
                "coarse_count and fine_count must be positive".to_string(),
            ));
        }
        if coarse_areas.len() != coarse_count {
            return Err(CodecError::DimensionMismatch {
                expected: coarse_count,
                actual: coarse_areas.len(),
            });
        }
        if fine_areas.len() != fine_count {
            return Err(CodecError::DimensionMismatch {
                expected: fine_count,
                actual: fine_areas.len(),
            });
        }
        if coarse_areas.iter().any(|&a| !a.is_finite() || a <= 0.0) {
            return Err(CodecError::InvalidParameter(
                "coarse_areas must be finite and strictly positive".to_string(),
            ));
        }
        if fine_areas.iter().any(|&a| !a.is_finite() || a <= 0.0) {
            return Err(CodecError::InvalidParameter(
                "fine_areas must be finite and strictly positive".to_string(),
            ));
        }
        if r_offsets.len() != coarse_count + 1 {
            return Err(CodecError::DimensionMismatch {
                expected: coarse_count + 1,
                actual: r_offsets.len(),
            });
        }
        let nnz = r_indices.len();
        if overlap_areas.len() != nnz {
            return Err(CodecError::DimensionMismatch {
                expected: nnz,
                actual: overlap_areas.len(),
            });
        }
        if r_offsets[0] != 0 || *r_offsets.last().unwrap_or(&0) != nnz {
            return Err(CodecError::InvalidParameter(
                "CSR offsets must begin at 0 and end at nnz".to_string(),
            ));
        }
        for w in r_offsets.windows(2) {
            if w[0] > w[1] {
                return Err(CodecError::InvalidParameter(
                    "CSR offsets must be non-decreasing".to_string(),
                ));
            }
        }
        if overlap_areas.iter().any(|&a| !a.is_finite() || a <= 0.0) {
            return Err(CodecError::InvalidParameter(
                "overlap_areas must be finite and strictly positive".to_string(),
            ));
        }

        let mut r_values = vec![0.0; nnz];
        let mut fine_incoming = vec![0.0; fine_count];
        let mut p_counts = vec![0usize; fine_count];

        for row in 0..coarse_count {
            let start = r_offsets[row];
            let end = r_offsets[row + 1];
            if start == end {
                return Err(CodecError::InvalidParameter(
                    "empty coarse row in overlap stencil".to_string(),
                ));
            }
            let mut row_sum = 0.0;
            for k in start..end {
                let col = r_indices[k];
                if col >= fine_count {
                    return Err(CodecError::InvalidParameter(
                        "CSR column index out of fine_count range".to_string(),
                    ));
                }
                let ov = overlap_areas[k];
                row_sum += ov;
                r_values[k] = ov / coarse_areas[row];
                fine_incoming[col] += ov;
                p_counts[col] += 1;
            }
            if (row_sum / coarse_areas[row] - 1.0).abs() > CSR_CLOSURE_TOL {
                return Err(CodecError::InvalidParameter(
                    "coarse row overlap areas do not close to coarse cell area".to_string(),
                ));
            }
        }

        for (j, (&inc, &fa)) in fine_incoming.iter().zip(&fine_areas).enumerate() {
            if p_counts[j] == 0 || (inc / fa - 1.0).abs() > CSR_CLOSURE_TOL {
                return Err(CodecError::InvalidParameter(
                    "fine column overlap areas do not close to fine cell area".to_string(),
                ));
            }
        }

        let mut p_offsets = Vec::with_capacity(fine_count + 1);
        p_offsets.push(0);
        let mut acc = 0usize;
        for &c in &p_counts {
            acc += c;
            p_offsets.push(acc);
        }
        let mut p_cursor = p_offsets[..fine_count].to_vec();
        let mut p_indices = vec![0usize; nnz];
        let mut p_values = vec![0.0; nnz];
        for row in 0..coarse_count {
            for k in r_offsets[row]..r_offsets[row + 1] {
                let col = r_indices[k];
                let slot = p_cursor[col];
                p_cursor[col] += 1;
                p_indices[slot] = row;
                p_values[slot] = overlap_areas[k] / fine_areas[col];
            }
        }

        let fine_hilbert_order = match fine_order {
            Some(order) => {
                validate_permutation(&order, fine_count)?;
                order
            }
            None => (0..fine_count).collect(),
        };
        let mut fine_rank_to_hilbert = vec![0usize; fine_count];
        for (pos, &cell) in fine_hilbert_order.iter().enumerate() {
            fine_rank_to_hilbert[cell] = pos;
        }

        Ok(Self {
            coarse_count,
            fine_count,
            coarse_areas,
            fine_areas,
            r_offsets,
            r_indices,
            r_values,
            p_offsets,
            p_indices,
            p_values,
            fine_hilbert_order,
            fine_rank_to_hilbert,
        })
    }

    /// Number of coarse cells at this transition.
    pub fn coarse_count(&self) -> usize {
        self.coarse_count
    }

    /// Number of fine cells at this transition.
    pub fn fine_count(&self) -> usize {
        self.fine_count
    }

    /// Coarse cell areas $M_c$.
    pub fn coarse_areas(&self) -> &[f64] {
        &self.coarse_areas
    }

    /// Fine cell areas $M_f$.
    pub fn fine_areas(&self) -> &[f64] {
        &self.fine_areas
    }

    /// Hilbert spatial ordering permutation (`hilbert_position -> fine_cell_index`).
    pub fn fine_hilbert_order(&self) -> &[usize] {
        &self.fine_hilbert_order
    }

    /// Inverse Hilbert ordering (`fine_cell_index -> hilbert_position`).
    pub fn fine_rank_to_hilbert(&self) -> &[usize] {
        &self.fine_rank_to_hilbert
    }

    /// Area-conservative restriction $c = R u_f$.
    pub fn restrict(&self, u_fine: &[f64]) -> Result<Vec<f64>, CodecError> {
        if u_fine.len() != self.fine_count {
            return Err(CodecError::DimensionMismatch {
                expected: self.fine_count,
                actual: u_fine.len(),
            });
        }
        let mut out = vec![0.0; self.coarse_count];
        for (row, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in self.r_offsets[row]..self.r_offsets[row + 1] {
                sum += self.r_values[k] * u_fine[self.r_indices[k]];
            }
            *slot = sum;
        }
        Ok(out)
    }

    /// Mass-adjoint prolongation $u_f = P u_c = M_f^{-1} R^T M_c u_c$.
    pub fn prolong(&self, u_coarse: &[f64]) -> Result<Vec<f64>, CodecError> {
        if u_coarse.len() != self.coarse_count {
            return Err(CodecError::DimensionMismatch {
                expected: self.coarse_count,
                actual: u_coarse.len(),
            });
        }
        let mut out = vec![0.0; self.fine_count];
        for (row, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in self.p_offsets[row]..self.p_offsets[row + 1] {
                sum += self.p_values[k] * u_coarse[self.p_indices[k]];
            }
            *slot = sum;
        }
        Ok(out)
    }

    /// Solve the SPD coarse Gram system $(M_c R P) x = M_c \text{rhs}$ via Conjugate Gradient.
    pub fn solve_gram(
        &self,
        rhs: &[f64],
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CodecError> {
        if rhs.len() != self.coarse_count {
            return Err(CodecError::DimensionMismatch {
                expected: self.coarse_count,
                actual: rhs.len(),
            });
        }
        solve_spd_gram(
            &self.coarse_areas,
            rhs,
            |v| {
                let pf = self.prolong(v)?;
                self.restrict(&pf)
            },
            tol,
            max_iter,
        )
    }

    /// Collect coarse cell indices whose prolongation overlaps any cell in `fine_cells`.
    fn ancestor_coarse_cells(&self, fine_cells: &[usize]) -> Vec<usize> {
        let mut seen = vec![false; self.coarse_count];
        let mut out = Vec::new();
        for &f in fine_cells {
            for k in self.p_offsets[f]..self.p_offsets[f + 1] {
                let c = self.p_indices[k];
                if !seen[c] {
                    seen[c] = true;
                    out.push(c);
                }
            }
        }
        out
    }
}

/// Multi-level wavelet coefficients: exact coarsest averages $c_0$ plus
/// area-orthogonal detail bands $d_0, \dots, d_{k-1}$ satisfying $R_m d_m = 0$.
#[derive(Clone, Debug)]
pub struct WaveletCoeffs {
    /// Exact area-conservative averages at the coarsest level $L_0$.
    pub coarse: Vec<f64>,
    /// Detail bands ordered from coarsest transition $d_0$ (at $L_1$) to finest $d_{k-1}$ (at $L_k$).
    pub details: Vec<Vec<f64>>,
}

/// Multi-level conservative spherical wavelet hierarchy across consecutive levels $L_0 < L_1 < \dots < L_k$.
#[derive(Clone, Debug)]
pub struct WaveletHierarchy {
    levels: Vec<WaveletLevel>,
    cg_tol: f64,
    cg_max_iter: usize,
    coarse_level: Option<u8>,
    fine_level: Option<u8>,
}

impl WaveletHierarchy {
    /// Build a multi-level wavelet hierarchy directly from exact `NativeGrid` geometric overlap stencils.
    pub fn from_native_grid(
        grid: &NativeGrid,
        coarse_level: u8,
        fine_level: u8,
    ) -> Result<Self, CodecError> {
        if coarse_level >= fine_level {
            return Err(CodecError::InvalidParameter(
                "coarse_level must be strictly less than fine_level".to_string(),
            ));
        }

        let a4_pentakis = if grid.family() == Family::Hexagon4
            && grid.mesh().faces().len() == 60
            && grid.mesh().vertices().len() == 32
        {
            Some(HexA3::with_aperture(grid.mesh().clone(), Aperture::Four)?)
        } else {
            None
        };

        let mut levels = Vec::with_capacity(usize::from(fine_level - coarse_level));
        for lvl in coarse_level..fine_level {
            let stencil =
                grid.geometric_hierarchy_stencil(lvl, HierarchyRelation::Children, None)?;
            let fine_order = compute_native_hilbert_order(grid, a4_pentakis.as_ref(), lvl + 1)?;
            let level = level_from_geometric_stencil(&stencil, fine_order)?;
            levels.push(level);
        }

        Ok(Self {
            levels,
            cg_tol: DEFAULT_CG_TOL,
            cg_max_iter: DEFAULT_CG_MAX_ITER,
            coarse_level: Some(coarse_level),
            fine_level: Some(fine_level),
        })
    }

    /// Build a multi-level wavelet hierarchy directly from explicit CSR overlap levels
    /// ordered from coarsest transition (`L_0 -> L_1`) to finest (`L_{k-1} -> L_k`).
    pub fn from_csr(csr_levels: &[CsrOverlapLevel]) -> Result<Self, CodecError> {
        if csr_levels.is_empty() {
            return Err(CodecError::InvalidParameter(
                "at least one CSR overlap level is required".to_string(),
            ));
        }
        let mut levels: Vec<WaveletLevel> = Vec::with_capacity(csr_levels.len());
        for spec in csr_levels {
            let lvl = WaveletLevel::build(
                spec.coarse_count,
                spec.fine_count,
                spec.coarse_areas.clone(),
                spec.fine_areas.clone(),
                spec.r_offsets.clone(),
                spec.r_indices.clone(),
                &spec.overlap_areas,
                spec.fine_order.clone(),
            )?;
            if let Some(prev) = levels.last() {
                if prev.fine_count != lvl.coarse_count {
                    return Err(CodecError::DimensionMismatch {
                        expected: prev.fine_count,
                        actual: lvl.coarse_count,
                    });
                }
                for (&a, &b) in prev.fine_areas.iter().zip(&lvl.coarse_areas) {
                    if (a - b).abs() > CSR_CLOSURE_TOL * a.max(b) {
                        return Err(CodecError::InvalidParameter(
                            "adjacent hierarchy levels have inconsistent cell areas".to_string(),
                        ));
                    }
                }
            }
            levels.push(lvl);
        }
        Ok(Self {
            levels,
            cg_tol: DEFAULT_CG_TOL,
            cg_max_iter: DEFAULT_CG_MAX_ITER,
            coarse_level: None,
            fine_level: None,
        })
    }

    /// Configure Conjugate Gradient tolerance and iteration limit for $(R P)^{-1}$.
    pub fn with_cg_params(mut self, tol: f64, max_iter: usize) -> Result<Self, CodecError> {
        if !tol.is_finite() || tol <= 0.0 || max_iter == 0 {
            return Err(CodecError::InvalidParameter(
                "cg_tol must be finite positive and cg_max_iter >= 1".to_string(),
            ));
        }
        self.cg_tol = tol;
        self.cg_max_iter = max_iter;
        Ok(self)
    }

    /// Number of multi-level transitions $k \ge 1$.
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Access individual transfer levels from coarsest (`0`) to finest (`num_levels() - 1`).
    pub fn levels(&self) -> &[WaveletLevel] {
        &self.levels
    }

    /// Number of cells at the coarsest base level $L_0$.
    pub fn coarse_count(&self) -> usize {
        self.levels[0].coarse_count
    }

    /// Number of cells at the finest level $L_k$.
    pub fn fine_count(&self) -> usize {
        self.levels[self.levels.len() - 1].fine_count
    }

    /// Cell areas at the coarsest level $L_0$.
    pub fn coarse_areas(&self) -> &[f64] {
        &self.levels[0].coarse_areas
    }

    /// Cell areas at the finest level $L_k$.
    pub fn fine_areas(&self) -> &[f64] {
        &self.levels[self.levels.len() - 1].fine_areas
    }

    /// Optional native coarse level index if built via `from_native_grid`.
    pub fn coarse_level(&self) -> Option<u8> {
        self.coarse_level
    }

    /// Optional native fine level index if built via `from_native_grid`.
    pub fn fine_level(&self) -> Option<u8> {
        self.fine_level
    }

    /// Hilbert spatial ordering permutation at the finest level (`pos -> fine_cell_idx`).
    pub fn fine_hilbert_order(&self) -> &[usize] {
        &self.levels[self.levels.len() - 1].fine_hilbert_order
    }

    /// Deterministic 8-byte SHA-256 digest committing every level's `coarse_count`,
    /// `fine_count`, and `fine_order` permutation (`"catalan-wavelet-order-v1"`).
    ///
    /// Embedded in `CATWSHD1` shards with `FLAG_ORDERING_DIGEST` so decoding with
    /// a differently ordered `WaveletHierarchy` fails cleanly instead of silently
    /// scrambling fine detail blocks.
    pub fn ordering_digest(&self) -> [u8; 8] {
        let mut hasher = Sha256::new();
        hasher.update(b"catalan-wavelet-order-v1");
        hasher.update((self.levels.len() as u64).to_le_bytes());
        for lvl in &self.levels {
            hasher.update((lvl.coarse_count as u64).to_le_bytes());
            hasher.update((lvl.fine_count as u64).to_le_bytes());
            for &cell in &lvl.fine_hilbert_order {
                hasher.update((cell as u64).to_le_bytes());
            }
        }
        let digest = hasher.finalize();
        let mut out = [0u8; 8];
        out.copy_from_slice(&digest[..8]);
        out
    }

    /// Map a finest-level cell index to its Hilbert spatial block index.
    pub fn fine_block_for_cell(
        &self,
        cell_idx: usize,
        block_size: usize,
    ) -> Result<usize, CodecError> {
        if block_size == 0 {
            return Err(CodecError::InvalidParameter(
                "block_size must be positive".to_string(),
            ));
        }
        let finest = &self.levels[self.levels.len() - 1];
        if cell_idx >= finest.fine_count {
            return Err(CodecError::InvalidParameter(
                "cell_idx out of fine_count range".to_string(),
            ));
        }
        Ok(finest.fine_rank_to_hilbert[cell_idx] / block_size)
    }

    /// Map a set of finest-level cell indices (e.g., storm core or AMR tube) to sorted unique block IDs.
    pub fn fine_blocks_for_cells(
        &self,
        cell_indices: &[usize],
        block_size: usize,
    ) -> Result<Vec<usize>, CodecError> {
        if block_size == 0 {
            return Err(CodecError::InvalidParameter(
                "block_size must be positive".to_string(),
            ));
        }
        let finest = &self.levels[self.levels.len() - 1];
        let mut blocks = BTreeSet::new();
        for &idx in cell_indices {
            if idx >= finest.fine_count {
                return Err(CodecError::InvalidParameter(
                    "cell_idx out of fine_count range".to_string(),
                ));
            }
            blocks.insert(finest.fine_rank_to_hilbert[idx] / block_size);
        }
        Ok(blocks.into_iter().collect())
    }

    /// Composite area-conservative restriction $R_{\text{total}} = R_0 R_1 \cdots R_{k-1}$.
    pub fn restrict_total(&self, u_fine: &[f64]) -> Result<Vec<f64>, CodecError> {
        if u_fine.len() != self.fine_count() {
            return Err(CodecError::DimensionMismatch {
                expected: self.fine_count(),
                actual: u_fine.len(),
            });
        }
        let mut cur = u_fine.to_vec();
        for lvl in self.levels.iter().rev() {
            cur = lvl.restrict(&cur)?;
        }
        Ok(cur)
    }

    /// Composite mass-adjoint prolongation $P_{\text{total}} = P_{k-1} \cdots P_1 P_0$.
    pub fn prolong_total(&self, u_coarse: &[f64]) -> Result<Vec<f64>, CodecError> {
        if u_coarse.len() != self.coarse_count() {
            return Err(CodecError::DimensionMismatch {
                expected: self.coarse_count(),
                actual: u_coarse.len(),
            });
        }
        let mut cur = u_coarse.to_vec();
        for lvl in &self.levels {
            cur = lvl.prolong(&cur)?;
        }
        Ok(cur)
    }

    /// Solve the composite SPD coarse Gram system $(M_0 R_{\text{total}} P_{\text{total}}) x = M_0 \text{rhs}$.
    pub fn solve_total_gram(&self, rhs: &[f64]) -> Result<Vec<f64>, CodecError> {
        if rhs.len() != self.coarse_count() {
            return Err(CodecError::DimensionMismatch {
                expected: self.coarse_count(),
                actual: rhs.len(),
            });
        }
        solve_spd_gram(
            self.coarse_areas(),
            rhs,
            |v| {
                let pf = self.prolong_total(v)?;
                self.restrict_total(&pf)
            },
            self.cg_tol,
            self.cg_max_iter,
        )
    }

    /// Exact $M_f$-orthogonal projection onto $\ker(R_{\text{total}})$:
    /// $\Pi_{\text{total}}(v) = v - P_{\text{total}} (R_{\text{total}} P_{\text{total}})^{-1} R_{\text{total}} v$.
    pub fn project_total_kernel(&self, v: &[f64]) -> Result<Vec<f64>, CodecError> {
        if v.len() != self.fine_count() {
            return Err(CodecError::DimensionMismatch {
                expected: self.fine_count(),
                actual: v.len(),
            });
        }
        let r_v = self.restrict_total(v)?;
        let w = self.solve_total_gram(&r_v)?;
        let pw = self.prolong_total(&w)?;
        Ok(v.iter().zip(&pw).map(|(&a, &b)| a - b).collect())
    }

    /// Multi-level area-orthogonal wavelet decomposition:
    /// returns coarsest averages $c_0$ and detail bands $d_0, \dots, d_{k-1}$
    /// verifying $\|R_m d_m\|_\infty < 10^{-12} \cdot \max(\|c_{m+1}\|_\infty, 1)$.
    pub fn decompose(&self, u_fine: &[f64]) -> Result<WaveletCoeffs, CodecError> {
        if u_fine.len() != self.fine_count() {
            return Err(CodecError::DimensionMismatch {
                expected: self.fine_count(),
                actual: u_fine.len(),
            });
        }
        if u_fine.iter().any(|v| !v.is_finite()) {
            return Err(CodecError::InvalidParameter(
                "u_fine contains non-finite values".to_string(),
            ));
        }

        let k = self.levels.len();
        let mut details = vec![Vec::new(); k];
        let mut current = u_fine.to_vec();

        for m in (0..k).rev() {
            let lvl = &self.levels[m];
            let coarse = lvl.restrict(&current)?;
            let tilde_c = lvl.solve_gram(&coarse, self.cg_tol, self.cg_max_iter)?;
            let pred = lvl.prolong(&tilde_c)?;
            let detail: Vec<f64> = current.iter().zip(&pred).map(|(&u, &p)| u - p).collect();

            // Verify exact area orthogonality R_m d_m == 0.
            let orth_res = lvl.restrict(&detail)?;
            let max_orth = max_abs(&orth_res);
            let cur_abs = max_abs(&current);
            let scale = if cur_abs.is_finite() {
                cur_abs.max(1.0)
            } else {
                cur_abs
            };
            if !max_orth.is_finite() || !scale.is_finite() || max_orth > 1e-12 * scale {
                return Err(CodecError::ConvergenceFailure {
                    residual: max_orth / scale,
                    iterations: self.cg_max_iter,
                });
            }

            details[m] = detail;
            current = coarse;
        }

        Ok(WaveletCoeffs {
            coarse: current,
            details,
        })
    }

    /// Exact multi-level wavelet reconstruction from `WaveletCoeffs`.
    pub fn reconstruct(&self, coeffs: &WaveletCoeffs) -> Result<Vec<f64>, CodecError> {
        let k = self.levels.len();
        if coeffs.details.len() != k {
            return Err(CodecError::DimensionMismatch {
                expected: k,
                actual: coeffs.details.len(),
            });
        }
        if coeffs.coarse.len() != self.coarse_count() {
            return Err(CodecError::DimensionMismatch {
                expected: self.coarse_count(),
                actual: coeffs.coarse.len(),
            });
        }
        if coeffs.coarse.iter().any(|v| !v.is_finite()) {
            return Err(CodecError::InvalidParameter(
                "coarse coefficients contain non-finite values".to_string(),
            ));
        }

        let mut u = coeffs.coarse.clone();
        for (m, lvl) in self.levels.iter().enumerate() {
            let d = &coeffs.details[m];
            if d.len() != lvl.fine_count {
                return Err(CodecError::DimensionMismatch {
                    expected: lvl.fine_count,
                    actual: d.len(),
                });
            }
            if d.iter().any(|v| !v.is_finite()) {
                return Err(CodecError::InvalidParameter(
                    "detail coefficients contain non-finite values".to_string(),
                ));
            }
            let tilde_u = lvl.solve_gram(&u, self.cg_tol, self.cg_max_iter)?;
            let pred = lvl.prolong(&tilde_u)?;
            u = pred.iter().zip(d).map(|(&p, &dv)| p + dv).collect();
        }
        Ok(u)
    }

    /// Conservative multi-level reconstruction from coarsest $c_0$ and arbitrary (possibly
    /// quantized or partially zeroed) detail bands $\hat{d}_0, \dots, \hat{d}_{k-1}$.
    ///
    /// At every level $m$, projects $\hat{d}_m$ onto $\ker(R_m)$ in a single Gram solve:
    /// $\hat{u}_{m+1} = P_m (R_m P_m)^{-1} (\hat{u}_m - R_m \hat{d}_m) + \hat{d}_m$.
    /// Guarantees $R_0 \cdots R_{k-1} \hat{u}_k = c_0$ to `< 1e-14`.
    fn reconstruct_conservative(
        &self,
        coarse: &[f64],
        details: &[Vec<f64>],
    ) -> Result<Vec<f64>, CodecError> {
        let mut u = coarse.to_vec();
        for (m, lvl) in self.levels.iter().enumerate() {
            let d = &details[m];
            let r_d = lvl.restrict(d)?;
            let rhs: Vec<f64> = u.iter().zip(&r_d).map(|(&a, &b)| a - b).collect();
            let w = lvl.solve_gram(&rhs, self.cg_tol, self.cg_max_iter)?;
            let pw = lvl.prolong(&w)?;
            u = pw.iter().zip(d).map(|(&p, &dv)| p + dv).collect();
        }
        Ok(u)
    }

    /// Apply sparse exception list `(fine_cell_idx, val)` projected onto $\ker(R_{\text{total}})$.
    fn apply_projected_exceptions(
        &self,
        u_base: &[f64],
        exceptions: &[(u32, f64)],
    ) -> Result<Vec<f64>, CodecError> {
        if exceptions.is_empty() {
            return Ok(u_base.to_vec());
        }
        let n_fine = self.fine_count();
        let mut x = vec![0.0; n_fine];
        for &(idx, val) in exceptions {
            let i = idx as usize;
            if i >= n_fine {
                return Err(CodecError::CorruptShard(
                    "exception cell index out of range".to_string(),
                ));
            }
            x[i] += val;
        }
        let proj = self.project_total_kernel(&x)?;
        Ok(u_base.iter().zip(&proj).map(|(&u, &p)| u + p).collect())
    }
}

/// Finest-level quantization step multipliers of `abs_tol` tried by error-bounded
/// encoding, largest first; coarser levels use smaller steps.
const ERROR_BOUNDED_STEP_SCALES: [f64; 3] = [1.45, 1.05, 0.70];

/// Quantization mode for `ConservationCodec::encode_shard`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QuantizationMode {
    /// Lossless IEEE-754 FP64 storage of coarse band and multi-level wavelet details.
    Lossless,
    /// Lossy error-bounded quantization strictly enforcing BOTH
    /// $\|\hat{u} - u\|_\infty \le \text{abs\_tol}$ AND exact coarse-cell conservation
    /// $\|R \hat{u} - c\|_\infty < 10^{-13}$.
    ///
    /// The reconstruction itself carries floating-point rounding of order
    /// `1e-15 * max|u|`, so tolerances below roughly that floor cannot be met:
    /// encoding then returns `CodecError::ErrorBoundExceeded` instead of a shard
    /// (for example `abs_tol = 1e-9` on values near `1e8`). `abs_tol` must also be
    /// at most `f64::MAX / 1.45` so the quantization step stays finite.
    ErrorBounded { abs_tol: f64 },
}

/// Byte-offset entry in the trailing Zarr-V3-compatible shard index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShardIndexEntry {
    /// Byte offset from the start of the shard (`u64::MAX` for an empty / all-zero block).
    pub offset: u64,
    /// Byte length of the block (`u64::MAX` for an empty / all-zero block).
    pub nbytes: u64,
}

impl ShardIndexEntry {
    /// Sentinel matching Zarr V3 `sharding_indexed` for missing/all-zero inner chunks.
    pub const EMPTY: Self = Self {
        offset: u64::MAX,
        nbytes: u64::MAX,
    };

    /// Returns `true` iff this block is all-zero and occupies 0 bytes in the shard payload.
    pub const fn is_empty(self) -> bool {
        self.offset == u64::MAX && self.nbytes == u64::MAX
    }
}

/// Quantitative diagnostics recorded during shard encoding.
#[derive(Clone, Debug)]
pub struct CompressionStats {
    pub raw_bytes: usize,
    pub compressed_bytes: usize,
    pub compression_ratio: f64,
    pub coarse_bytes: usize,
    pub detail_bytes: usize,
    pub exception_count: usize,
    pub max_abs_error: f64,
    pub max_coarse_conservation_error: f64,
    pub global_mass_error: f64,
    pub zero_detail_fraction: f64,
    pub blocks_per_level: Vec<usize>,
}

/// Encoded self-describing `CATWSHD1` shard with verified diagnostics and Zarr-V3 metadata.
#[derive(Clone, Debug)]
pub struct EncodedWaveletShard {
    pub bytes: Vec<u8>,
    pub stats: CompressionStats,
    pub coarse_prefix_len: usize,
    pub block_size: usize,
    pub mode: QuantizationMode,
    pub fine_count: usize,
    pub coarse_count: usize,
    pub num_levels: usize,
}

impl EncodedWaveletShard {
    /// Exact prefix length covering the shard header and coarse base band for Range-GET previews.
    pub const fn coarse_prefix_len(&self) -> usize {
        self.coarse_prefix_len
    }

    /// Return a Zarr V3 `zarr.json`-compatible metadata descriptor for this shard.
    pub fn zarr_v3_metadata(&self) -> Value {
        let sha_hex = if self.bytes.len() >= 32 {
            hex_encode(&self.bytes[self.bytes.len() - 32..])
        } else {
            String::new()
        };
        let (mode_name, abs_tol) = match self.mode {
            QuantizationMode::Lossless => ("lossless", 0.0),
            QuantizationMode::ErrorBounded { abs_tol } => ("error_bounded", abs_tol),
        };
        json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [self.fine_count],
            "data_type": "float64",
            "chunk_grid": {
                "name": "regular",
                "configuration": { "chunk_shape": [self.fine_count] }
            },
            "chunk_key_encoding": {
                "name": "default",
                "configuration": { "separator": "/" }
            },
            "fill_value": 0.0,
            "codecs": [
                {
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [self.block_size],
                        "codecs": [
                            {
                                "name": ZARR_CODEC_NAME,
                                "configuration": {
                                    "schema": SHARD_SCHEMA,
                                    "version": SHARD_VERSION,
                                    "mode": mode_name,
                                    "abs_tol": abs_tol,
                                    "coarse_count": self.coarse_count,
                                    "fine_count": self.fine_count,
                                    "num_levels": self.num_levels,
                                    "hilbert_ordered": true,
                                    "conservation_guaranteed": true
                                }
                            }
                        ],
                        "index_codecs": [
                            { "name": "bytes", "configuration": { "endian": "little" } },
                            { "name": "sha256" }
                        ],
                        "index_location": "end"
                    }
                }
            ],
            "attributes": {
                "catalan_shard": {
                    "schema": SHARD_SCHEMA,
                    "sha256": sha_hex,
                    "coarse_prefix_bytes": self.coarse_prefix_len,
                    "raw_bytes": self.stats.raw_bytes,
                    "compressed_bytes": self.stats.compressed_bytes,
                    "compression_ratio": self.stats.compression_ratio,
                    "exception_count": self.stats.exception_count,
                    "max_abs_error": self.stats.max_abs_error,
                    "max_coarse_conservation_error": self.stats.max_coarse_conservation_error,
                    "global_mass_error": self.stats.global_mass_error,
                    "blocks_per_level": self.stats.blocks_per_level
                }
            }
        })
    }
}

/// Conservation-guaranteed spherical wavelet codec and progressive shard encoder/decoder.
#[derive(Clone, Debug)]
pub struct ConservationCodec {
    hierarchy: WaveletHierarchy,
}

impl ConservationCodec {
    /// Construct a codec bound to a validated multi-level `WaveletHierarchy`.
    pub fn new(hierarchy: WaveletHierarchy) -> Self {
        Self { hierarchy }
    }

    /// Borrow the underlying multi-level `WaveletHierarchy`.
    pub fn hierarchy(&self) -> &WaveletHierarchy {
        &self.hierarchy
    }

    /// Encode a fine-level spherical field into a self-describing `CATWSHD1` shard.
    pub fn encode_shard(
        &self,
        u_fine: &[f64],
        mode: QuantizationMode,
        block_size: usize,
    ) -> Result<EncodedWaveletShard, CodecError> {
        if block_size == 0 || block_size > u32::MAX as usize {
            return Err(CodecError::InvalidParameter(
                "block_size must be in 1..=u32::MAX".to_string(),
            ));
        }
        if let QuantizationMode::ErrorBounded { abs_tol } = mode
            && (!abs_tol.is_finite() || abs_tol <= 0.0)
        {
            return Err(CodecError::InvalidParameter(
                "abs_tol must be finite and strictly positive".to_string(),
            ));
        }
        if let QuantizationMode::ErrorBounded { abs_tol } = mode
            && ERROR_BOUNDED_STEP_SCALES
                .iter()
                .any(|&scale| !(scale * abs_tol).is_finite())
        {
            return Err(CodecError::InvalidParameter(format!(
                "abs_tol {abs_tol:e} is too large: its quantization step overflows f64 (abs_tol must be at most f64::MAX / {})",
                ERROR_BOUNDED_STEP_SCALES[0]
            )));
        }

        let coeffs = self.hierarchy.decompose(u_fine)?;
        let raw_bytes = u_fine.len() * 8;
        let k = self.hierarchy.num_levels();

        match mode {
            QuantizationMode::Lossless => {
                let mut per_level_blocks: Vec<Vec<Vec<u8>>> = Vec::with_capacity(k);
                let mut zero_count = 0usize;
                let mut total_details = 0usize;
                for (m, lvl) in self.hierarchy.levels.iter().enumerate() {
                    let d = &coeffs.details[m];
                    total_details += d.len();
                    let n_blocks = d.len().div_ceil(block_size);
                    let mut blocks = Vec::with_capacity(n_blocks);
                    for b in 0..n_blocks {
                        let start = b.saturating_mul(block_size);
                        let end = start.saturating_add(block_size).min(d.len());
                        let mut all_zero = true;
                        for pos in start..end {
                            let val = d[lvl.fine_hilbert_order[pos]];
                            if val == 0.0 {
                                zero_count += 1;
                            } else {
                                all_zero = false;
                            }
                        }
                        if all_zero {
                            blocks.push(Vec::new());
                        } else {
                            let mut buf = Vec::with_capacity((end - start) * 8);
                            for pos in start..end {
                                buf.extend_from_slice(
                                    &d[lvl.fine_hilbert_order[pos]].to_le_bytes(),
                                );
                            }
                            blocks.push(buf);
                        }
                    }
                    per_level_blocks.push(blocks);
                }

                let steps = vec![0.0; k];
                let exceptions: Vec<(u32, f64)> = Vec::new();
                let (bytes, coarse_prefix_len, detail_bytes) = serialize_shard(
                    &coeffs.coarse,
                    MODE_LOSSLESS,
                    0.0,
                    block_size,
                    self.hierarchy.fine_count(),
                    &self.hierarchy,
                    &steps,
                    &per_level_blocks,
                    &exceptions,
                )?;

                let u_hat = self
                    .hierarchy
                    .reconstruct_conservative(&coeffs.coarse, &coeffs.details)?;
                let (max_err, max_cons, mass_err) =
                    compute_verification_errors(&self.hierarchy, u_fine, &coeffs.coarse, &u_hat)?;
                let blocks_per_level: Vec<usize> = per_level_blocks.iter().map(Vec::len).collect();
                let compressed_bytes = bytes.len();

                Ok(EncodedWaveletShard {
                    bytes,
                    stats: CompressionStats {
                        raw_bytes,
                        compressed_bytes,
                        compression_ratio: raw_bytes as f64 / compressed_bytes as f64,
                        coarse_bytes: coeffs.coarse.len() * 8,
                        detail_bytes,
                        exception_count: 0,
                        max_abs_error: max_err,
                        max_coarse_conservation_error: max_cons,
                        global_mass_error: mass_err,
                        zero_detail_fraction: zero_count as f64 / total_details.max(1) as f64,
                        blocks_per_level,
                    },
                    coarse_prefix_len,
                    block_size,
                    mode,
                    fine_count: self.hierarchy.fine_count(),
                    coarse_count: self.hierarchy.coarse_count(),
                    num_levels: k,
                })
            }
            QuantizationMode::ErrorBounded { abs_tol } => {
                // Candidate quantization step multipliers: start aggressive for maximum
                // dead-zone sparsity; fall back to tighter steps if projection requires
                // more than ~2% exceptions so both smooth and rough fields stay compact.
                let candidate_scales: &[f64] = &ERROR_BOUNDED_STEP_SCALES;
                let mut best: Option<EncodedWaveletShard> = None;

                for (idx, &fine_scale) in candidate_scales.iter().enumerate() {
                    let cand = self.encode_error_bounded_candidate(
                        u_fine, &coeffs, abs_tol, block_size, fine_scale,
                    )?;
                    let exc_frac = cand.stats.exception_count as f64
                        / self.hierarchy.fine_count().max(1) as f64;
                    let is_better = best
                        .as_ref()
                        .is_none_or(|b| cand.bytes.len() < b.bytes.len());
                    if is_better {
                        best = Some(cand);
                    }
                    // If the aggressive candidate already needed almost no exceptions, stop early.
                    if idx == 0 && exc_frac <= 0.015 {
                        break;
                    }
                }

                best.ok_or(CodecError::ErrorBoundExceeded {
                    max_error: f64::INFINITY,
                    abs_tol,
                })
            }
        }
    }

    fn encode_error_bounded_candidate(
        &self,
        u_fine: &[f64],
        coeffs: &WaveletCoeffs,
        abs_tol: f64,
        block_size: usize,
        fine_scale: f64,
    ) -> Result<EncodedWaveletShard, CodecError> {
        let k = self.hierarchy.num_levels();
        let raw_bytes = u_fine.len() * 8;
        let mut steps = Vec::with_capacity(k);
        let mut q_details: Vec<Vec<i64>> = Vec::with_capacity(k);
        let mut dq_details: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut zero_count = 0usize;
        let mut total_details = 0usize;

        for m in 0..k {
            // Allocate tighter quantization steps to coarser intermediate levels
            // (which have 4x..16x fewer cells) so coarse-level error doesn't consume
            // the finest-level L_infinity budget.
            let step = if m + 1 == k {
                fine_scale * abs_tol
            } else {
                let depth_from_finest = (k - 1 - m) as i32;
                (0.55 * fine_scale / (1.5_f64.powi(depth_from_finest - 1))) * abs_tol
            };
            let step = step.max(f64::MIN_POSITIVE);
            steps.push(step);

            let d = &coeffs.details[m];
            total_details += d.len();
            let mut q = Vec::with_capacity(d.len());
            let mut dq = Vec::with_capacity(d.len());
            for &val in d {
                let qi = quantize_scalar(val, step);
                if qi == 0 {
                    zero_count += 1;
                }
                q.push(qi);
                dq.push((qi as f64) * step);
            }
            q_details.push(q);
            dq_details.push(dq);
        }

        // Base conservative reconstruction matching the decoder bit-for-bit.
        let u_base = self
            .hierarchy
            .reconstruct_conservative(&coeffs.coarse, &dq_details)?;

        // Iterative Projected Exception Refinement (IPER): guarantees BOTH
        // hard L_infinity <= abs_tol AND exact coarse conservation R u_hat == c_0!
        let exceptions = compute_projected_exceptions(&self.hierarchy, u_fine, &u_base, abs_tol)?;
        let u_hat = self
            .hierarchy
            .apply_projected_exceptions(&u_base, &exceptions)?;

        let (max_err, max_cons, mass_err) =
            compute_verification_errors(&self.hierarchy, u_fine, &coeffs.coarse, &u_hat)?;
        if !max_err.is_finite() || max_err > abs_tol {
            return Err(CodecError::ErrorBoundExceeded {
                max_error: max_err,
                abs_tol,
            });
        }
        let u_abs = max_abs(u_fine);
        let scale = if u_abs.is_finite() {
            u_abs.max(1.0)
        } else {
            u_abs
        };
        if !max_cons.is_finite() || !scale.is_finite() || max_cons > 1e-12 * scale {
            return Err(CodecError::ConvergenceFailure {
                residual: max_cons / scale,
                iterations: self.hierarchy.cg_max_iter,
            });
        }

        // Partition each quantized detail band into Hilbert-ordered blocks and compress.
        let mut per_level_blocks: Vec<Vec<Vec<u8>>> = Vec::with_capacity(k);
        for (m, lvl) in self.hierarchy.levels.iter().enumerate() {
            let q = &q_details[m];
            let n_blocks = q.len().div_ceil(block_size);
            let mut blocks = Vec::with_capacity(n_blocks);
            for b in 0..n_blocks {
                let start = b.saturating_mul(block_size);
                let end = start.saturating_add(block_size).min(q.len());
                let block_vals: Vec<i64> = (start..end)
                    .map(|pos| q[lvl.fine_hilbert_order[pos]])
                    .collect();
                blocks.push(encode_int_block(&block_vals));
            }
            per_level_blocks.push(blocks);
        }

        let (bytes, coarse_prefix_len, detail_bytes) = serialize_shard(
            &coeffs.coarse,
            MODE_ERROR_BOUNDED,
            abs_tol,
            block_size,
            self.hierarchy.fine_count(),
            &self.hierarchy,
            &steps,
            &per_level_blocks,
            &exceptions,
        )?;
        let blocks_per_level: Vec<usize> = per_level_blocks.iter().map(Vec::len).collect();
        let compressed_bytes = bytes.len();

        Ok(EncodedWaveletShard {
            bytes,
            stats: CompressionStats {
                raw_bytes,
                compressed_bytes,
                compression_ratio: raw_bytes as f64 / compressed_bytes as f64,
                coarse_bytes: coeffs.coarse.len() * 8,
                detail_bytes,
                exception_count: exceptions.len(),
                max_abs_error: max_err,
                max_coarse_conservation_error: max_cons,
                global_mass_error: mass_err,
                zero_detail_fraction: zero_count as f64 / total_details.max(1) as f64,
                blocks_per_level,
            },
            coarse_prefix_len,
            block_size,
            mode: QuantizationMode::ErrorBounded { abs_tol },
            fine_count: self.hierarchy.fine_count(),
            coarse_count: self.hierarchy.coarse_count(),
            num_levels: k,
        })
    }

    /// Decode ONLY the coarse base band $c_0$ from either a full shard or a truncated
    /// coarse prefix slice (`&bytes[..coarse_prefix_len]`), without touching fine detail blocks.
    pub fn decode_coarse_preview(&self, bytes: &[u8]) -> Result<Vec<f64>, CodecError> {
        let header = parse_header(bytes)?;
        self.validate_header_matches_hierarchy(&header)?;
        let prefix_len = header.coarse_prefix_len as usize;
        if bytes.len() < prefix_len {
            return Err(CodecError::CorruptShard(
                "shard truncated inside coarse base band".to_string(),
            ));
        }
        verify_coarse_digest(bytes, &header)?;
        read_f64_slice(
            &bytes[HEADER_BYTES..prefix_len],
            header.coarse_count as usize,
        )
    }

    /// Decode the full fine-level field from a `CATWSHD1` shard, verifying SHA-256 integrity
    /// and reconstructing with exact coarse-cell and global mass conservation.
    pub fn decode_shard(&self, bytes: &[u8]) -> Result<Vec<f64>, CodecError> {
        let parsed = self.parse_and_verify_full_shard(bytes)?;
        let k = self.hierarchy.num_levels();
        let mut details = Vec::with_capacity(k);

        for (m, lvl) in self.hierarchy.levels.iter().enumerate() {
            let mut d = vec![0.0; lvl.fine_count];
            let block_size = parsed.header.block_size as usize;
            for (b, &entry) in parsed.index[m].iter().enumerate() {
                if entry.is_empty() {
                    continue;
                }
                let start = b.saturating_mul(block_size);
                let end = start.saturating_add(block_size).min(lvl.fine_count);
                let slice = slice_entry(bytes, entry, parsed.data_start, parsed.exception_offset)?;
                decode_block_into(
                    parsed.header.mode_flag,
                    parsed.level_meta[m].quant_step,
                    slice,
                    &lvl.fine_hilbert_order[start..end],
                    &mut d,
                )?;
            }
            details.push(d);
        }

        let u_base = self
            .hierarchy
            .reconstruct_conservative(&parsed.coarse, &details)?;
        let u_hat = self
            .hierarchy
            .apply_projected_exceptions(&u_base, &parsed.exceptions)?;
        if !u_hat.iter().all(|v| v.is_finite()) {
            return Err(CodecError::CorruptShard(
                "non-finite reconstructed field value".to_string(),
            ));
        }
        Ok(u_hat)
    }

    /// Progressive partial streaming decode: decodes fine detail ONLY inside the
    /// requested finest-level spatial blocks `selected_blocks` (plus their required
    /// ancestor blocks at intermediate levels and in-region exceptions), while
    /// keeping smooth coarse background elsewhere and STILL conserving every coarse
    /// cell integral and global mass to `< 1e-13`.
    pub fn decode_region_blocks(
        &self,
        bytes: &[u8],
        selected_blocks: &[usize],
    ) -> Result<Vec<f64>, CodecError> {
        let parsed = self.parse_and_verify_full_shard(bytes)?;
        let k = self.hierarchy.num_levels();
        let block_size = parsed.header.block_size as usize;
        let num_fine_blocks = parsed.index[k - 1].len();

        let mut fine_block_set = BTreeSet::new();
        for &b in selected_blocks {
            if b >= num_fine_blocks {
                return Err(CodecError::InvalidParameter(format!(
                    "selected block {b} out of range 0..{num_fine_blocks}"
                )));
            }
            fine_block_set.insert(b);
        }

        // Determine active block sets per level bottom-up from the selected finest blocks
        // so ancestor detail blocks feeding the selected region are also decoded.
        let mut active_blocks: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); k];
        active_blocks[k - 1] = fine_block_set;

        let mut active_fine_cells = Vec::new();
        let finest = &self.hierarchy.levels[k - 1];
        for &b in &active_blocks[k - 1] {
            let start = b.saturating_mul(block_size);
            let end = start.saturating_add(block_size).min(finest.fine_count);
            active_fine_cells.extend_from_slice(&finest.fine_hilbert_order[start..end]);
        }

        let mut needed_cells = active_fine_cells.clone();
        for m in (1..k).rev() {
            let parents = self.hierarchy.levels[m].ancestor_coarse_cells(&needed_cells);
            let parent_lvl = &self.hierarchy.levels[m - 1];
            let mut next_needed = Vec::new();
            for c in parents {
                let blk = parent_lvl.fine_rank_to_hilbert[c] / block_size;
                if active_blocks[m - 1].insert(blk) {
                    let start = blk.saturating_mul(block_size);
                    let end = start.saturating_add(block_size).min(parent_lvl.fine_count);
                    next_needed.extend_from_slice(&parent_lvl.fine_hilbert_order[start..end]);
                }
            }
            needed_cells = next_needed;
        }

        let mut details = Vec::with_capacity(k);
        for (m, lvl) in self.hierarchy.levels.iter().enumerate() {
            let mut d = vec![0.0; lvl.fine_count];
            for &b in &active_blocks[m] {
                let entry = parsed.index[m][b];
                if entry.is_empty() {
                    continue;
                }
                let start = b.saturating_mul(block_size);
                let end = start.saturating_add(block_size).min(lvl.fine_count);
                let slice = slice_entry(bytes, entry, parsed.data_start, parsed.exception_offset)?;
                decode_block_into(
                    parsed.header.mode_flag,
                    parsed.level_meta[m].quant_step,
                    slice,
                    &lvl.fine_hilbert_order[start..end],
                    &mut d,
                )?;
            }
            details.push(d);
        }

        let u_base = self
            .hierarchy
            .reconstruct_conservative(&parsed.coarse, &details)?;

        // Apply only exceptions lying inside the selected finest-level spatial blocks.
        let mut selected_mask = vec![false; finest.fine_count];
        for &cell in &active_fine_cells {
            selected_mask[cell] = true;
        }
        let region_exceptions: Vec<(u32, f64)> = parsed
            .exceptions
            .into_iter()
            .filter(|&(idx, _)| selected_mask[idx as usize])
            .collect();

        let u_hat = self
            .hierarchy
            .apply_projected_exceptions(&u_base, &region_exceptions)?;
        if !u_hat.iter().all(|v| v.is_finite()) {
            return Err(CodecError::CorruptShard(
                "non-finite reconstructed field value".to_string(),
            ));
        }
        Ok(u_hat)
    }

    /// Inspect the verified Zarr-V3-compatible per-level byte-offset shard index.
    pub fn inspect_shard_index(
        &self,
        bytes: &[u8],
    ) -> Result<Vec<Vec<ShardIndexEntry>>, CodecError> {
        let parsed = self.parse_and_verify_full_shard(bytes)?;
        Ok(parsed.index)
    }

    /// Extract a Zarr V3 `zarr.json`-compatible metadata descriptor directly from shard bytes.
    pub fn zarr_v3_shard_metadata(&self, bytes: &[u8]) -> Result<Value, CodecError> {
        let parsed = self.parse_and_verify_full_shard(bytes)?;
        let sha_hex = hex_encode(&bytes[bytes.len() - 32..]);
        let mode_name = if parsed.header.mode_flag == MODE_LOSSLESS {
            "lossless"
        } else {
            "error_bounded"
        };
        let blocks_per_level: Vec<usize> = parsed.index.iter().map(Vec::len).collect();
        let raw_bytes = self.hierarchy.fine_count() * 8;
        Ok(json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [parsed.header.fine_count],
            "data_type": "float64",
            "chunk_grid": {
                "name": "regular",
                "configuration": { "chunk_shape": [parsed.header.fine_count] }
            },
            "chunk_key_encoding": {
                "name": "default",
                "configuration": { "separator": "/" }
            },
            "fill_value": 0.0,
            "codecs": [
                {
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [parsed.header.block_size],
                        "codecs": [
                            {
                                "name": ZARR_CODEC_NAME,
                                "configuration": {
                                    "schema": SHARD_SCHEMA,
                                    "version": parsed.header.version,
                                    "mode": mode_name,
                                    "abs_tol": parsed.header.abs_tol,
                                    "coarse_count": parsed.header.coarse_count,
                                    "fine_count": parsed.header.fine_count,
                                    "num_levels": parsed.header.num_levels,
                                    "hilbert_ordered": true,
                                    "conservation_guaranteed": true
                                }
                            }
                        ],
                        "index_codecs": [
                            { "name": "bytes", "configuration": { "endian": "little" } },
                            { "name": "sha256" }
                        ],
                        "index_location": "end"
                    }
                }
            ],
            "attributes": {
                "catalan_shard": {
                    "schema": SHARD_SCHEMA,
                    "sha256": sha_hex,
                    "coarse_prefix_bytes": parsed.header.coarse_prefix_len,
                    "raw_bytes": raw_bytes,
                    "compressed_bytes": bytes.len(),
                    "compression_ratio": raw_bytes as f64 / bytes.len() as f64,
                    "exception_count": parsed.exceptions.len(),
                    "blocks_per_level": blocks_per_level
                }
            }
        }))
    }

    fn validate_header_matches_hierarchy(&self, h: &ShardHeader) -> Result<(), CodecError> {
        if usize::from(h.num_levels) != self.hierarchy.num_levels() {
            return Err(CodecError::DimensionMismatch {
                expected: self.hierarchy.num_levels(),
                actual: usize::from(h.num_levels),
            });
        }
        if h.coarse_count as usize != self.hierarchy.coarse_count() {
            return Err(CodecError::DimensionMismatch {
                expected: self.hierarchy.coarse_count(),
                actual: h.coarse_count as usize,
            });
        }
        if h.fine_count as usize != self.hierarchy.fine_count() {
            return Err(CodecError::DimensionMismatch {
                expected: self.hierarchy.fine_count(),
                actual: h.fine_count as usize,
            });
        }
        Ok(())
    }

    fn parse_and_verify_full_shard(&self, bytes: &[u8]) -> Result<ParsedShard, CodecError> {
        if bytes.len() < HEADER_BYTES + FOOTER_BYTES {
            return Err(CodecError::CorruptShard(
                "shard shorter than minimum header+footer length".to_string(),
            ));
        }

        // Verify full-shard SHA-256 first before trusting any offsets or counts.
        let payload_end = bytes.len() - 32;
        let expected_sha = &bytes[payload_end..];
        let actual_sha = Sha256::digest(&bytes[..payload_end]);
        if actual_sha.as_slice() != expected_sha {
            return Err(CodecError::ChecksumMismatch);
        }

        let header = parse_header(bytes)?;
        self.validate_header_matches_hierarchy(&header)?;
        verify_coarse_digest(bytes, &header)?;

        let footer_start = bytes.len() - FOOTER_BYTES;
        let exception_offset = read_u64_le(bytes, footer_start)?;
        let index_offset = read_u64_le(bytes, footer_start + 8)?;

        let prefix_len = header.coarse_prefix_len as usize;
        if prefix_len > footer_start {
            return Err(CodecError::CorruptShard(
                "coarse_prefix_len exceeds shard body".to_string(),
            ));
        }
        let coarse = read_f64_slice(
            &bytes[HEADER_BYTES..prefix_len],
            header.coarse_count as usize,
        )?;

        let k = self.hierarchy.num_levels();
        let meta_bytes = k
            .checked_mul(LEVEL_META_BYTES)
            .ok_or_else(|| CodecError::CorruptShard("level metadata size overflow".to_string()))?;
        let meta_end = prefix_len
            .checked_add(meta_bytes)
            .ok_or_else(|| CodecError::CorruptShard("level metadata end overflow".to_string()))?;
        let has_ordering_digest = (header.flags & FLAG_ORDERING_DIGEST) != 0;
        let data_start = if has_ordering_digest {
            meta_end
                .checked_add(ORDERING_DIGEST_BYTES)
                .ok_or_else(|| CodecError::CorruptShard("data_start overflow".to_string()))?
        } else {
            meta_end
        };
        if data_start > footer_start {
            return Err(CodecError::CorruptShard(
                "level metadata truncated".to_string(),
            ));
        }

        let block_size = header.block_size as usize;
        let mut level_meta = Vec::with_capacity(k);
        let mut total_blocks = 0usize;
        for m in 0..k {
            let off = prefix_len + m * LEVEL_META_BYTES;
            let band_len = read_u32_le(bytes, off)? as usize;
            let num_blocks = read_u32_le(bytes, off + 4)? as usize;
            let quant_step = read_f64_le(bytes, off + 8)?;
            let expected_len = self.hierarchy.levels[m].fine_count;
            if band_len != expected_len {
                return Err(CodecError::DimensionMismatch {
                    expected: expected_len,
                    actual: band_len,
                });
            }
            let expected_blocks = expected_len.div_ceil(block_size);
            if num_blocks != expected_blocks {
                return Err(CodecError::CorruptShard(
                    "level block count mismatch".to_string(),
                ));
            }
            if header.mode_flag == MODE_ERROR_BOUNDED {
                if !quant_step.is_finite() || quant_step <= 0.0 {
                    return Err(CodecError::CorruptShard(
                        "non-positive or non-finite quantization step".to_string(),
                    ));
                }
            } else if quant_step != 0.0 {
                return Err(CodecError::CorruptShard(
                    "lossless mode requires zero quant_step".to_string(),
                ));
            }
            total_blocks = total_blocks.checked_add(num_blocks).ok_or_else(|| {
                CodecError::CorruptShard("total block count overflow".to_string())
            })?;
            level_meta.push(LevelMeta {
                band_len,
                num_blocks,
                quant_step,
            });
        }

        if has_ordering_digest {
            let shard_ordering_digest = &bytes[meta_end..data_start];
            let expected_ordering_digest = self.hierarchy.ordering_digest();
            if shard_ordering_digest != expected_ordering_digest.as_slice() {
                return Err(CodecError::CorruptShard(
                    "cell ordering digest mismatch".to_string(),
                ));
            }
        }

        let exc_off = usize::try_from(exception_offset)
            .map_err(|_| CodecError::CorruptShard("exception_offset overflow".to_string()))?;
        let idx_off = usize::try_from(index_offset)
            .map_err(|_| CodecError::CorruptShard("index_offset overflow".to_string()))?;
        if exc_off < data_start || exc_off > idx_off || idx_off > footer_start {
            return Err(CodecError::CorruptShard(
                "invalid section offsets in shard footer".to_string(),
            ));
        }

        let entry_width = if (header.flags & FLAG_INDEX_U64) != 0 {
            16usize
        } else {
            8usize
        };
        let expected_index_bytes = total_blocks
            .checked_mul(entry_width)
            .ok_or_else(|| CodecError::CorruptShard("index byte size overflow".to_string()))?;
        if footer_start - idx_off != expected_index_bytes {
            return Err(CodecError::CorruptShard(
                "shard index byte length mismatch".to_string(),
            ));
        }

        let exceptions = decode_exceptions(&bytes[exc_off..idx_off], self.hierarchy.fine_count())?;

        let mut index = Vec::with_capacity(k);
        let mut cursor = idx_off;
        for meta in &level_meta {
            let mut entries = Vec::with_capacity(meta.num_blocks);
            for _ in 0..meta.num_blocks {
                let entry = if entry_width == 16 {
                    let o = read_u64_le(bytes, cursor)?;
                    let n = read_u64_le(bytes, cursor + 8)?;
                    cursor += 16;
                    ShardIndexEntry {
                        offset: o,
                        nbytes: n,
                    }
                } else {
                    let o = read_u32_le(bytes, cursor)?;
                    let n = read_u32_le(bytes, cursor + 4)?;
                    cursor += 8;
                    if o == u32::MAX && n == u32::MAX {
                        ShardIndexEntry::EMPTY
                    } else {
                        ShardIndexEntry {
                            offset: u64::from(o),
                            nbytes: u64::from(n),
                        }
                    }
                };
                if !entry.is_empty() {
                    let _ = slice_entry(bytes, entry, data_start, exc_off)?;
                }
                entries.push(entry);
            }
            index.push(entries);
        }

        Ok(ParsedShard {
            header,
            coarse,
            level_meta,
            data_start,
            exception_offset: exc_off,
            exceptions,
            index,
        })
    }
}

// =============================================================================
// Mathematical Helpers (Gram CG, IPER, Quantization, Hilbert Ordering)
// =============================================================================

fn validate_permutation(order: &[usize], n: usize) -> Result<(), CodecError> {
    if order.len() != n {
        return Err(CodecError::DimensionMismatch {
            expected: n,
            actual: order.len(),
        });
    }
    let mut seen = vec![false; n];
    for &idx in order {
        if idx >= n || seen[idx] {
            return Err(CodecError::InvalidParameter(
                "fine_order must be a permutation of 0..fine_count".to_string(),
            ));
        }
        seen[idx] = true;
    }
    Ok(())
}

fn level_from_geometric_stencil(
    stencil: &GeometricHierarchyStencil,
    fine_order: Vec<usize>,
) -> Result<WaveletLevel, CodecError> {
    if stencil.relation != HierarchyRelation::Children {
        return Err(CodecError::InvalidParameter(
            "geometric hierarchy stencil must have Children relation".to_string(),
        ));
    }
    let nc = stencil.output_ranks.len();
    let nf = stencil.input_ranks.len();
    for (i, &r) in stencil.output_ranks.iter().enumerate() {
        if r != i as u128 {
            return Err(CodecError::InvalidParameter(
                "coarse output_ranks must be full contiguous 0..coarse_count".to_string(),
            ));
        }
    }
    for (j, &r) in stencil.input_ranks.iter().enumerate() {
        if r != j as u128 {
            return Err(CodecError::InvalidParameter(
                "fine input_ranks must be full contiguous 0..fine_count".to_string(),
            ));
        }
    }
    let r_offsets: Vec<usize> = stencil.offsets.iter().map(|&v| v as usize).collect();
    let r_indices: Vec<usize> = stencil.indices.iter().map(|&v| v as usize).collect();
    WaveletLevel::build(
        nc,
        nf,
        stencil.output_areas.clone(),
        stencil.input_areas.clone(),
        r_offsets,
        r_indices,
        &stencil.overlap_areas,
        Some(fine_order),
    )
}

fn compute_native_hilbert_order(
    grid: &NativeGrid,
    a4_pentakis: Option<&HexA3>,
    level: u8,
) -> Result<Vec<usize>, CodecError> {
    let n = usize::try_from(grid.count_zones(level)?)
        .map_err(|_| CodecError::InvalidParameter("zone count exceeds usize".to_string()))?;

    if let Some(hex) = a4_pentakis {
        let cfg = SpacetimeConfig::new(
            SpacetimeRegime::Hyperbolic2D1D,
            SpacetimeCurve::Hilbert,
            0,
            0,
        )
        .map_err(|e| CodecError::InvalidParameter(e.to_string()))?;
        if level <= cfg.max_level() {
            let mut keyed = Vec::with_capacity(n);
            for rank in 0..n {
                let cell = HexCell {
                    resolution: level,
                    vertex: rank as u64,
                };
                let key = SpacetimeKey::encode_hex_cell(hex, cfg, cell, 0, 0)
                    .map_err(|e| CodecError::InvalidParameter(e.to_string()))?;
                keyed.push((key.raw(), rank));
            }
            keyed.sort_unstable();
            return Ok(keyed.into_iter().map(|(_, rank)| rank).collect());
        }
    }

    // Fallback for non-A4 or non-pentakis grids: octahedral sphere-to-square 2D Skilling Hilbert.
    let mut query = grid.query();
    let mut keyed = Vec::with_capacity(n);
    for rank in 0..n {
        let z = grid.zone_at_rank(level, rank as u128)?;
        let c = query.center(z)?;
        let code = octahedral_hilbert_code(c.x, c.y, c.z)?;
        keyed.push((code, rank));
    }
    keyed.sort_unstable();
    Ok(keyed.into_iter().map(|(_, rank)| rank).collect())
}

fn octahedral_hilbert_code(x: f64, y: f64, z: f64) -> Result<u128, CodecError> {
    let l1 = (x.abs() + y.abs() + z.abs()).max(1e-30);
    let mut ox = x / l1;
    let mut oy = y / l1;
    if z < 0.0 {
        let nx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ny = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = nx;
        oy = ny;
    }
    let u = (ox * 0.5 + 0.5).clamp(0.0, 1.0);
    let v = (oy * 0.5 + 0.5).clamp(0.0, 1.0);
    let iu = (u * 65_535.0).round() as u32;
    let iv = (v * 65_535.0).round() as u32;
    hilbert_encode::<2>([iu, iv], 16).map_err(|e| CodecError::InvalidParameter(e.to_string()))
}

fn solve_spd_gram<F>(
    coarse_areas: &[f64],
    rhs: &[f64],
    apply_rp: F,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, CodecError>
where
    F: Fn(&[f64]) -> Result<Vec<f64>, CodecError>,
{
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(CodecError::InvalidParameter("non-finite RHS".to_string()));
    }
    let n = coarse_areas.len();
    let rhs_scale = max_abs(rhs);
    if rhs_scale == 0.0 {
        return Ok(vec![0.0; n]);
    }

    // Scale system by 1 / max|rhs| to prevent underflow/overflow of squared norms.
    let mut b = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    let mut b_norm2 = 0.0;
    for i in 0..n {
        let rs = rhs[i] / rhs_scale;
        let bi = coarse_areas[i] * rs;
        b.push(bi);
        x.push(rs);
        b_norm2 += bi * bi;
    }
    if !b_norm2.is_finite() {
        return Err(CodecError::ConvergenceFailure {
            residual: f64::INFINITY,
            iterations: 0,
        });
    }
    if b_norm2 == 0.0 {
        return Ok(vec![0.0; n]);
    }

    let rpx = apply_rp(&x)?;
    let mut r = Vec::with_capacity(n);
    let mut p = Vec::with_capacity(n);
    let mut rs_old = 0.0;
    for i in 0..n {
        let ri = b[i] - coarse_areas[i] * rpx[i];
        r.push(ri);
        p.push(ri);
        rs_old += ri * ri;
    }
    if !rs_old.is_finite() {
        return Err(CodecError::ConvergenceFailure {
            residual: f64::INFINITY,
            iterations: 0,
        });
    }

    let target2 = tol * tol * b_norm2;
    let linf_target = tol.max(5e-16);
    for iter in 0..max_iter {
        let mut max_rel_inf = 0.0_f64;
        for (&ri, &ai) in r.iter().zip(coarse_areas) {
            let v = (ri / ai).abs();
            if !v.is_finite() {
                return Err(CodecError::ConvergenceFailure {
                    residual: v,
                    iterations: iter,
                });
            }
            if v > max_rel_inf {
                max_rel_inf = v;
            }
        }
        if rs_old <= target2 && max_rel_inf <= linf_target {
            break;
        }
        let rpp = apply_rp(&p)?;
        let mut denom = 0.0;
        for i in 0..n {
            denom += p[i] * (coarse_areas[i] * rpp[i]);
        }
        if !denom.is_finite() || denom <= 0.0 {
            if (rs_old / b_norm2).sqrt() <= 1e-13 {
                break;
            }
            return Err(CodecError::ConvergenceFailure {
                residual: (rs_old / b_norm2).sqrt(),
                iterations: iter + 1,
            });
        }
        let alpha = rs_old / denom;
        let mut rs_new = 0.0;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * (coarse_areas[i] * rpp[i]);
            rs_new += r[i] * r[i];
        }
        if !rs_new.is_finite() {
            return Err(CodecError::ConvergenceFailure {
                residual: rs_new,
                iterations: iter + 1,
            });
        }
        if rs_new == 0.0 || (rs_new >= rs_old && (rs_old / b_norm2).sqrt() <= 1e-13) {
            rs_old = rs_new.min(rs_old);
            break;
        }
        let beta = rs_new / rs_old;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }

    let rel_res = (rs_old / b_norm2).sqrt();
    if !rel_res.is_finite() || rel_res > (tol * 1000.0).max(1e-11) {
        return Err(CodecError::ConvergenceFailure {
            residual: rel_res,
            iterations: max_iter,
        });
    }

    for v in &mut x {
        *v *= rhs_scale;
        if !v.is_finite() {
            return Err(CodecError::ConvergenceFailure {
                residual: f64::INFINITY,
                iterations: max_iter,
            });
        }
    }
    Ok(x)
}

fn quantize_scalar(val: f64, step: f64) -> i64 {
    let q = (val / step).round();
    if !q.is_finite() || q.abs() > MAX_QUANT_INT as f64 {
        q.clamp(-(MAX_QUANT_INT as f64), MAX_QUANT_INT as f64) as i64
    } else {
        q as i64
    }
}

/// Iterative Projected Exception Refinement (IPER).
///
/// Finds a sparse fine-level residual list `x` such that
/// `u_hat = u_base + Pi_total(x)` satisfies BOTH exact coarse conservation
/// `R_total u_hat == c_0` AND hard `max|u_hat - u_fine| <= abs_tol`.
fn compute_projected_exceptions(
    hierarchy: &WaveletHierarchy,
    u_fine: &[f64],
    u_base: &[f64],
    abs_tol: f64,
) -> Result<Vec<(u32, f64)>, CodecError> {
    if u_fine.iter().any(|v| !v.is_finite()) || u_base.iter().any(|v| !v.is_finite()) {
        return Err(CodecError::InvalidParameter(
            "non-finite input to projected exception refinement".to_string(),
        ));
    }
    let n_fine = u_fine.len();
    let inner_tol = abs_tol * (1.0 - 1e-6);

    let mut exc_map: BTreeMap<usize, f64> = BTreeMap::new();
    let mut u_hat = u_base.to_vec();

    for _iter in 0..64 {
        let mut any_violation = false;
        for i in 0..n_fine {
            let err = (u_fine[i] - u_hat[i]).abs();
            if !err.is_finite() {
                return Err(CodecError::ErrorBoundExceeded {
                    max_error: err,
                    abs_tol,
                });
            }
            if err > inner_tol {
                any_violation = true;
            }
        }
        if !any_violation {
            break;
        }

        // Update all currently violating cells AND refine already-tracked exception cells
        // (guaranteed strict monotone decrease of L^2(M_f) error since Pi_total is M_f-orthogonal).
        for i in 0..n_fine {
            let diff = u_fine[i] - u_hat[i];
            if !diff.is_finite() {
                return Err(CodecError::ErrorBoundExceeded {
                    max_error: f64::INFINITY,
                    abs_tol,
                });
            }
            if diff.abs() > inner_tol || exc_map.contains_key(&i) {
                let entry = exc_map.entry(i).or_insert(0.0);
                *entry += diff;
                if !entry.is_finite() {
                    return Err(CodecError::ErrorBoundExceeded {
                        max_error: f64::INFINITY,
                        abs_tol,
                    });
                }
            }
        }

        let mut x = vec![0.0; n_fine];
        for (&idx, &val) in &exc_map {
            x[idx] = val;
        }
        let proj = hierarchy.project_total_kernel(&x)?;
        for i in 0..n_fine {
            let v = u_base[i] + proj[i];
            if !v.is_finite() {
                return Err(CodecError::ErrorBoundExceeded {
                    max_error: f64::INFINITY,
                    abs_tol,
                });
            }
            u_hat[i] = v;
        }
    }

    // Check convergence; if pathological extreme tolerance still leaves a tiny residual,
    // use the exact ker(R_total) residual u_fine - u_base (which satisfies Pi_total(e) == e).
    let final_err = max_abs_diff_strict(u_fine, &u_hat);
    if !final_err.is_finite() || final_err > abs_tol {
        exc_map.clear();
        for i in 0..n_fine {
            let diff = u_fine[i] - u_base[i];
            if !diff.is_finite() {
                return Err(CodecError::ErrorBoundExceeded {
                    max_error: f64::INFINITY,
                    abs_tol,
                });
            }
            if diff != 0.0 {
                exc_map.insert(i, diff);
            }
        }
        let mut x = vec![0.0; n_fine];
        for (&idx, &val) in &exc_map {
            x[idx] = val;
        }
        let proj = hierarchy.project_total_kernel(&x)?;
        let mut exact_err = 0.0_f64;
        for ((&u, &b), &p) in u_fine.iter().zip(u_base).zip(&proj) {
            let e = (u - (b + p)).abs();
            if e.is_nan() {
                exact_err = f64::NAN;
                break;
            }
            if e > exact_err {
                exact_err = e;
            }
        }
        if !exact_err.is_finite() || exact_err > abs_tol {
            return Err(CodecError::ErrorBoundExceeded {
                max_error: exact_err,
                abs_tol,
            });
        }
    }

    Ok(exc_map
        .into_iter()
        .filter(|&(_, v)| v != 0.0)
        .map(|(idx, v)| (idx as u32, v))
        .collect())
}

fn compute_verification_errors(
    hierarchy: &WaveletHierarchy,
    u_fine: &[f64],
    c0: &[f64],
    u_hat: &[f64],
) -> Result<(f64, f64, f64), CodecError> {
    let max_abs_err = max_abs_diff_strict(u_fine, u_hat);
    let r_hat = hierarchy.restrict_total(u_hat)?;
    let max_cons_err = max_abs_diff_strict(&r_hat, c0);
    let fine_areas = hierarchy.fine_areas();
    let mass_orig: f64 = fine_areas.iter().zip(u_fine).map(|(&a, &u)| a * u).sum();
    let mass_hat: f64 = fine_areas.iter().zip(u_hat).map(|(&a, &u)| a * u).sum();
    let mass_err = (mass_hat - mass_orig).abs();
    if !max_abs_err.is_finite() || !max_cons_err.is_finite() || !mass_err.is_finite() {
        return Err(CodecError::InvalidParameter(
            "non-finite verification error".to_string(),
        ));
    }
    Ok((max_abs_err, max_cons_err, mass_err))
}

fn max_abs_diff_strict(a: &[f64], b: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (x - y).abs();
        if d.is_nan() {
            return f64::NAN;
        }
        if d > m {
            m = d;
        }
    }
    m
}

fn max_abs(v: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for &x in v {
        let a = x.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > m {
            m = a;
        }
    }
    m
}

// =============================================================================
// Zero-Dependency Block Compression (ZigZag + Zero-RLE + LEB128 + Bit-Packing)
// =============================================================================

#[inline]
fn zigzag_encode(q: i64) -> u64 {
    ((q << 1) ^ (q >> 63)) as u64
}

#[inline]
fn zigzag_decode(z: u64) -> i64 {
    ((z >> 1) as i64) ^ 0i64.wrapping_sub((z & 1) as i64)
}

fn write_varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn read_varint(bytes: &[u8], pos: &mut usize) -> Result<u64, CodecError> {
    let mut out = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= bytes.len() {
            return Err(CodecError::CorruptShard("truncated varint".to_string()));
        }
        let b = bytes[*pos];
        *pos += 1;
        if shift == 63 && (b & 0xFE) != 0 {
            return Err(CodecError::CorruptShard("varint u64 overflow".to_string()));
        }
        out |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
        if shift > 63 {
            return Err(CodecError::CorruptShard(
                "varint exceeds 10 bytes".to_string(),
            ));
        }
    }
}

/// Encode a Hilbert-ordered block of quantized integers, choosing the smallest
/// deterministic representation (empty for all-zero, ZigZag+Zero-RLE+LEB128,
/// fixed b-bit packing, or Golomb-Rice entropy coding).
fn encode_int_block(vals: &[i64]) -> Vec<u8> {
    let last_nz = match vals.iter().rposition(|&v| v != 0) {
        Some(idx) => idx,
        None => return Vec::new(), // All-zero block -> 0 bytes!
    };
    let active = &vals[..=last_nz];
    let zz: Vec<u64> = active.iter().map(|&v| zigzag_encode(v)).collect();
    let max_zz = zz.iter().copied().max().unwrap_or(0);

    // 1. ZigZag + Zero-RLE + LEB128 varint (with implicit trailing zero truncation).
    let mut rle = Vec::with_capacity(active.len() + 1);
    rle.push(BLOCK_CODEC_RLE_VARINT);
    let mut i = 0;
    while i < active.len() {
        if active[i] == 0 {
            let start = i;
            while i < active.len() && active[i] == 0 {
                i += 1;
            }
            rle.push(0);
            write_varint((i - start) as u64, &mut rle);
        } else {
            write_varint(zz[i], &mut rle);
            i += 1;
        }
    }
    let mut best = rle;

    // 2. Fixed b-bit packing of ZigZag symbols (b in 1..=12; trailing zeros omitted).
    let bits_needed = (64 - max_zz.leading_zeros()) as usize;
    if (1..=12).contains(&bits_needed)
        && let Some(total_bits) = zz.len().checked_mul(bits_needed)
    {
        let payload_bytes = total_bits.div_ceil(8);
        let mut header = Vec::with_capacity(6);
        header.push(BLOCK_CODEC_BITPACK);
        header.push(bits_needed as u8);
        write_varint(zz.len() as u64, &mut header);
        if header.len().saturating_add(payload_bytes) < best.len() {
            let mut packed = header;
            let base = packed.len();
            packed.resize(base + payload_bytes, 0);
            let mut bit_pos = 0usize;
            for &sym in &zz {
                for b in 0..bits_needed {
                    if ((sym >> b) & 1) != 0 {
                        packed[base + (bit_pos >> 3)] |= 1u8 << (bit_pos & 7);
                    }
                    bit_pos += 1;
                }
            }
            best = packed;
        }
    }

    // 3. Golomb-Rice coding (near-Shannon-optimal for centered Laplacian wavelet details).
    let mut best_k: Option<(u8, usize)> = None;
    for k in 0u8..=12u8 {
        let mut total_bits = 0usize;
        let mut overflow = false;
        for &sym in &zz {
            let q = sym >> k;
            if q > 4096 {
                overflow = true;
                break;
            }
            total_bits = total_bits.saturating_add(q as usize + 1 + usize::from(k));
        }
        if !overflow && best_k.is_none_or(|(_, b)| total_bits < b) {
            best_k = Some((k, total_bits));
        }
    }
    if let Some((k, total_bits)) = best_k {
        let payload_bytes = total_bits.div_ceil(8);
        let mut header = Vec::with_capacity(6);
        header.push(BLOCK_CODEC_RICE);
        header.push(k);
        write_varint(zz.len() as u64, &mut header);
        if header.len() + payload_bytes < best.len() {
            let mut rice = header;
            let base = rice.len();
            rice.resize(base + payload_bytes, 0);
            let mut bit_pos = 0usize;
            for &sym in &zz {
                let q = (sym >> k) as usize;
                for _ in 0..q {
                    rice[base + (bit_pos >> 3)] |= 1u8 << (bit_pos & 7);
                    bit_pos += 1;
                }
                // Terminating 0 bit of unary quotient.
                bit_pos += 1;
                for b in 0..usize::from(k) {
                    if ((sym >> b) & 1) != 0 {
                        rice[base + (bit_pos >> 3)] |= 1u8 << (bit_pos & 7);
                    }
                    bit_pos += 1;
                }
            }
            best = rice;
        }
    }

    best
}

fn decode_int_block(slice: &[u8], expected_len: usize) -> Result<Vec<i64>, CodecError> {
    if slice.is_empty() {
        return Ok(vec![0; expected_len]);
    }
    let tag = slice[0];
    let body = &slice[1..];
    let mut out = vec![0i64; expected_len];
    match tag {
        BLOCK_CODEC_RLE_VARINT => {
            let mut pos = 0usize;
            let mut idx = 0usize;
            while pos < body.len() {
                let sym = read_varint(body, &mut pos)?;
                if sym == 0 {
                    let run = read_varint(body, &mut pos)?;
                    if run == 0 {
                        return Err(CodecError::CorruptShard(
                            "zero-length RLE run in detail block".to_string(),
                        ));
                    }
                    let run_usize = usize::try_from(run)
                        .map_err(|_| CodecError::CorruptShard("RLE run overflow".to_string()))?;
                    idx = idx.checked_add(run_usize).ok_or_else(|| {
                        CodecError::CorruptShard("RLE index overflow".to_string())
                    })?;
                    if idx > expected_len {
                        return Err(CodecError::CorruptShard(
                            "RLE run exceeds block length".to_string(),
                        ));
                    }
                } else {
                    if idx >= expected_len {
                        return Err(CodecError::CorruptShard(
                            "decoded symbols exceed block length".to_string(),
                        ));
                    }
                    out[idx] = zigzag_decode(sym);
                    idx += 1;
                }
            }
            Ok(out)
        }
        BLOCK_CODEC_BITPACK => {
            if body.is_empty() {
                return Err(CodecError::CorruptShard(
                    "truncated bitpack block header".to_string(),
                ));
            }
            let width = usize::from(body[0]);
            if !(1..=12).contains(&width) {
                return Err(CodecError::CorruptShard(format!(
                    "invalid bitpack width {width}"
                )));
            }
            let mut pos = 1usize;
            let active_u64 = read_varint(body, &mut pos)?;
            let active_len = usize::try_from(active_u64)
                .map_err(|_| CodecError::CorruptShard("bitpack active_len overflow".to_string()))?;
            if active_len > expected_len {
                return Err(CodecError::CorruptShard(
                    "bitpack active_len exceeds block length".to_string(),
                ));
            }
            let bits = &body[pos..];
            let total_bits = active_len.checked_mul(width).ok_or_else(|| {
                CodecError::CorruptShard("bitpack bit length overflow".to_string())
            })?;
            let expected_bytes = total_bits.div_ceil(8);
            if bits.len() != expected_bytes {
                return Err(CodecError::CorruptShard(
                    "bitpack payload byte length mismatch".to_string(),
                ));
            }
            let mut bit_pos = 0usize;
            for slot in out.iter_mut().take(active_len) {
                let mut sym = 0u64;
                for b in 0..width {
                    if ((bits[bit_pos >> 3] >> (bit_pos & 7)) & 1) != 0 {
                        sym |= 1u64 << b;
                    }
                    bit_pos += 1;
                }
                *slot = zigzag_decode(sym);
            }
            Ok(out)
        }
        BLOCK_CODEC_RICE => {
            if body.is_empty() {
                return Err(CodecError::CorruptShard(
                    "truncated Golomb-Rice block header".to_string(),
                ));
            }
            let k = usize::from(body[0]);
            if k > 12 {
                return Err(CodecError::CorruptShard(format!(
                    "invalid Golomb-Rice parameter k={k}"
                )));
            }
            let mut pos = 1usize;
            let active_u64 = read_varint(body, &mut pos)?;
            let active_len = usize::try_from(active_u64)
                .map_err(|_| CodecError::CorruptShard("Rice active_len overflow".to_string()))?;
            if active_len > expected_len {
                return Err(CodecError::CorruptShard(
                    "Rice active_len exceeds block length".to_string(),
                ));
            }
            let bits = &body[pos..];
            let total_avail_bits = bits.len().checked_mul(8).ok_or_else(|| {
                CodecError::CorruptShard("Golomb-Rice block bit length overflow".to_string())
            })?;
            let mut bit_pos = 0usize;
            for slot in out.iter_mut().take(active_len) {
                let mut q = 0u64;
                loop {
                    if bit_pos >= total_avail_bits {
                        return Err(CodecError::CorruptShard(
                            "truncated Golomb-Rice unary quotient".to_string(),
                        ));
                    }
                    let bit = (bits[bit_pos >> 3] >> (bit_pos & 7)) & 1;
                    bit_pos += 1;
                    if bit == 0 {
                        break;
                    }
                    q += 1;
                    if q > 65_536 {
                        return Err(CodecError::CorruptShard(
                            "Golomb-Rice quotient exceeds limit".to_string(),
                        ));
                    }
                }
                if total_avail_bits.saturating_sub(bit_pos) < k {
                    return Err(CodecError::CorruptShard(
                        "truncated Golomb-Rice remainder".to_string(),
                    ));
                }
                let mut rem = 0u64;
                for b in 0..k {
                    if ((bits[bit_pos >> 3] >> (bit_pos & 7)) & 1) != 0 {
                        rem |= 1u64 << b;
                    }
                    bit_pos += 1;
                }
                let sym = (q << k) | rem;
                *slot = zigzag_decode(sym);
            }
            if bit_pos.div_ceil(8) != bits.len() {
                return Err(CodecError::CorruptShard(
                    "trailing bytes in Golomb-Rice block".to_string(),
                ));
            }
            Ok(out)
        }
        _ => Err(CodecError::CorruptShard(format!(
            "unknown block codec tag {tag}"
        ))),
    }
}

fn decode_block_into(
    mode_flag: u8,
    quant_step: f64,
    slice: &[u8],
    cell_indices: &[usize],
    detail_out: &mut [f64],
) -> Result<(), CodecError> {
    if mode_flag == MODE_LOSSLESS {
        if cell_indices.len().checked_mul(8) != Some(slice.len()) {
            return Err(CodecError::CorruptShard(
                "lossless detail block byte length mismatch".to_string(),
            ));
        }
        for (i, &cell) in cell_indices.iter().enumerate() {
            let val = read_f64_le(slice, i * 8)?;
            if !val.is_finite() {
                return Err(CodecError::CorruptShard(
                    "non-finite value in lossless detail block".to_string(),
                ));
            }
            detail_out[cell] = val;
        }
        Ok(())
    } else {
        let q = decode_int_block(slice, cell_indices.len())?;
        for (&cell, &qi) in cell_indices.iter().zip(&q) {
            let v = (qi as f64) * quant_step;
            if !v.is_finite() {
                return Err(CodecError::CorruptShard(
                    "non-finite dequantized detail value".to_string(),
                ));
            }
            detail_out[cell] = v;
        }
        Ok(())
    }
}

// =============================================================================
// Shard Serialization / Deserialization Helpers
// =============================================================================

struct ShardHeader {
    version: u8,
    mode_flag: u8,
    num_levels: u8,
    flags: u8,
    block_size: u32,
    coarse_count: u32,
    fine_count: u32,
    abs_tol: f64,
    coarse_prefix_len: u32,
    coarse_digest_8: [u8; 8],
}

struct LevelMeta {
    #[allow(dead_code)]
    band_len: usize,
    num_blocks: usize,
    quant_step: f64,
}

struct ParsedShard {
    header: ShardHeader,
    coarse: Vec<f64>,
    level_meta: Vec<LevelMeta>,
    data_start: usize,
    exception_offset: usize,
    exceptions: Vec<(u32, f64)>,
    index: Vec<Vec<ShardIndexEntry>>,
}

#[allow(clippy::too_many_arguments)]
fn serialize_shard(
    coarse: &[f64],
    mode_flag: u8,
    abs_tol: f64,
    block_size: usize,
    fine_count: usize,
    hierarchy: &WaveletHierarchy,
    steps: &[f64],
    per_level_blocks: &[Vec<Vec<u8>>],
    exceptions: &[(u32, f64)],
) -> Result<(Vec<u8>, usize, usize), CodecError> {
    let k = hierarchy.num_levels();
    if k == 0 || k > u8::MAX as usize {
        return Err(CodecError::InvalidParameter(
            "hierarchy num_levels must be in 1..=255".to_string(),
        ));
    }
    let coarse_count = u32::try_from(coarse.len())
        .map_err(|_| CodecError::InvalidParameter("coarse_count exceeds u32".to_string()))?;
    let fine_count_u32 = u32::try_from(fine_count)
        .map_err(|_| CodecError::InvalidParameter("fine_count exceeds u32".to_string()))?;
    let block_size_u32 = u32::try_from(block_size)
        .map_err(|_| CodecError::InvalidParameter("block_size exceeds u32".to_string()))?;

    let coarse_bytes_len = coarse
        .len()
        .checked_mul(8)
        .ok_or_else(|| CodecError::InvalidParameter("coarse byte length overflow".to_string()))?;
    let coarse_prefix_len = HEADER_BYTES
        .checked_add(coarse_bytes_len)
        .ok_or_else(|| CodecError::InvalidParameter("coarse prefix length overflow".to_string()))?;
    let coarse_prefix_u32 = u32::try_from(coarse_prefix_len)
        .map_err(|_| CodecError::InvalidParameter("coarse prefix exceeds u32".to_string()))?;

    let detail_bytes: usize = per_level_blocks
        .iter()
        .flat_map(|lvl| lvl.iter())
        .map(Vec::len)
        .sum();
    let est_exc_bytes = 4 + exceptions.len() * 13;
    let total_blocks: usize = per_level_blocks.iter().map(Vec::len).sum();
    let est_data_end_u64 = (coarse_prefix_len as u64)
        .saturating_add((k as u64).saturating_mul(LEVEL_META_BYTES as u64))
        .saturating_add(ORDERING_DIGEST_BYTES as u64)
        .saturating_add(detail_bytes as u64);
    let use_u64_index = est_data_end_u64 >= u64::from(u32::MAX);
    let flags = FLAG_ORDERING_DIGEST | if use_u64_index { FLAG_INDEX_U64 } else { 0 };
    let idx_entry_width = if use_u64_index { 16 } else { 8 };

    let mut out = Vec::with_capacity(
        coarse_prefix_len
            .saturating_add(k.saturating_mul(LEVEL_META_BYTES))
            .saturating_add(ORDERING_DIGEST_BYTES)
            .saturating_add(detail_bytes)
            .saturating_add(est_exc_bytes)
            .saturating_add(total_blocks.saturating_mul(idx_entry_width))
            .saturating_add(FOOTER_BYTES),
    );

    // Header [0..36]
    out.extend_from_slice(SHARD_MAGIC);
    out.push(SHARD_VERSION);
    out.push(mode_flag);
    out.push(k as u8);
    out.push(flags);
    out.extend_from_slice(&block_size_u32.to_le_bytes());
    out.extend_from_slice(&coarse_count.to_le_bytes());
    out.extend_from_slice(&fine_count_u32.to_le_bytes());
    out.extend_from_slice(&abs_tol.to_le_bytes());
    out.extend_from_slice(&coarse_prefix_u32.to_le_bytes());
    // Placeholder for coarse_digest_8 [36..44]
    out.extend_from_slice(&[0u8; 8]);

    // Coarse band [44..coarse_prefix_len]
    for &v in coarse {
        out.extend_from_slice(&v.to_le_bytes());
    }
    debug_assert_eq!(out.len(), coarse_prefix_len);

    // Fill coarse_digest_8 = SHA-256(header[0..36] || coarse_band)[0..8].
    let mut coarse_hasher = Sha256::new();
    coarse_hasher.update(&out[0..36]);
    coarse_hasher.update(&out[HEADER_BYTES..coarse_prefix_len]);
    let coarse_hash = coarse_hasher.finalize();
    out[36..44].copy_from_slice(&coarse_hash[..8]);

    // Level metadata table
    for (m, lvl) in hierarchy.levels.iter().enumerate() {
        let band_len_u32 = u32::try_from(lvl.fine_count)
            .map_err(|_| CodecError::InvalidParameter("band_len exceeds u32".to_string()))?;
        let n_blocks_u32 = u32::try_from(per_level_blocks[m].len())
            .map_err(|_| CodecError::InvalidParameter("num_blocks exceeds u32".to_string()))?;
        out.extend_from_slice(&band_len_u32.to_le_bytes());
        out.extend_from_slice(&n_blocks_u32.to_le_bytes());
        out.extend_from_slice(&steps[m].to_le_bytes());
    }

    // Cell ordering permutation digest (8 bytes, guarded by FLAG_ORDERING_DIGEST).
    out.extend_from_slice(&hierarchy.ordering_digest());

    // Detail block payloads & collect byte-offset shard index entries.
    let mut index_entries = Vec::with_capacity(total_blocks);
    for blocks in per_level_blocks {
        for blk in blocks {
            if blk.is_empty() {
                index_entries.push(ShardIndexEntry::EMPTY);
            } else {
                let off = out.len() as u64;
                let len = blk.len() as u64;
                out.extend_from_slice(blk);
                index_entries.push(ShardIndexEntry {
                    offset: off,
                    nbytes: len,
                });
            }
        }
    }

    // Sparse FP64 exception section (delta-encoded sorted indices).
    let exception_offset = out.len() as u64;
    let exc_count_u32 = u32::try_from(exceptions.len())
        .map_err(|_| CodecError::InvalidParameter("exception count exceeds u32".to_string()))?;
    out.extend_from_slice(&exc_count_u32.to_le_bytes());
    let mut prev_idx = 0u64;
    for (i, &(cell_idx, val)) in exceptions.iter().enumerate() {
        let idx_u64 = u64::from(cell_idx);
        let delta = if i == 0 { idx_u64 } else { idx_u64 - prev_idx };
        write_varint(delta, &mut out);
        out.extend_from_slice(&val.to_le_bytes());
        prev_idx = idx_u64;
    }

    // Zarr-V3-style trailing byte-offset shard index.
    let index_offset = out.len() as u64;
    for entry in &index_entries {
        if use_u64_index {
            out.extend_from_slice(&entry.offset.to_le_bytes());
            out.extend_from_slice(&entry.nbytes.to_le_bytes());
        } else if entry.is_empty() {
            out.extend_from_slice(&u32::MAX.to_le_bytes());
            out.extend_from_slice(&u32::MAX.to_le_bytes());
        } else {
            out.extend_from_slice(&(entry.offset as u32).to_le_bytes());
            out.extend_from_slice(&(entry.nbytes as u32).to_le_bytes());
        }
    }

    // Footer + full-shard SHA-256 digest.
    out.extend_from_slice(&exception_offset.to_le_bytes());
    out.extend_from_slice(&index_offset.to_le_bytes());
    let digest = Sha256::digest(&out);
    out.extend_from_slice(&digest);

    Ok((out, coarse_prefix_len, detail_bytes))
}

fn parse_header(bytes: &[u8]) -> Result<ShardHeader, CodecError> {
    if bytes.len() < HEADER_BYTES {
        return Err(CodecError::CorruptShard(
            "shard shorter than 44-byte header".to_string(),
        ));
    }
    if &bytes[0..8] != SHARD_MAGIC {
        return Err(CodecError::CorruptShard("invalid shard magic".to_string()));
    }
    let version = bytes[8];
    if version != SHARD_VERSION {
        return Err(CodecError::CorruptShard(format!(
            "unsupported shard version {version}"
        )));
    }
    let mode_flag = bytes[9];
    if mode_flag != MODE_LOSSLESS && mode_flag != MODE_ERROR_BOUNDED {
        return Err(CodecError::CorruptShard(format!(
            "invalid mode flag {mode_flag}"
        )));
    }
    let num_levels = bytes[10];
    if num_levels == 0 {
        return Err(CodecError::CorruptShard(
            "num_levels must be >= 1".to_string(),
        ));
    }
    let flags = bytes[11];
    if (flags & !(FLAG_INDEX_U64 | FLAG_ORDERING_DIGEST)) != 0 {
        return Err(CodecError::CorruptShard(format!(
            "unsupported header flags 0x{flags:02x}"
        )));
    }
    let block_size = read_u32_le(bytes, 12)?;
    if block_size == 0 {
        return Err(CodecError::CorruptShard("block_size is zero".to_string()));
    }
    let coarse_count = read_u32_le(bytes, 16)?;
    let fine_count = read_u32_le(bytes, 20)?;
    if coarse_count == 0 || fine_count == 0 {
        return Err(CodecError::CorruptShard(
            "coarse_count or fine_count is zero".to_string(),
        ));
    }
    let abs_tol = read_f64_le(bytes, 24)?;
    if mode_flag == MODE_ERROR_BOUNDED {
        if !abs_tol.is_finite() || abs_tol <= 0.0 {
            return Err(CodecError::CorruptShard(
                "invalid abs_tol in error-bounded shard".to_string(),
            ));
        }
    } else if abs_tol != 0.0 {
        return Err(CodecError::CorruptShard(
            "lossless shard must have abs_tol == 0.0".to_string(),
        ));
    }
    let coarse_prefix_len = read_u32_le(bytes, 32)?;
    let expected_prefix = (coarse_count as usize)
        .checked_mul(8)
        .and_then(|n| n.checked_add(HEADER_BYTES))
        .ok_or_else(|| CodecError::CorruptShard("coarse prefix overflow".to_string()))?;
    if coarse_prefix_len as usize != expected_prefix {
        return Err(CodecError::CorruptShard(
            "coarse_prefix_len does not match coarse_count".to_string(),
        ));
    }
    let mut coarse_digest_8 = [0u8; 8];
    coarse_digest_8.copy_from_slice(&bytes[36..44]);

    Ok(ShardHeader {
        version,
        mode_flag,
        num_levels,
        flags,
        block_size,
        coarse_count,
        fine_count,
        abs_tol,
        coarse_prefix_len,
        coarse_digest_8,
    })
}

fn verify_coarse_digest(bytes: &[u8], header: &ShardHeader) -> Result<(), CodecError> {
    let prefix_len = header.coarse_prefix_len as usize;
    if bytes.len() < prefix_len {
        return Err(CodecError::CorruptShard(
            "truncated coarse prefix".to_string(),
        ));
    }
    let mut hasher = Sha256::new();
    hasher.update(&bytes[0..36]);
    hasher.update(&bytes[HEADER_BYTES..prefix_len]);
    let digest = hasher.finalize();
    if digest[..8] != header.coarse_digest_8 {
        return Err(CodecError::ChecksumMismatch);
    }
    Ok(())
}

fn decode_exceptions(slice: &[u8], fine_count: usize) -> Result<Vec<(u32, f64)>, CodecError> {
    if slice.len() < 4 {
        return Err(CodecError::CorruptShard(
            "truncated exception section header".to_string(),
        ));
    }
    let count = read_u32_le(slice, 0)? as usize;
    if count > fine_count {
        return Err(CodecError::CorruptShard(
            "exception count exceeds fine_count".to_string(),
        ));
    }
    // Each exception takes at least 9 bytes (1-byte varint + 8-byte f64).
    if count
        .checked_mul(9)
        .is_none_or(|min_bytes| min_bytes > slice.len() - 4)
    {
        return Err(CodecError::CorruptShard(
            "exception section truncated".to_string(),
        ));
    }
    let mut pos = 4usize;
    let mut out = Vec::with_capacity(count);
    let mut prev_idx = 0u64;
    for i in 0..count {
        let delta = read_varint(slice, &mut pos)?;
        let idx_u64 = if i == 0 {
            delta
        } else {
            if delta == 0 {
                return Err(CodecError::CorruptShard(
                    "duplicate exception index".to_string(),
                ));
            }
            prev_idx
                .checked_add(delta)
                .ok_or_else(|| CodecError::CorruptShard("exception index overflow".to_string()))?
        };
        if idx_u64 >= fine_count as u64 {
            return Err(CodecError::CorruptShard(
                "exception index exceeds fine_count".to_string(),
            ));
        }
        if slice.len().saturating_sub(pos) < 8 {
            return Err(CodecError::CorruptShard(
                "truncated exception f64 value".to_string(),
            ));
        }
        let val = read_f64_le(slice, pos)?;
        pos += 8;
        if !val.is_finite() {
            return Err(CodecError::CorruptShard(
                "non-finite exception value".to_string(),
            ));
        }
        prev_idx = idx_u64;
        out.push((idx_u64 as u32, val));
    }
    if pos != slice.len() {
        return Err(CodecError::CorruptShard(
            "trailing bytes in exception section".to_string(),
        ));
    }
    Ok(out)
}

fn slice_entry(
    bytes: &[u8],
    entry: ShardIndexEntry,
    data_start: usize,
    data_end: usize,
) -> Result<&[u8], CodecError> {
    let start = usize::try_from(entry.offset)
        .map_err(|_| CodecError::CorruptShard("block offset overflow".to_string()))?;
    let len = usize::try_from(entry.nbytes)
        .map_err(|_| CodecError::CorruptShard("block length overflow".to_string()))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| CodecError::CorruptShard("block end overflow".to_string()))?;
    if start < data_start || end > data_end || end > bytes.len() {
        return Err(CodecError::CorruptShard(
            "block byte range outside detail payload section".to_string(),
        ));
    }
    Ok(&bytes[start..end])
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, CodecError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| CodecError::CorruptShard("offset overflow reading u32".to_string()))?;
    let arr: [u8; 4] = bytes
        .get(offset..end)
        .ok_or_else(|| CodecError::CorruptShard("unexpected EOF reading u32".to_string()))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, CodecError> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| CodecError::CorruptShard("offset overflow reading u64".to_string()))?;
    let arr: [u8; 8] = bytes
        .get(offset..end)
        .ok_or_else(|| CodecError::CorruptShard("unexpected EOF reading u64".to_string()))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(arr))
}

fn read_f64_le(bytes: &[u8], offset: usize) -> Result<f64, CodecError> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| CodecError::CorruptShard("offset overflow reading f64".to_string()))?;
    let arr: [u8; 8] = bytes
        .get(offset..end)
        .ok_or_else(|| CodecError::CorruptShard("unexpected EOF reading f64".to_string()))?
        .try_into()
        .unwrap();
    Ok(f64::from_le_bytes(arr))
}

fn read_f64_slice(slice: &[u8], count: usize) -> Result<Vec<f64>, CodecError> {
    if count.checked_mul(8) != Some(slice.len()) {
        return Err(CodecError::CorruptShard(
            "f64 slice length mismatch".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let v = read_f64_le(slice, i * 8)?;
        if !v.is_finite() {
            return Err(CodecError::CorruptShard(
                "non-finite value in coarse base band".to_string(),
            ));
        }
        out.push(v);
    }
    Ok(out)
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}
