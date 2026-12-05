//! Mimetic Discrete Exterior Calculus (DEC), Spherical Helmholtz-Hodge
//! Decomposition (HHD), and TRiSK Nonlinear Rotating Shallow-Water Core.
//!
//! Operates on strictly spherical-Delaunay primal triangulations and their
//! orthogonal dual Voronoi complexes (uniform `HexA3` at any aperture, arbitrary
//! closed `TriMesh`, or conforming 2:1 adaptive `AmrMesh`).
//!
//! # Discrete Exterior Calculus & Vector-Calculus Conventions
//! - Primal 0-cells `0..V`: unit-sphere sites `x_i`, dual Voronoi areas
//!   `star0[i] = A_i > 0` (`sum A_i = 4*pi`).
//! - Primal 1-cells `0..E`: canonical oriented edges `e = (v0, v1)` with
//!   `v0 < v1`, primal geodesic length `d_e`, orthogonal dual geodesic length
//!   `l_e`, and positive Hodge star `star1[e] = l_e / d_e > 0`.
//!   `t_left` is the CCW primal triangle containing `v0 -> v1`; `t_right` is
//!   the CCW primal triangle containing `v1 -> v0`.
//! - Primal 2-cells `0..F`: positively oriented spherical triangles `f` with
//!   circumcenter `c_f`, area `T_f > 0` (`sum T_f = 4*pi`), and dual Hodge
//!   star `star2[f] = 1 / T_f`.
//! - Exact de Rham complex: `d1(d0(phi)) == 0`, `div(skew_grad(psi)) == 0`,
//!   `curl(grad(phi)) == 0`, negative semi-definite `div(grad(phi))`, and
//!   strictly skew-symmetric TRiSK weights `w_{e,e'} + w_{e',e} == 0`.

use crate::{
    Vec3,
    amr::{AmrError, AmrMesh},
    analytic_base::pentakis_seed,
    hex_a3::{Aperture, HexA3, HexCell, HexError, HexGeometry},
    hex_metric::{HexQuery, circumcenter},
    mesh::{MeshError, TriMesh, signed_triangle_area},
    spherical::metric_angle,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// JSON interchange schema identifier for exported DEC complexes.
pub const DEC_SCHEMA: &str = "catalan-dec-complex-v1";

const DELAUNAY_MARGIN_EPSILON_FACTOR: f64 = 256.0;
const VERTEX_ABSOLUTE_TOLERANCE: f64 = 256.0 * f64::EPSILON;
const VERTEX_RELATIVE_TOLERANCE: f64 = 1024.0 * f64::EPSILON;
const RESOLUTION_MARGIN: f64 = 32.0;
const AREA_CLOSURE_TOLERANCE: f64 = 1e-11;
const KITE_CLOSURE_TOLERANCE: f64 = 1e-12;
const MAX_VALENCE: usize = u8::MAX as usize;
/// Historical absolute floor of the TRiSK skew-symmetry check.
const TRISK_SKEW_ABSOLUTE_TOLERANCE: f64 = 1e-12;
/// Rounding headroom of the scale-aware TRiSK skew-symmetry check, in units of `eps / h_min`.
const TRISK_SKEW_EPSILON_FACTOR: f64 = 64.0;

/// Skew-symmetry tolerance for TRiSK weights on a mesh whose shortest primal edge is
/// `h_min` radians: `max(1e-12, 64 eps / h_min)`.
fn trisk_skew_tolerance(h_min: f64) -> f64 {
    (TRISK_SKEW_EPSILON_FACTOR * f64::EPSILON / h_min).max(TRISK_SKEW_ABSOLUTE_TOLERANCE)
}

/// Typed error for DEC complex construction, operators, HHD solves, and TRiSK stepping.
#[derive(Debug, thiserror::Error)]
pub enum DecError {
    #[error("primal triangulation is not strictly spherical Delaunay")]
    NotDelaunay,
    #[error("degenerate or numerically unresolved spherical primal-dual geometry")]
    DegenerateGeometry,
    #[error("spherical primal, dual, or kite areas failed closure invariant")]
    AreaClosure,
    #[error("cochain or field length does not match DEC complex dimension")]
    DimensionMismatch,
    #[error("invalid DEC parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("iterative linear solver failed to converge within iteration budget")]
    ConvergenceFailure,
    #[error(transparent)]
    Hex(#[from] HexError),
    #[error(transparent)]
    Mesh(#[from] MeshError),
    #[error(transparent)]
    Amr(#[from] AmrError),
}

/// Verification summary for a constructed `DecMesh`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexDiagnostics {
    pub max_d1_d0: f64,
    pub max_div_skew_grad: f64,
    pub area_closure_primal: f64,
    pub area_closure_dual: f64,
    pub kite_closure_error: f64,
    pub min_star1: f64,
    pub trisk_skew_error: f64,
    pub min_delaunay_margin: f64,
}

/// Output of spherical Helmholtz-Hodge decomposition `u = u_div + u_curl + u_harmonic`.
#[derive(Clone, Debug)]
pub struct HhdResult {
    pub phi: Vec<f64>,
    pub psi: Vec<f64>,
    pub u_div: Vec<f64>,
    pub u_curl: Vec<f64>,
    pub u_harmonic: Vec<f64>,
    pub potential_iters: usize,
    pub stream_iters: usize,
    pub potential_residual: f64,
    pub stream_residual: f64,
    pub orthogonality_error: f64,
    pub harmonic_norm_ratio: f64,
}

/// Physical parameters for the TRiSK rotating nonlinear shallow-water solver on `S^2`.
#[derive(Clone, Debug)]
pub struct TriskParams {
    pub radius_meters: f64,
    pub gravity: f64,
    pub omega: f64,
    pub rotation_axis: Vec3,
    pub topography: Option<Vec<f64>>,
}

impl TriskParams {
    /// Standard Earth parameters (Williamson et al. 1992) with solid-body tilt angle `alpha_rad`.
    pub fn earth_williamson(alpha_rad: f64) -> Result<Self, DecError> {
        if !alpha_rad.is_finite() {
            return Err(DecError::InvalidParameter("alpha_rad must be finite"));
        }
        let rotation_axis =
            normalize_rotation_axis(Vec3::new(-alpha_rad.sin(), 0.0, alpha_rad.cos()))?;
        Ok(Self {
            radius_meters: 6_371_220.0,
            gravity: 9.80616,
            omega: 7.292e-5,
            rotation_axis,
            topography: None,
        })
    }

    /// Custom validated shallow-water parameters.
    pub fn new(
        radius_meters: f64,
        gravity: f64,
        omega: f64,
        rotation_axis: Vec3,
    ) -> Result<Self, DecError> {
        validate_radius(radius_meters)?;
        if !gravity.is_finite() || gravity <= 0.0 {
            return Err(DecError::InvalidParameter(
                "gravity must be finite and positive",
            ));
        }
        if !omega.is_finite() {
            return Err(DecError::InvalidParameter("omega must be finite"));
        }
        let rotation_axis = normalize_rotation_axis(rotation_axis)?;
        Ok(Self {
            radius_meters,
            gravity,
            omega,
            rotation_axis,
            topography: None,
        })
    }

    /// Attach static bottom topography `b` (in meters, length `V`).
    pub fn with_topography(mut self, topography: Vec<f64>) -> Self {
        self.topography = Some(topography);
        self
    }

    fn validate(&self, v_count: usize) -> Result<Vec3, DecError> {
        validate_radius(self.radius_meters)?;
        if !self.gravity.is_finite() || self.gravity <= 0.0 {
            return Err(DecError::InvalidParameter(
                "gravity must be finite and positive",
            ));
        }
        if !self.omega.is_finite() {
            return Err(DecError::InvalidParameter("omega must be finite"));
        }
        let axis = normalize_rotation_axis(self.rotation_axis)?;
        if let Some(ref b) = self.topography {
            if b.len() != v_count {
                return Err(DecError::DimensionMismatch);
            }
            if b.iter().any(|x| !x.is_finite()) {
                return Err(DecError::InvalidParameter(
                    "topography values must be finite",
                ));
            }
        }
        Ok(axis)
    }
}

/// Prognostic shallow-water state: cell fluid thickness `h` (len `V`) and edge normal velocity `u` (len `E`).
#[derive(Clone, Debug)]
pub struct TriskState {
    pub h: Vec<f64>,
    pub u: Vec<f64>,
}

/// Conserved-quantity and mimetic-invariant diagnostics for a `TriskState`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriskDiagnostics {
    pub total_mass: f64,
    pub total_energy: f64,
    pub potential_enstrophy: f64,
    pub coriolis_work: f64,
    pub min_h: f64,
}

/// Validated primal-Delaunay / dual-Voronoi Discrete Exterior Calculus complex on `S^2`.
#[derive(Clone, Debug)]
pub struct DecMesh {
    primal: TriMesh,
    circumcenters: Vec<Vec3>,
    star0: Vec<f64>,
    tri_areas: Vec<f64>,
    star2: Vec<f64>,
    edges: Vec<[u32; 2]>,
    edge_faces: Vec<[u32; 2]>,
    primal_lengths: Vec<f64>,
    dual_lengths: Vec<f64>,
    star1: Vec<f64>,
    face_edges: Vec<[u32; 3]>,
    face_edge_signs: Vec<[i8; 3]>,
    kite_areas: Vec<[f64; 3]>,
    vertex_edge_offsets: Vec<u32>,
    vertex_edges: Vec<u32>,
    vertex_edge_signs: Vec<i8>,
    vertex_faces: Vec<u32>,
    trisk_offsets: Vec<u32>,
    trisk_edges: Vec<u32>,
    trisk_weights: Vec<f64>,
    min_delaunay_margin: f64,
    area_closure_primal: f64,
    area_closure_dual: f64,
    kite_closure_error: f64,
    trisk_skew_error: f64,
}

impl DecMesh {
    /// Construct a validated DEC complex from an oriented, closed spherical Delaunay `TriMesh`.
    pub fn from_primal_delaunay(primal: TriMesh) -> Result<Self, DecError> {
        let verts = primal.vertices();
        let faces = primal.faces();
        let face_nbrs = primal.neighbors();
        let v_count = verts.len();
        let f_count = faces.len();

        // 1. Tangent-frame spherical circumcenters and exact primal triangle areas.
        let mut circumcenters = Vec::with_capacity(f_count);
        let mut tri_areas = Vec::with_capacity(f_count);
        let mut star2 = Vec::with_capacity(f_count);
        for f in faces {
            let pts = f.map(|id| verts[id as usize]);
            let cc = circumcenter(pts).map_err(|_| DecError::NotDelaunay)?;
            let area = signed_triangle_area(pts);
            if !area.is_finite() || area <= 0.0 {
                return Err(DecError::DegenerateGeometry);
            }
            let inv_area = 1.0 / area;
            if !inv_area.is_finite() || inv_area <= 0.0 {
                return Err(DecError::DegenerateGeometry);
            }
            circumcenters.push(cc);
            tri_areas.push(area);
            star2.push(inv_area);
        }

        let area_closure_primal = (kahan_sum(&tri_areas) - 4.0 * std::f64::consts::PI).abs();
        if !area_closure_primal.is_finite() || area_closure_primal > AREA_CLOSURE_TOLERANCE {
            return Err(DecError::AreaClosure);
        }

        // 2. Certify strict spherical Delaunay empty-circumcap margin across every primal edge.
        let mut min_delaunay_margin = f64::INFINITY;
        for (fi, f) in faces.iter().enumerate() {
            let c = circumcenters[fi];
            let r2 = (c - verts[f[0] as usize]).length_squared();
            for axis in 0..3 {
                let gi = face_nbrs[fi][axis].ok_or(DecError::NotDelaunay)? as usize;
                let a = f[(axis + 1) % 3];
                let b = f[(axis + 2) % 3];
                let opp = *faces[gi]
                    .iter()
                    .find(|&&v| v != a && v != b)
                    .ok_or(DecError::NotDelaunay)?;
                let other2 = (c - verts[opp as usize]).length_squared();
                let denom = other2 + r2;
                if !denom.is_finite()
                    || denom <= 0.0
                    || other2 - r2 <= DELAUNAY_MARGIN_EPSILON_FACTOR * f64::EPSILON * denom
                {
                    return Err(DecError::NotDelaunay);
                }
                let margin = (other2 - r2) / denom;
                if !margin.is_finite() {
                    return Err(DecError::NotDelaunay);
                }
                min_delaunay_margin = min_delaunay_margin.min(margin);
            }
        }

        // 3. Build canonical oriented edges e = (v0, v1) with v0 < v1 and [t_left, t_right].
        let mut edge_slots: BTreeMap<(u32, u32), (Option<u32>, Option<u32>)> = BTreeMap::new();
        for (fi, &[a, b, c]) in faces.iter().enumerate() {
            let fi_u32 = u32::try_from(fi).map_err(|_| DecError::DegenerateGeometry)?;
            for (x, y) in [(a, b), (b, c), (c, a)] {
                if x < y {
                    let entry = edge_slots.entry((x, y)).or_insert((None, None));
                    if entry.0.replace(fi_u32).is_some() {
                        return Err(DecError::DegenerateGeometry);
                    }
                } else {
                    let entry = edge_slots.entry((y, x)).or_insert((None, None));
                    if entry.1.replace(fi_u32).is_some() {
                        return Err(DecError::DegenerateGeometry);
                    }
                }
            }
        }

        let e_count = edge_slots.len();
        if v_count as i64 - e_count as i64 + f_count as i64 != 2 {
            return Err(DecError::DegenerateGeometry);
        }

        let mut edge_index_map: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut edges = Vec::with_capacity(e_count);
        let mut edge_faces = Vec::with_capacity(e_count);
        let mut primal_lengths = Vec::with_capacity(e_count);
        let mut dual_lengths = Vec::with_capacity(e_count);
        let mut star1 = Vec::with_capacity(e_count);

        for ((v0, v1), (tl_opt, tr_opt)) in edge_slots {
            let tl = tl_opt.ok_or(DecError::DegenerateGeometry)?;
            let tr = tr_opt.ok_or(DecError::DegenerateGeometry)?;
            let ei = u32::try_from(edges.len()).map_err(|_| DecError::DegenerateGeometry)?;
            edge_index_map.insert((v0, v1), ei);

            let p0 = verts[v0 as usize];
            let p1 = verts[v1 as usize];
            let cl = circumcenters[tl as usize];
            let cr = circumcenters[tr as usize];

            let d_e = metric_angle(p0, p1);
            let tol = VERTEX_ABSOLUTE_TOLERANCE + VERTEX_RELATIVE_TOLERANCE * d_e;
            if !d_e.is_finite() || d_e <= RESOLUTION_MARGIN * tol || d_e >= std::f64::consts::PI {
                return Err(DecError::DegenerateGeometry);
            }
            let l_e = metric_angle(cl, cr);
            let s1 = l_e / d_e;
            if (cl - cr).length() <= RESOLUTION_MARGIN * tol
                || !l_e.is_finite()
                || l_e <= 0.0
                || l_e >= std::f64::consts::PI
                || !s1.is_finite()
                || s1 <= 0.0
            {
                return Err(DecError::DegenerateGeometry);
            }
            edges.push([v0, v1]);
            edge_faces.push([tl, tr]);
            primal_lengths.push(d_e);
            dual_lengths.push(l_e);
            star1.push(s1);
        }

        // 4. Face edge incidence for d1 and exact spherical kite areas.
        let mut face_edges = Vec::with_capacity(f_count);
        let mut face_edge_signs = Vec::with_capacity(f_count);
        let mut kite_areas = Vec::with_capacity(f_count);
        let mut kite_sum_by_vertex = vec![0.0_f64; v_count];
        let mut kite_closure_error = 0.0_f64;
        let mut start_face = vec![u32::MAX; v_count];

        for (fi, &[v0, v1, v2]) in faces.iter().enumerate() {
            let fi_u32 = fi as u32;
            for v in [v0, v1, v2] {
                if start_face[v as usize] == u32::MAX {
                    start_face[v as usize] = fi_u32;
                }
            }

            let mut fe = [0u32; 3];
            let mut fs = [0i8; 3];
            for (k, (x, y)) in [(v0, v1), (v1, v2), (v2, v0)].into_iter().enumerate() {
                if x < y {
                    fe[k] = *edge_index_map
                        .get(&(x, y))
                        .ok_or(DecError::DegenerateGeometry)?;
                    fs[k] = 1;
                } else {
                    fe[k] = *edge_index_map
                        .get(&(y, x))
                        .ok_or(DecError::DegenerateGeometry)?;
                    fs[k] = -1;
                }
            }
            face_edges.push(fe);
            face_edge_signs.push(fs);

            let p0 = verts[v0 as usize];
            let p1 = verts[v1 as usize];
            let p2 = verts[v2 as usize];
            let cf = circumcenters[fi];
            let m01 = geodesic_midpoint(p0, p1)?;
            let m12 = geodesic_midpoint(p1, p2)?;
            let m20 = geodesic_midpoint(p2, p0)?;

            let k0 = signed_triangle_area([p0, m01, cf]) + signed_triangle_area([p0, cf, m20]);
            let k1 = signed_triangle_area([p1, m12, cf]) + signed_triangle_area([p1, cf, m01]);
            let k2 = signed_triangle_area([p2, m20, cf]) + signed_triangle_area([p2, cf, m12]);
            if !k0.is_finite() || !k1.is_finite() || !k2.is_finite() {
                return Err(DecError::DegenerateGeometry);
            }
            kite_closure_error = kite_closure_error.max(((k0 + k1 + k2) - tri_areas[fi]).abs());
            kite_areas.push([k0, k1, k2]);
            kite_sum_by_vertex[v0 as usize] += k0;
            kite_sum_by_vertex[v1 as usize] += k1;
            kite_sum_by_vertex[v2 as usize] += k2;
        }

        // 5. Walk CCW fans around each vertex to assemble exact Voronoi areas & vertex-edge CSR.
        let mut star0 = Vec::with_capacity(v_count);
        let mut vertex_edge_offsets = Vec::with_capacity(v_count + 1);
        vertex_edge_offsets.push(0u32);
        let mut vertex_edges = Vec::with_capacity(e_count * 2);
        let mut vertex_edge_signs = Vec::with_capacity(e_count * 2);
        let mut vertex_faces = Vec::with_capacity(e_count * 2);

        for i in 0..v_count {
            let vi = u32::try_from(i).map_err(|_| DecError::DegenerateGeometry)?;
            let f_start = start_face[i] as usize;
            if f_start == u32::MAX as usize {
                return Err(DecError::DegenerateGeometry);
            }
            let mut f_cur = f_start;
            let mut f_ring = Vec::with_capacity(8);
            let mut nbr_ring = Vec::with_capacity(8);

            loop {
                let f = faces[f_cur];
                let pos = f
                    .iter()
                    .position(|&x| x == vi)
                    .ok_or(DecError::DegenerateGeometry)?;
                let next_v = f[(pos + 2) % 3];
                f_ring.push(f_cur as u32);
                nbr_ring.push(next_v);
                f_cur =
                    face_nbrs[f_cur][(pos + 1) % 3].ok_or(DecError::DegenerateGeometry)? as usize;
                if f_cur == f_start {
                    break;
                }
                if f_ring.len() > MAX_VALENCE {
                    return Err(DecError::DegenerateGeometry);
                }
            }

            let deg = f_ring.len();
            if deg < 3 {
                return Err(DecError::DegenerateGeometry);
            }

            let xi = verts[i];
            let mut voronoi_area = 0.0_f64;
            for k in 0..deg {
                let c0 = circumcenters[f_ring[k] as usize];
                let c1 = circumcenters[f_ring[(k + 1) % deg] as usize];
                let wedge = signed_triangle_area([xi, c0, c1]);
                if !wedge.is_finite() || wedge <= 0.0 {
                    return Err(DecError::DegenerateGeometry);
                }
                voronoi_area += wedge;

                let vj = nbr_ring[k];
                let (key, out_sign) = if vi < vj {
                    ((vi, vj), 1i8)
                } else {
                    ((vj, vi), -1i8)
                };
                let ei = *edge_index_map
                    .get(&key)
                    .ok_or(DecError::DegenerateGeometry)?;
                // Verify exact CCW edge-face orientation consistency:
                // outgoing ray vi -> vj has f_ring[k] on its right (CW) and f_ring[(k+1)%deg] on its left (CCW).
                let f_cw = f_ring[k];
                let f_ccw = f_ring[(k + 1) % deg];
                let [tl, tr] = edge_faces[ei as usize];
                if (out_sign == 1 && (tl != f_ccw || tr != f_cw))
                    || (out_sign == -1 && (tl != f_cw || tr != f_ccw))
                {
                    return Err(DecError::DegenerateGeometry);
                }

                vertex_faces.push(f_cw);
                vertex_edges.push(ei);
                vertex_edge_signs.push(out_sign);
            }

            if !voronoi_area.is_finite() || voronoi_area <= 0.0 {
                return Err(DecError::DegenerateGeometry);
            }
            kite_closure_error =
                kite_closure_error.max((kite_sum_by_vertex[i] - voronoi_area).abs());
            star0.push(voronoi_area);
            vertex_edge_offsets
                .push(u32::try_from(vertex_edges.len()).map_err(|_| DecError::DegenerateGeometry)?);
        }

        let area_closure_dual = (kahan_sum(&star0) - 4.0 * std::f64::consts::PI).abs();
        if !area_closure_dual.is_finite() || area_closure_dual > AREA_CLOSURE_TOLERANCE {
            return Err(DecError::AreaClosure);
        }
        if !kite_closure_error.is_finite() || kite_closure_error > KITE_CLOSURE_TOLERANCE {
            return Err(DecError::AreaClosure);
        }

        let mut mesh = Self {
            primal,
            circumcenters,
            star0,
            tri_areas,
            star2,
            edges,
            edge_faces,
            primal_lengths,
            dual_lengths,
            star1,
            face_edges,
            face_edge_signs,
            kite_areas,
            vertex_edge_offsets,
            vertex_edges,
            vertex_edge_signs,
            vertex_faces,
            trisk_offsets: Vec::new(),
            trisk_edges: Vec::new(),
            trisk_weights: Vec::new(),
            min_delaunay_margin,
            area_closure_primal,
            area_closure_dual,
            kite_closure_error,
            trisk_skew_error: 0.0,
        };
        mesh.assemble_trisk()?;
        Ok(mesh)
    }

    /// Step 6 of [`Self::from_primal_delaunay`]: assemble the TRiSK weights from the
    /// kite areas and Voronoi areas and certify their skew-symmetry.
    ///
    /// `w_{e,e'} + w_{e',e}` equals the rounding gap between a cell's kite-area fractions
    /// and one. Each area carries an absolute rounding error of order `eps * h` while the
    /// cell area is of order `h^2`, so the gap grows like `eps / h` as cells shrink. The
    /// tolerance is therefore `max(1e-12, 64 eps / h_min)` with `h_min` the smallest primal
    /// edge length in radians; it equals the historical absolute `1e-12` for every mesh
    /// with `h_min >= 64 eps / 1e-12` (about 0.014 rad), so coarse meshes are judged as before.
    fn assemble_trisk(&mut self) -> Result<(), DecError> {
        let faces = self.primal.faces();
        let e_count = self.edges.len();
        let v_count = self.star0.len();
        let star0 = &self.star0;
        let kite_areas = &self.kite_areas;
        let vertex_edge_offsets = &self.vertex_edge_offsets;
        let vertex_edges = &self.vertex_edges;
        let vertex_edge_signs = &self.vertex_edge_signs;
        let vertex_faces = &self.vertex_faces;

        // 6. Precompute exact sparse skew-symmetric TRiSK weights w_{e, e'}.
        // For cell i with CCW incident faces f_0..f_{d-1} and edges e_0..e_{d-1} where
        // f_b lies strictly between e_{b-1} and e_b in CCW order:
        // w_{e_a, e_b} = n_{i, e_a} * n_{i, e_b} * (sum_{f CCW e_a -> e_b} R_{i, f} - 1/2).
        let mut trisk_rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); e_count];
        for i in 0..v_count {
            let vi = i as u32;
            let a0 = vertex_edge_offsets[i] as usize;
            let a1 = vertex_edge_offsets[i + 1] as usize;
            let deg = a1 - a0;
            let inv_area = 1.0 / star0[i];

            let mut r_frac = Vec::with_capacity(deg);
            for k in 0..deg {
                let fi = vertex_faces[a0 + k] as usize;
                let local_pos = faces[fi]
                    .iter()
                    .position(|&x| x == vi)
                    .ok_or(DecError::DegenerateGeometry)?;
                r_frac.push(kite_areas[fi][local_pos] * inv_area);
            }

            for a in 0..deg {
                let ea = vertex_edges[a0 + a];
                let sa = f64::from(vertex_edge_signs[a0 + a]);
                let mut cum_r = 0.0_f64;
                for step in 1..deg {
                    let b = (a + step) % deg;
                    cum_r += r_frac[b];
                    let eb = vertex_edges[a0 + b];
                    let sb = f64::from(vertex_edge_signs[a0 + b]);
                    let w = sa * sb * (cum_r - 0.5);
                    if !w.is_finite() {
                        return Err(DecError::DegenerateGeometry);
                    }
                    trisk_rows[ea as usize].push((eb, w));
                }
            }
        }

        let mut trisk_offsets = Vec::with_capacity(e_count + 1);
        trisk_offsets.push(0u32);
        let mut trisk_edges = Vec::new();
        let mut trisk_weights = Vec::new();
        for row in &mut trisk_rows {
            row.sort_unstable_by_key(|&(e_nbr, _)| e_nbr);
            // Distinct primal edges on a simple sphere triangulation share at most one cell.
            for win in row.windows(2) {
                if win[0].0 == win[1].0 {
                    return Err(DecError::DegenerateGeometry);
                }
            }
            for &(e_nbr, w) in row.iter() {
                trisk_edges.push(e_nbr);
                trisk_weights.push(w);
            }
            trisk_offsets
                .push(u32::try_from(trisk_edges.len()).map_err(|_| DecError::DegenerateGeometry)?);
        }

        let mut trisk_skew_error = 0.0_f64;
        for e in 0..e_count {
            let r0 = trisk_offsets[e] as usize;
            let r1 = trisk_offsets[e + 1] as usize;
            for k in r0..r1 {
                let ep = trisk_edges[k] as usize;
                let w = trisk_weights[k];
                let p0 = trisk_offsets[ep] as usize;
                let p1 = trisk_offsets[ep + 1] as usize;
                let idx = trisk_edges[p0..p1]
                    .binary_search(&(e as u32))
                    .map_err(|_| DecError::DegenerateGeometry)?;
                let w_rev = trisk_weights[p0 + idx];
                trisk_skew_error = trisk_skew_error.max((w + w_rev).abs());
            }
        }
        let h_min = self
            .primal_lengths
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let skew_tolerance = trisk_skew_tolerance(h_min);
        if !trisk_skew_error.is_finite() || trisk_skew_error > skew_tolerance {
            return Err(DecError::DegenerateGeometry);
        }
        self.trisk_offsets = trisk_offsets;
        self.trisk_edges = trisk_edges;
        self.trisk_weights = trisk_weights;
        self.trisk_skew_error = trisk_skew_error;
        Ok(())
    }

    /// Build a validated `DecMesh` directly from a `HexA3` grid at `level` within `max_sites`.
    pub fn from_hex_a3(grid: &HexA3, level: u8, max_sites: usize) -> Result<Self, DecError> {
        let n_sites_u64 = grid.cell_count(level)?;
        let n_faces_u64 = grid.face_count(level)?;
        let n_sites = usize::try_from(n_sites_u64).map_err(|_| HexError::ResourceLimit)?;
        let n_faces = usize::try_from(n_faces_u64).map_err(|_| HexError::ResourceLimit)?;
        if n_sites > max_sites || n_sites > u32::MAX as usize || n_faces > u32::MAX as usize {
            return Err(DecError::Hex(HexError::ResourceLimit));
        }

        let mut query = HexQuery::new(grid, max_sites);
        let mut sites = Vec::with_capacity(n_sites);
        for v in 0..n_sites_u64 {
            let p = query
                .center(HexCell {
                    resolution: level,
                    vertex: v,
                })?
                .normalize();
            sites.push(p);
        }

        let mut faces = Vec::with_capacity(n_faces);
        for f in 0..n_faces_u64 {
            let [a, b, c] = grid.face_vertices(level, f)?;
            let mut tri = [
                u32::try_from(a).map_err(|_| HexError::ResourceLimit)?,
                u32::try_from(b).map_err(|_| HexError::ResourceLimit)?,
                u32::try_from(c).map_err(|_| HexError::ResourceLimit)?,
            ];
            let pa = sites[tri[0] as usize];
            let pb = sites[tri[1] as usize];
            let pc = sites[tri[2] as usize];
            if pa.dot((pb - pa).cross(pc - pa)) < 0.0 {
                tri.swap(1, 2);
            }
            faces.push(tri);
        }

        let primal = TriMesh::new(sites, faces)?;
        Self::from_primal_delaunay(primal)
    }

    /// Build a validated `DecMesh` directly from the default `SmoothCatalan` Aperture-4
    /// Catalan pentakis grid at `level` within `max_sites`.
    pub fn from_smooth_catalan(level: u8, max_sites: usize) -> Result<Self, DecError> {
        let base = pentakis_seed().map_err(AmrError::from)?;
        let grid = HexA3::with_aperture(base, Aperture::Four)?
            .with_geometry(HexGeometry::SmoothCatalan)?;
        Self::from_hex_a3(&grid, level, max_sites)
    }

    /// Build a validated `DecMesh` directly from a conforming strictly Delaunay `AmrMesh`.
    pub fn from_amr(amr: &AmrMesh) -> Result<Self, DecError> {
        Self::from_primal_delaunay(amr.primal_mesh().clone())
    }

    pub fn vertex_count(&self) -> usize {
        self.star0.len()
    }
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }
    pub fn face_count(&self) -> usize {
        self.tri_areas.len()
    }
    pub fn primal_mesh(&self) -> &TriMesh {
        &self.primal
    }
    pub fn sites(&self) -> &[Vec3] {
        self.primal.vertices()
    }
    pub fn faces(&self) -> &[[u32; 3]] {
        self.primal.faces()
    }
    pub fn circumcenters(&self) -> &[Vec3] {
        &self.circumcenters
    }
    pub fn edges(&self) -> &[[u32; 2]] {
        &self.edges
    }
    pub fn edge_faces(&self) -> &[[u32; 2]] {
        &self.edge_faces
    }
    pub fn face_edges(&self) -> &[[u32; 3]] {
        &self.face_edges
    }
    pub fn face_edge_signs(&self) -> &[[i8; 3]] {
        &self.face_edge_signs
    }
    pub fn star0(&self) -> &[f64] {
        &self.star0
    }
    pub fn star1(&self) -> &[f64] {
        &self.star1
    }
    pub fn star2(&self) -> &[f64] {
        &self.star2
    }
    pub fn tri_areas(&self) -> &[f64] {
        &self.tri_areas
    }
    pub fn primal_lengths(&self) -> &[f64] {
        &self.primal_lengths
    }
    pub fn dual_lengths(&self) -> &[f64] {
        &self.dual_lengths
    }
    pub fn kite_areas(&self) -> &[[f64; 3]] {
        &self.kite_areas
    }
    pub fn trisk_offsets(&self) -> &[u32] {
        &self.trisk_offsets
    }
    pub fn trisk_edges(&self) -> &[u32] {
        &self.trisk_edges
    }
    pub fn trisk_weights(&self) -> &[f64] {
        &self.trisk_weights
    }
    pub fn vertex_faces(&self) -> &[u32] {
        &self.vertex_faces
    }
    pub(crate) fn vertex_edge_offsets(&self) -> &[u32] {
        &self.vertex_edge_offsets
    }
    pub fn min_delaunay_margin(&self) -> f64 {
        self.min_delaunay_margin
    }

    // ---------------------------------------------------------------------
    // Exact DEC Cochain & Vector-Calculus Operators
    // ---------------------------------------------------------------------

    /// Primal coboundary `d0: C^0 -> C^1`, `(d0 phi)_e = phi[v1] - phi[v0]`.
    pub fn d0(&self, phi: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(phi, self.vertex_count())?;
        Ok(self
            .edges
            .iter()
            .map(|&[v0, v1]| phi[v1 as usize] - phi[v0 as usize])
            .collect())
    }

    /// Primal coboundary `d1: C^1 -> C^2`, `(d1 alpha)_f = sum_k sign[f][k] * alpha[edge[f][k]]`.
    pub fn d1(&self, alpha: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(alpha, self.edge_count())?;
        Ok(self
            .face_edges
            .iter()
            .zip(&self.face_edge_signs)
            .map(|(&fe, &fs)| {
                f64::from(fs[0]) * alpha[fe[0] as usize]
                    + f64::from(fs[1]) * alpha[fe[1] as usize]
                    + f64::from(fs[2]) * alpha[fe[2] as usize]
            })
            .collect())
    }

    /// Algebraic transpose `d0^T: C^1 -> C^0`.
    pub fn d0_transpose(&self, beta: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(beta, self.edge_count())?;
        let mut out = vec![0.0_f64; self.vertex_count()];
        for (ei, &[v0, v1]) in self.edges.iter().enumerate() {
            let b = beta[ei];
            out[v0 as usize] -= b;
            out[v1 as usize] += b;
        }
        Ok(out)
    }

    /// Algebraic transpose `d1^T: C^2 -> C^1`, `(d1^T gamma)_e = gamma[t_left] - gamma[t_right]`.
    pub fn d1_transpose(&self, gamma: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(gamma, self.face_count())?;
        Ok(self
            .edge_faces
            .iter()
            .map(|&[tl, tr]| gamma[tl as usize] - gamma[tr as usize])
            .collect())
    }

    /// Discrete unit-sphere gradient `grad(phi)_e = (phi[v1] - phi[v0]) / d_e`.
    pub fn grad(&self, phi: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(phi, self.vertex_count())?;
        Ok(self
            .edges
            .iter()
            .zip(&self.primal_lengths)
            .map(|(&[v0, v1], &de)| (phi[v1 as usize] - phi[v0 as usize]) / de)
            .collect())
    }

    /// Discrete unit-sphere divergence `div(u)_i = (1 / A_i) * sum_{e ni i} out_sign(i, e) * l_e * u_e`.
    ///
    /// With `out_sign(v0, e) = +1` and `out_sign(v1, e) = -1`, `div(grad(phi))` is
    /// symmetric negative semi-definite under the `star0` inner product.
    pub fn div(&self, u: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(u, self.edge_count())?;
        let mut out = vec![0.0_f64; self.vertex_count()];
        for (i, slot) in out.iter_mut().enumerate() {
            let a0 = self.vertex_edge_offsets[i] as usize;
            let a1 = self.vertex_edge_offsets[i + 1] as usize;
            let mut flux = 0.0_f64;
            for k in a0..a1 {
                let e = self.vertex_edges[k] as usize;
                let s = f64::from(self.vertex_edge_signs[k]);
                flux += s * self.dual_lengths[e] * u[e];
            }
            *slot = flux / self.star0[i];
        }
        Ok(out)
    }

    /// Discrete unit-sphere curl (relative vorticity) `curl(u)_f = (1 / T_f) * (d1 (d * u))_f`.
    pub fn curl(&self, u: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(u, self.edge_count())?;
        Ok(self
            .face_edges
            .iter()
            .zip(&self.face_edge_signs)
            .zip(&self.star2)
            .map(|((&fe, &fs), &inv_t)| {
                let circ = f64::from(fs[0])
                    * self.primal_lengths[fe[0] as usize]
                    * u[fe[0] as usize]
                    + f64::from(fs[1]) * self.primal_lengths[fe[1] as usize] * u[fe[1] as usize]
                    + f64::from(fs[2]) * self.primal_lengths[fe[2] as usize] * u[fe[2] as usize];
                circ * inv_t
            })
            .collect())
    }

    /// Discrete unit-sphere skew gradient `(k x grad psi) . n_e = (psi[t_right] - psi[t_left]) / l_e`.
    ///
    /// Satisfies `div(skew_grad(psi)) == 0` identically and `curl(skew_grad(psi))` negative semi-definite.
    pub fn skew_grad(&self, psi: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(psi, self.face_count())?;
        Ok(self
            .edge_faces
            .iter()
            .zip(&self.dual_lengths)
            .map(|(&[tl, tr], &le)| (psi[tr as usize] - psi[tl as usize]) / le)
            .collect())
    }

    /// Positive semi-definite 0-cochain Hodge Laplacian `Delta_0 phi = star0^-1 d0^T star1 d0 phi = -div(grad(phi))`.
    pub fn hodge_laplacian_0(&self, phi: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(phi, self.vertex_count())?;
        let d0_phi = self.d0(phi)?;
        let weighted: Vec<f64> = d0_phi
            .iter()
            .zip(&self.star1)
            .map(|(&a, &s1)| a * s1)
            .collect();
        let d0t = self.d0_transpose(&weighted)?;
        Ok(d0t.iter().zip(&self.star0).map(|(&x, &a)| x / a).collect())
    }

    /// Positive definite (on `S^2`) 1-cochain Hodge Laplacian
    /// `Delta_1 alpha = d0 star0^-1 d0^T star1 alpha + star1^-1 d1^T star2 d1 alpha`.
    pub fn hodge_laplacian_1(&self, alpha: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(alpha, self.edge_count())?;
        // Coexact term: d0 star0^-1 d0^T star1 alpha
        let s1_a: Vec<f64> = alpha
            .iter()
            .zip(&self.star1)
            .map(|(&a, &s1)| a * s1)
            .collect();
        let d0t_s1_a = self.d0_transpose(&s1_a)?;
        let inv0: Vec<f64> = d0t_s1_a
            .iter()
            .zip(&self.star0)
            .map(|(&x, &a)| x / a)
            .collect();
        let term1 = self.d0(&inv0)?;

        // Exact-dual term: star1^-1 d1^T star2 d1 alpha
        let d1_a = self.d1(alpha)?;
        let s2_d1_a: Vec<f64> = d1_a
            .iter()
            .zip(&self.star2)
            .map(|(&x, &s2)| x * s2)
            .collect();
        let d1t = self.d1_transpose(&s2_d1_a)?;

        Ok(term1
            .iter()
            .zip(&d1t)
            .zip(&self.star1)
            .map(|((&t1, &t2), &s1)| t1 + t2 / s1)
            .collect())
    }

    /// Positive semi-definite 2-cochain Hodge Laplacian `Delta_2 gamma = d1 star1^-1 d1^T star2 gamma`.
    pub fn hodge_laplacian_2(&self, gamma: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(gamma, self.face_count())?;
        let s2_g: Vec<f64> = gamma
            .iter()
            .zip(&self.star2)
            .map(|(&g, &s2)| g * s2)
            .collect();
        let d1t = self.d1_transpose(&s2_g)?;
        let inv1: Vec<f64> = d1t
            .iter()
            .zip(&self.star1)
            .map(|(&x, &s1)| x / s1)
            .collect();
        self.d1(&inv1)
    }

    /// Positive definite (on `S^2`) velocity 1-form Hodge Laplacian
    /// `Delta_vec u = -grad(div(u)) - skew_grad(curl(u)) = D^-1 Delta_1 (D u)`.
    pub fn vector_laplacian(&self, u: &[f64]) -> Result<Vec<f64>, DecError> {
        validate_slice(u, self.edge_count())?;
        let div_u = self.div(u)?;
        let curl_u = self.curl(u)?;
        let g_div = self.grad(&div_u)?;
        let sg_curl = self.skew_grad(&curl_u)?;
        Ok(g_div.iter().zip(&sg_curl).map(|(&a, &b)| -a - b).collect())
    }

    /// Weighted discrete 1-form velocity inner product `<u, v>_1 = sum_e d_e * l_e * u_e * v_e`.
    pub fn velocity_inner_product(&self, u: &[f64], v: &[f64]) -> Result<f64, DecError> {
        validate_slice(u, self.edge_count())?;
        validate_slice(v, self.edge_count())?;
        Ok(u.iter()
            .zip(v)
            .zip(self.primal_lengths.iter().zip(&self.dual_lengths))
            .map(|((&ue, &ve), (&de, &le))| de * le * ue * ve)
            .sum())
    }

    /// Run exact algebraic and geometric integrity checks on the DEC complex.
    pub fn verify_complex(&self) -> ComplexDiagnostics {
        // 1. Exact incidence product D1 * D0 (every entry must be identically 0).
        let mut max_d1_d0 = 0.0_f64;
        for f in 0..self.face_count() {
            let mut acc: BTreeMap<u32, i32> = BTreeMap::new();
            for k in 0..3 {
                let e = self.face_edges[f][k] as usize;
                let s = i32::from(self.face_edge_signs[f][k]);
                let [v0, v1] = self.edges[e];
                *acc.entry(v0).or_insert(0) -= s;
                *acc.entry(v1).or_insert(0) += s;
            }
            for &val in acc.values() {
                max_d1_d0 = max_d1_d0.max(f64::from(val.abs()));
            }
        }

        // 2. Evaluate |div(skew_grad(psi))|_inf on a smooth unit-amplitude streamfunction.
        let psi: Vec<f64> = self
            .circumcenters
            .iter()
            .map(|c| c.x + 0.5 * c.y - 0.3 * c.z)
            .collect();
        let sg = self.skew_grad(&psi).unwrap_or_default();
        let div_sg = self.div(&sg).unwrap_or_default();
        let max_div_skew_grad = div_sg.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);

        let min_star1 = self.star1.iter().copied().fold(f64::INFINITY, f64::min);

        ComplexDiagnostics {
            max_d1_d0,
            max_div_skew_grad,
            area_closure_primal: self.area_closure_primal,
            area_closure_dual: self.area_closure_dual,
            kite_closure_error: self.kite_closure_error,
            min_star1,
            trisk_skew_error: self.trisk_skew_error,
            min_delaunay_margin: self.min_delaunay_margin,
        }
    }

    // ---------------------------------------------------------------------
    // Spherical Helmholtz-Hodge Decomposition (HHD) & Divergence Projection
    // ---------------------------------------------------------------------

    fn apply_a0(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (ei, &[v0, v1]) in self.edges.iter().enumerate() {
            let flux = self.star1[ei] * (x[v1 as usize] - x[v0 as usize]);
            out[v0 as usize] -= flux;
            out[v1 as usize] += flux;
        }
    }

    fn diag_a0(&self) -> Vec<f64> {
        let mut diag = vec![0.0_f64; self.vertex_count()];
        for (ei, &[v0, v1]) in self.edges.iter().enumerate() {
            let s1 = self.star1[ei];
            diag[v0 as usize] += s1;
            diag[v1 as usize] += s1;
        }
        diag
    }

    fn apply_a2(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (ei, &[tl, tr]) in self.edge_faces.iter().enumerate() {
            let flux = (x[tl as usize] - x[tr as usize]) / self.star1[ei];
            out[tl as usize] += flux;
            out[tr as usize] -= flux;
        }
    }

    fn diag_a2(&self) -> Vec<f64> {
        let mut diag = vec![0.0_f64; self.face_count()];
        for (ei, &[tl, tr]) in self.edge_faces.iter().enumerate() {
            let inv_s1 = 1.0 / self.star1[ei];
            diag[tl as usize] += inv_s1;
            diag[tr as usize] += inv_s1;
        }
        diag
    }

    fn solve_potential(
        &self,
        u: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> Result<(Vec<f64>, usize, f64), DecError> {
        // A0 phi = -M0 div(u) = d0^T (l * u)
        let mut rhs = vec![0.0_f64; self.vertex_count()];
        for (ei, &[v0, v1]) in self.edges.iter().enumerate() {
            let lu = self.dual_lengths[ei] * u[ei];
            rhs[v0 as usize] -= lu;
            rhs[v1 as usize] += lu;
        }
        let diag = self.diag_a0();
        let (mut phi, iters, rel_res) =
            pcg_zero_mean(&rhs, &diag, tol, max_iters, |x, out| self.apply_a0(x, out))?;
        subtract_area_mean(&mut phi, &self.star0);
        Ok((phi, iters, rel_res))
    }

    fn solve_streamfunction(
        &self,
        u: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> Result<(Vec<f64>, usize, f64), DecError> {
        // A2 psi = -M2 curl(u) = -d1 (d * u)
        let mut rhs = vec![0.0_f64; self.face_count()];
        for (fi, (&fe, &fs)) in self
            .face_edges
            .iter()
            .zip(&self.face_edge_signs)
            .enumerate()
        {
            let circ = f64::from(fs[0]) * self.primal_lengths[fe[0] as usize] * u[fe[0] as usize]
                + f64::from(fs[1]) * self.primal_lengths[fe[1] as usize] * u[fe[1] as usize]
                + f64::from(fs[2]) * self.primal_lengths[fe[2] as usize] * u[fe[2] as usize];
            rhs[fi] = -circ;
        }
        let diag = self.diag_a2();
        let (mut psi, iters, rel_res) =
            pcg_zero_mean(&rhs, &diag, tol, max_iters, |x, out| self.apply_a2(x, out))?;
        subtract_area_mean(&mut psi, &self.tri_areas);
        Ok((psi, iters, rel_res))
    }

    /// Decompose edge velocity field `u = u_div + u_curl + u_harmonic` on `S^2`
    /// using Jacobi-preconditioned Conjugate Gradient on zero-mean gauge-pinned
    /// SPD operators `A0 = d0^T star1 d0` and `A2 = d1 star1^-1 d1^T`.
    pub fn helmholtz_hodge_decompose(
        &self,
        u: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> Result<HhdResult, DecError> {
        validate_slice(u, self.edge_count())?;
        validate_solver_params(tol, max_iters)?;

        let (phi, potential_iters, potential_residual) = self.solve_potential(u, tol, max_iters)?;
        let (psi, stream_iters, stream_residual) = self.solve_streamfunction(u, tol, max_iters)?;

        let u_div = self.grad(&phi)?;
        let u_curl = self.skew_grad(&psi)?;
        let u_harmonic: Vec<f64> = u
            .iter()
            .zip(&u_div)
            .zip(&u_curl)
            .map(|((&ue, &ud), &uc)| ue - ud - uc)
            .collect();

        let ip_dc = self.velocity_inner_product(&u_div, &u_curl)?;
        let norm_d = self.velocity_inner_product(&u_div, &u_div)?.max(0.0).sqrt();
        let norm_c = self
            .velocity_inner_product(&u_curl, &u_curl)?
            .max(0.0)
            .sqrt();
        let orthogonality_error = if norm_d > 0.0 && norm_c > 0.0 {
            ip_dc.abs() / (norm_d * norm_c)
        } else {
            0.0
        };

        let norm_u = self.velocity_inner_product(u, u)?.max(0.0).sqrt();
        let norm_h = self
            .velocity_inner_product(&u_harmonic, &u_harmonic)?
            .max(0.0)
            .sqrt();
        let harmonic_norm_ratio = if norm_u > 0.0 { norm_h / norm_u } else { 0.0 };

        Ok(HhdResult {
            phi,
            psi,
            u_div,
            u_curl,
            u_harmonic,
            potential_iters,
            stream_iters,
            potential_residual,
            stream_residual,
            orthogonality_error,
            harmonic_norm_ratio,
        })
    }

    /// Project edge velocity `u` onto the exact discretely divergence-free subspace
    /// `u_out = u - grad(phi)` with `div(u_out) = 0`.
    pub fn project_divergence_free(
        &self,
        u: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> Result<Vec<f64>, DecError> {
        validate_slice(u, self.edge_count())?;
        validate_solver_params(tol, max_iters)?;
        let (phi, _, _) = self.solve_potential(u, tol, max_iters)?;
        let g = self.grad(&phi)?;
        Ok(u.iter().zip(&g).map(|(&ue, &ge)| ue - ge).collect())
    }

    // ---------------------------------------------------------------------
    // TRiSK Mimetic Nonlinear Rotating Shallow-Water Core (Ringler et al. 2010)
    // ---------------------------------------------------------------------

    /// Evaluate planetary vorticity `f_f = 2 * omega * (rotation_axis . c_f)` at dual vertices.
    pub fn trisk_coriolis_f(&self, params: &TriskParams) -> Result<Vec<f64>, DecError> {
        let axis = params.validate(self.vertex_count())?;
        Ok(self
            .circumcenters
            .iter()
            .map(|c| 2.0 * params.omega * axis.dot(*c))
            .collect())
    }

    /// Evaluate the semi-discrete vector-invariant nonlinear rotating shallow-water RHS
    /// `(dh/dt, du/dt)` using exact TRiSK skew-symmetric PV flux reconstruction.
    ///
    /// Accuracy limit: these Voronoi meshes are not centroidal, and the TRiSK tangential
    /// reconstruction loses convergence order under refinement. On the Williamson-2
    /// steady state (A4 slice-and-dice grid, no tilt) the momentum-tendency error falls at
    /// rates of about 2.0, 1.1, 0.8 and 0.5 per level from level 1 to level 4, and the
    /// maximum-norm reconstruction error has stopped decreasing by level 4. The test suite
    /// checks only that the error decreases through level 3.
    pub fn trisk_rhs(
        &self,
        state: &TriskState,
        params: &TriskParams,
    ) -> Result<TriskState, DecError> {
        let (rhs, _) = self.trisk_rhs_with_work(state, params)?;
        Ok(rhs)
    }

    fn trisk_rhs_with_work(
        &self,
        state: &TriskState,
        params: &TriskParams,
    ) -> Result<(TriskState, f64), DecError> {
        let v_count = self.vertex_count();
        let e_count = self.edge_count();
        let f_count = self.face_count();
        validate_slice(&state.h, v_count)?;
        validate_slice(&state.u, e_count)?;
        let axis = params.validate(v_count)?;
        if state.h.iter().any(|&hi| hi <= 0.0) {
            return Err(DecError::InvalidParameter(
                "fluid thickness h must be strictly positive",
            ));
        }

        let inv_r = 1.0 / params.radius_meters;

        // 1. Midpoint edge thickness h_e and mass flux F_e = h_e * u_e.
        let mut flux = Vec::with_capacity(e_count);
        for (ei, &[v0, v1]) in self.edges.iter().enumerate() {
            let h_e = 0.5 * (state.h[v0 as usize] + state.h[v1 as usize]);
            flux.push(h_e * state.u[ei]);
        }

        // 2. Continuity equation: dh/dt = -(1 / R) * div_unit(F).
        let div_flux = self.div(&flux)?;
        let dh_dt: Vec<f64> = div_flux.iter().map(|&d| -inv_r * d).collect();
        if dh_dt.iter().any(|v| !v.is_finite()) {
            return Err(DecError::InvalidParameter(
                "continuity tendency overflowed to nonfinite value",
            ));
        }

        // 3. Cell kinetic energy K_i = (1 / A_i) * sum_{e ni i} (1/4) d_e l_e u_e^2
        //    and total Bernoulli head Phi_i = g * (h_i + b_i) + K_i.
        let mut head = Vec::with_capacity(v_count);
        let topo = params.topography.as_deref();
        for i in 0..v_count {
            let a0 = self.vertex_edge_offsets[i] as usize;
            let a1 = self.vertex_edge_offsets[i + 1] as usize;
            let mut ke_sum = 0.0_f64;
            for k in a0..a1 {
                let e = self.vertex_edges[k] as usize;
                let ue = state.u[e];
                ke_sum += 0.25 * self.primal_lengths[e] * self.dual_lengths[e] * ue * ue;
            }
            let ki = ke_sum / self.star0[i];
            let bi = topo.map_or(0.0, |b| b[i]);
            head.push(params.gravity * (state.h[i] + bi) + ki);
        }

        // 4. Relative vorticity zeta_f = (1 / R) * curl_unit(u), dual thickness h_f via exact kite areas,
        //    and potential vorticity q_f = (zeta_f + f_f) / h_f, q_e = 0.5 * (q_{t_left} + q_{t_right}).
        let curl_u = self.curl(&state.u)?;
        let mut q_face = Vec::with_capacity(f_count);
        for (fi, &curl_fi) in curl_u.iter().enumerate() {
            let [v0, v1, v2] = self.faces()[fi];
            let [k0, k1, k2] = self.kite_areas[fi];
            let h_f =
                (k0 * state.h[v0 as usize] + k1 * state.h[v1 as usize] + k2 * state.h[v2 as usize])
                    * self.star2[fi];
            if !h_f.is_finite() || h_f <= 0.0 {
                return Err(DecError::InvalidParameter(
                    "dual-vertex fluid thickness h_f must be strictly positive",
                ));
            }
            let zeta_f = inv_r * curl_fi;
            let f_f = 2.0 * params.omega * axis.dot(self.circumcenters[fi]);
            let q_f = (zeta_f + f_f) / h_f;
            if !q_f.is_finite() {
                return Err(DecError::InvalidParameter(
                    "potential vorticity q_face overflowed to nonfinite value",
                ));
            }
            q_face.push(q_f);
        }

        let mut q_edge = Vec::with_capacity(e_count);
        for &[tl, tr] in &self.edge_faces {
            let q_e = 0.5 * q_face[tl as usize] + 0.5 * q_face[tr as usize];
            if !q_e.is_finite() {
                return Err(DecError::InvalidParameter(
                    "edge potential vorticity overflowed to nonfinite value",
                ));
            }
            q_edge.push(q_e);
        }

        // 5. Momentum equation:
        //    du_e/dt = -(1 / d_e) sum_{e'} w_{e, e'} * l_{e'} * 0.5*(q_e + q_{e'}) * F_{e'}
        //              - (1 / R) * grad_unit(Phi)_e.
        let grad_head = self.grad(&head)?;
        let mut du_dt = Vec::with_capacity(e_count);
        let mut coriolis_work_unit = 0.0_f64;

        for e in 0..e_count {
            let r0 = self.trisk_offsets[e] as usize;
            let r1 = self.trisk_offsets[e + 1] as usize;
            let qe = q_edge[e];
            let mut pv_acc = 0.0_f64;
            for k in r0..r1 {
                let ep = self.trisk_edges[k] as usize;
                let w = self.trisk_weights[k];
                let q_avg = 0.5 * qe + 0.5 * q_edge[ep];
                pv_acc += w * self.dual_lengths[ep] * q_avg * flux[ep];
            }
            let pv_term = -pv_acc / self.primal_lengths[e];
            let du_e = pv_term - inv_r * grad_head[e];
            if !pv_term.is_finite() || !du_e.is_finite() {
                return Err(DecError::InvalidParameter(
                    "momentum tendency du_dt overflowed to nonfinite value",
                ));
            }
            coriolis_work_unit += self.primal_lengths[e] * self.dual_lengths[e] * flux[e] * pv_term;
            du_dt.push(du_e);
        }

        let r2 = params.radius_meters * params.radius_meters;
        let coriolis_work = r2 * coriolis_work_unit;
        if !coriolis_work.is_finite() {
            return Err(DecError::InvalidParameter(
                "coriolis_work overflowed to nonfinite value",
            ));
        }
        Ok((TriskState { h: dh_dt, u: du_dt }, coriolis_work))
    }

    /// Gravity-wave time-step estimate for [`Self::trisk_step_rk4`], in seconds:
    /// `R * min_e d_e / (sqrt(g * max_i h_i) + max_e |u_e|)`.
    ///
    /// `R * min_e d_e` is the shortest primal edge (the closest pair of neighbouring
    /// cell sites) in meters, `h` is the fluid thickness in meters, `u` the normal
    /// velocity in m/s and `g` the gravity in m/s². The result is a CFL-type estimate,
    /// not a guarantee: on the level-3 Williamson-2 case the observed RK4 limit lies
    /// between 1.2 and 1.7 times it. Nothing enforces it.
    pub fn trisk_stable_dt(
        &self,
        state: &TriskState,
        params: &TriskParams,
    ) -> Result<f64, DecError> {
        validate_slice(&state.h, self.vertex_count())?;
        validate_slice(&state.u, self.edge_count())?;
        if !state.h.iter().all(|&hi| hi > 0.0) {
            return Err(DecError::InvalidParameter(
                "fluid thickness h must be finite and strictly positive",
            ));
        }
        params.validate(self.vertex_count())?;
        let h_max = state.h.iter().copied().fold(0.0_f64, f64::max);
        let u_max = state.u.iter().fold(0.0_f64, |m, &u| m.max(u.abs()));
        let d_min = self
            .primal_lengths
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let dt = params.radius_meters * d_min / ((params.gravity * h_max).sqrt() + u_max);
        if !dt.is_finite() || dt <= 0.0 {
            return Err(DecError::InvalidParameter(
                "stable time-step estimate is not finite and positive",
            ));
        }
        Ok(dt)
    }

    /// Advance the TRiSK shallow-water state by one classical 4th-order Runge-Kutta step `dt`.
    ///
    /// The step size is not checked against any stability limit. Explicit RK4 on this
    /// discretization stays stable only while `dt` is below roughly the gravity-wave CFL
    /// limit, which [`Self::trisk_stable_dt`] estimates. Above it the step can return
    /// several growing but plausible-looking states before failing with a thickness error.
    pub fn trisk_step_rk4(
        &self,
        state: &TriskState,
        params: &TriskParams,
        dt: f64,
    ) -> Result<TriskState, DecError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(DecError::InvalidParameter(
                "dt must be finite and nonnegative",
            ));
        }
        validate_slice(&state.h, self.vertex_count())?;
        validate_slice(&state.u, self.edge_count())?;
        if !state.h.iter().all(|&hi| hi.is_finite() && hi > 0.0) {
            return Err(DecError::InvalidParameter(
                "fluid thickness h must be finite and strictly positive",
            ));
        }
        if !state.u.iter().all(|&ui| ui.is_finite()) {
            return Err(DecError::InvalidParameter("velocity u must be finite"));
        }
        params.validate(self.vertex_count())?;
        if dt == 0.0 {
            return Ok(state.clone());
        }

        let k1 = self.trisk_rhs(state, params)?;
        let s2 = add_scaled_state(state, &k1, 0.5 * dt);
        let k2 = self.trisk_rhs(&s2, params)?;
        let s3 = add_scaled_state(state, &k2, 0.5 * dt);
        let k3 = self.trisk_rhs(&s3, params)?;
        let s4 = add_scaled_state(state, &k3, dt);
        let k4 = self.trisk_rhs(&s4, params)?;

        let c = dt / 6.0;
        let h_next: Vec<f64> = (0..state.h.len())
            .map(|i| state.h[i] + c * (k1.h[i] + 2.0 * k2.h[i] + 2.0 * k3.h[i] + k4.h[i]))
            .collect();
        let u_next: Vec<f64> = (0..state.u.len())
            .map(|e| state.u[e] + c * (k1.u[e] + 2.0 * k2.u[e] + 2.0 * k3.u[e] + k4.u[e]))
            .collect();

        if h_next.iter().any(|&x| !x.is_finite() || x <= 0.0)
            || u_next.iter().any(|&x| !x.is_finite())
        {
            return Err(DecError::InvalidParameter(
                "RK4 step produced nonfinite state or nonpositive fluid thickness",
            ));
        }
        Ok(TriskState {
            h: h_next,
            u: u_next,
        })
    }

    /// Compute global mass, total energy, potential enstrophy, instantaneous Coriolis/PV work,
    /// and minimum thickness for a `TriskState`.
    pub fn trisk_diagnostics(
        &self,
        state: &TriskState,
        params: &TriskParams,
    ) -> Result<TriskDiagnostics, DecError> {
        let (_, coriolis_work) = self.trisk_rhs_with_work(state, params)?;
        let axis = params.validate(self.vertex_count())?;
        let r = params.radius_meters;
        let r2 = r * r;
        let inv_r = 1.0 / r;
        let topo = params.topography.as_deref();

        let mut mass_unit = 0.0_f64;
        let mut pe_unit = 0.0_f64;
        let mut min_h = f64::INFINITY;
        for (i, &hi) in state.h.iter().enumerate() {
            let ai = self.star0[i];
            let bi = topo.map_or(0.0, |b| b[i]);
            mass_unit += ai * hi;
            pe_unit += ai * (0.5 * params.gravity * hi * hi + params.gravity * hi * bi);
            min_h = min_h.min(hi);
        }

        let mut ke_unit = 0.0_f64;
        for (ei, &[v0, v1]) in self.edges.iter().enumerate() {
            let h_e = 0.5 * (state.h[v0 as usize] + state.h[v1 as usize]);
            let ue = state.u[ei];
            ke_unit += 0.5 * self.primal_lengths[ei] * self.dual_lengths[ei] * h_e * ue * ue;
        }

        let curl_u = self.curl(&state.u)?;
        let mut enstrophy_unit = 0.0_f64;
        for (fi, &curl_fi) in curl_u.iter().enumerate() {
            let [v0, v1, v2] = self.faces()[fi];
            let [k0, k1, k2] = self.kite_areas[fi];
            let h_f =
                (k0 * state.h[v0 as usize] + k1 * state.h[v1 as usize] + k2 * state.h[v2 as usize])
                    * self.star2[fi];
            if !h_f.is_finite() || h_f <= 0.0 {
                return Err(DecError::InvalidParameter(
                    "dual-vertex fluid thickness h_f must be strictly positive",
                ));
            }
            let zeta_f = inv_r * curl_fi;
            let f_f = 2.0 * params.omega * axis.dot(self.circumcenters[fi]);
            let q_f = (zeta_f + f_f) / h_f;
            if !q_f.is_finite() {
                return Err(DecError::InvalidParameter(
                    "potential vorticity overflowed to nonfinite value",
                ));
            }
            enstrophy_unit += 0.5 * self.tri_areas[fi] * h_f * q_f * q_f;
        }

        let total_mass = r2 * mass_unit;
        let total_energy = r2 * (pe_unit + ke_unit);
        let potential_enstrophy = r2 * enstrophy_unit;
        if !total_mass.is_finite()
            || !total_energy.is_finite()
            || !potential_enstrophy.is_finite()
            || !coriolis_work.is_finite()
            || !min_h.is_finite()
            || min_h <= 0.0
        {
            return Err(DecError::InvalidParameter(
                "TRiSK diagnostics overflowed to nonfinite value",
            ));
        }

        Ok(TriskDiagnostics {
            total_mass,
            total_energy,
            potential_enstrophy,
            coriolis_work,
            min_h,
        })
    }

    /// Construct the exact analytical Williamson Test Case 2 (solid-body geostrophic balance)
    /// state with maximum zonal wind `u0`, equatorial free-surface height `h0`, and tilt angle
    /// `alpha_rad`. If `params.topography` is present, fluid thickness is `h = eta - b`.
    pub fn williamson2_state(
        &self,
        params: &TriskParams,
        u0: f64,
        h0: f64,
        alpha_rad: f64,
    ) -> Result<TriskState, DecError> {
        params.validate(self.vertex_count())?;
        if !u0.is_finite() || !h0.is_finite() || !alpha_rad.is_finite() {
            return Err(DecError::InvalidParameter(
                "u0, h0, and alpha_rad must be finite",
            ));
        }

        let axis = Vec3::new(-alpha_rad.sin(), 0.0, alpha_rad.cos()).normalize();
        let coeff = (params.radius_meters * params.omega * u0 + 0.5 * u0 * u0) / params.gravity;
        let topo = params.topography.as_deref();

        let mut h = Vec::with_capacity(self.vertex_count());
        for (i, &x) in self.sites().iter().enumerate() {
            let sin_lat = axis.dot(x);
            let eta = h0 - coeff * sin_lat * sin_lat;
            let bi = topo.map_or(0.0, |b| b[i]);
            let hi = eta - bi;
            if !hi.is_finite() || hi <= 0.0 {
                return Err(DecError::InvalidParameter(
                    "Williamson 2 thickness is nonpositive",
                ));
            }
            h.push(hi);
        }

        // Exact dual-edge averaged normal velocity from streamfunction psi = -R * u0 * (axis . c_f):
        // u_e = (1 / R) * skew_grad(psi)_e = u0 * (axis . (c_left - c_right)) / l_e,
        // which is identically discretely divergence-free (div(u) == 0 to machine precision).
        let psi: Vec<f64> = self
            .circumcenters
            .iter()
            .map(|c| -params.radius_meters * u0 * axis.dot(*c))
            .collect();
        let inv_r = 1.0 / params.radius_meters;
        let u: Vec<f64> = self
            .skew_grad(&psi)?
            .into_iter()
            .map(|v| v * inv_r)
            .collect();

        Ok(TriskState { h, u })
    }

    /// Construct the Williamson Test Case 5 isolated conical mountain topography `b(lon, lat)`.
    pub fn williamson5_topography(
        &self,
        b0: f64,
        radius_rad: f64,
        lon_c: f64,
        lat_c: f64,
    ) -> Result<Vec<f64>, DecError> {
        if !b0.is_finite()
            || b0 < 0.0
            || !radius_rad.is_finite()
            || radius_rad <= 0.0
            || !lon_c.is_finite()
            || !lat_c.is_finite()
        {
            return Err(DecError::InvalidParameter(
                "invalid Williamson 5 mountain parameters",
            ));
        }
        let mut b = Vec::with_capacity(self.vertex_count());
        for &p in self.sites() {
            let lat = p.z.clamp(-1.0, 1.0).asin();
            let lon = p.y.atan2(p.x);
            let mut dlon = (lon - lon_c) % (2.0 * std::f64::consts::PI);
            if dlon > std::f64::consts::PI {
                dlon -= 2.0 * std::f64::consts::PI;
            } else if dlon < -std::f64::consts::PI {
                dlon += 2.0 * std::f64::consts::PI;
            }
            let dlat = lat - lat_c;
            let r = (dlon * dlon + dlat * dlat).sqrt().min(radius_rad);
            b.push(b0 * (1.0 - r / radius_rad));
        }
        Ok(b)
    }

    // ---------------------------------------------------------------------
    // JSON Interchange Export ("catalan-dec-complex-v1")
    // ---------------------------------------------------------------------

    /// Export the validated DEC complex under schema `"catalan-dec-complex-v1"`.
    pub fn to_json_document(&self, radius_meters: f64) -> Result<Value, DecError> {
        validate_radius(radius_meters)?;
        let sites: Vec<[f64; 3]> = self.sites().iter().map(|p| p.to_array()).collect();
        let circumcenters: Vec<[f64; 3]> =
            self.circumcenters.iter().map(|p| p.to_array()).collect();
        Ok(json!({
            "schema": DEC_SCHEMA,
            "radiusMeters": radius_meters,
            "sites": sites,
            "faces": self.faces(),
            "circumcenters": circumcenters,
            "edges": self.edges,
            "edgeFaces": self.edge_faces,
            "faceEdges": self.face_edges,
            "faceEdgeSigns": self.face_edge_signs,
            "star0": self.star0,
            "triAreas": self.tri_areas,
            "star2": self.star2,
            "primalLengths": self.primal_lengths,
            "dualLengths": self.dual_lengths,
            "star1": self.star1,
            "kiteAreas": self.kite_areas,
            "triskOffsets": self.trisk_offsets,
            "triskEdges": self.trisk_edges,
            "triskWeights": self.trisk_weights,
            "diagnostics": {
                "minDelaunayMargin": self.min_delaunay_margin,
                "areaClosurePrimal": self.area_closure_primal,
                "areaClosureDual": self.area_closure_dual,
                "kiteClosureError": self.kite_closure_error,
                "triskSkewError": self.trisk_skew_error
            },
            "units": {
                "star0": "steradians",
                "triAreas": "steradians",
                "primalLengths": "radians",
                "dualLengths": "radians",
                "star1": "dimensionless"
            }
        }))
    }
}

fn normalize_rotation_axis(rotation_axis: Vec3) -> Result<Vec3, DecError> {
    if !rotation_axis.is_finite() {
        return Err(DecError::InvalidParameter(
            "rotation_axis must be a finite nonzero vector",
        ));
    }
    let len2 = rotation_axis.length_squared();
    if !len2.is_finite() || len2 <= 1e-24 {
        return Err(DecError::InvalidParameter(
            "rotation_axis must have finite squared norm > 1e-24",
        ));
    }
    let axis = rotation_axis / len2.sqrt();
    if !axis.is_finite() || (axis.length() - 1.0).abs() > 1e-12 {
        return Err(DecError::InvalidParameter(
            "rotation_axis failed unit normalization",
        ));
    }
    Ok(axis)
}

fn validate_radius(radius_meters: f64) -> Result<(), DecError> {
    if !radius_meters.is_finite()
        || radius_meters <= 0.0
        || !(radius_meters * radius_meters).is_finite()
    {
        return Err(DecError::InvalidParameter(
            "radius_meters must be finite, positive, and square-finite",
        ));
    }
    Ok(())
}

fn validate_slice(x: &[f64], expected: usize) -> Result<(), DecError> {
    if x.len() != expected {
        return Err(DecError::DimensionMismatch);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(DecError::InvalidParameter("field values must be finite"));
    }
    Ok(())
}

fn validate_solver_params(tol: f64, max_iters: usize) -> Result<(), DecError> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(DecError::InvalidParameter(
            "tol must be finite and positive",
        ));
    }
    if max_iters == 0 {
        return Err(DecError::InvalidParameter("max_iters must be >= 1"));
    }
    Ok(())
}

fn geodesic_midpoint(a: Vec3, b: Vec3) -> Result<Vec3, DecError> {
    let sum = a + b;
    let len = sum.length();
    if !len.is_finite() || len <= 1e-12 {
        return Err(DecError::DegenerateGeometry);
    }
    Ok(sum / len)
}

fn kahan_sum(vals: &[f64]) -> f64 {
    let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
    for &v in vals {
        let y = v - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    sum
}

fn subtract_mean(v: &mut [f64]) {
    if v.is_empty() {
        return;
    }
    let mean = kahan_sum(v) / (v.len() as f64);
    for x in v.iter_mut() {
        *x -= mean;
    }
}

fn subtract_area_mean(v: &mut [f64], areas: &[f64]) {
    let total_area = kahan_sum(areas);
    if total_area <= 0.0 {
        return;
    }
    let weighted: f64 = v.iter().zip(areas).map(|(&x, &a)| x * a).sum();
    let mean = weighted / total_area;
    for x in v.iter_mut() {
        *x -= mean;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn add_scaled_state(base: &TriskState, delta: &TriskState, scale: f64) -> TriskState {
    TriskState {
        h: base
            .h
            .iter()
            .zip(&delta.h)
            .map(|(&a, &b)| a + scale * b)
            .collect(),
        u: base
            .u
            .iter()
            .zip(&delta.u)
            .map(|(&a, &b)| a + scale * b)
            .collect(),
    }
}

/// Jacobi-preconditioned Conjugate Gradient on the zero-mean quotient subspace `1^perp`
/// for symmetric positive semi-definite graph Laplacians with 1D constant nullspace.
fn pcg_zero_mean<F>(
    rhs: &[f64],
    diag: &[f64],
    tol: f64,
    max_iters: usize,
    apply_a: F,
) -> Result<(Vec<f64>, usize, f64), DecError>
where
    F: Fn(&[f64], &mut [f64]),
{
    let n = rhs.len();
    let mut r = rhs.to_vec();
    subtract_mean(&mut r);

    let b_norm = dot(&r, &r).sqrt();
    let mut x = vec![0.0_f64; n];
    if b_norm == 0.0 {
        return Ok((x, 0, 0.0));
    }

    let inv_diag: Vec<f64> = diag
        .iter()
        .map(|&d| {
            if d.is_finite() && d > 0.0 {
                Ok(1.0 / d)
            } else {
                Err(DecError::DegenerateGeometry)
            }
        })
        .collect::<Result<_, _>>()?;

    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(&ri, &di)| ri * di).collect();
    subtract_mean(&mut z);
    let mut p = z.clone();
    let mut ap = vec![0.0_f64; n];
    let mut rz = dot(&r, &z);

    let mut last_rel = 1.0_f64;
    for iter in 1..=max_iters {
        apply_a(&p, &mut ap);
        let pap = dot(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 {
            if last_rel <= tol {
                return Ok((x, iter - 1, last_rel));
            }
            return Err(DecError::ConvergenceFailure);
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        subtract_mean(&mut r);
        let r_norm = dot(&r, &r).sqrt();
        last_rel = r_norm / b_norm;
        if !last_rel.is_finite() {
            return Err(DecError::ConvergenceFailure);
        }
        if last_rel <= tol {
            return Ok((x, iter, last_rel));
        }
        for i in 0..n {
            z[i] = r[i] * inv_diag[i];
        }
        subtract_mean(&mut z);
        let rz_new = dot(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(DecError::ConvergenceFailure);
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }

    Err(DecError::ConvergenceFailure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytic_base::pentakis_seed;
    use crate::hex_a3::{Aperture, HexGeometry};

    fn small_mesh() -> DecMesh {
        let grid = HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Four)
            .unwrap()
            .with_geometry(HexGeometry::SliceDice)
            .unwrap();
        DecMesh::from_hex_a3(&grid, 2, 50_000).unwrap()
    }

    #[test]
    fn trisk_skew_tolerance_keeps_absolute_floor_on_coarse_meshes() {
        assert_eq!(trisk_skew_tolerance(1.0), 1e-12);
        assert_eq!(trisk_skew_tolerance(0.015), 1e-12);
        let fine = trisk_skew_tolerance(1e-4);
        assert!((fine - 64.0 * f64::EPSILON / 1e-4).abs() < 1e-24);
    }

    #[test]
    fn reassembling_trisk_is_bit_identical() {
        let mesh = small_mesh();
        let mut again = mesh.clone();
        again.assemble_trisk().unwrap();
        assert_eq!(mesh.trisk_offsets, again.trisk_offsets);
        assert_eq!(mesh.trisk_edges, again.trisk_edges);
        assert_eq!(
            mesh.trisk_weights
                .iter()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>(),
            again
                .trisk_weights
                .iter()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            mesh.trisk_skew_error.to_bits(),
            again.trisk_skew_error.to_bits()
        );
    }

    #[test]
    fn broken_kite_area_is_rejected() {
        // DEC-01: the scale-aware tolerance must still catch a kite area that does not
        // close against its Voronoi cell (here off by one part in 1e6).
        let mut mesh = small_mesh();
        mesh.kite_areas[7][1] *= 1.0 + 1e-6;
        assert!(matches!(
            mesh.assemble_trisk(),
            Err(DecError::DegenerateGeometry)
        ));
    }
}
