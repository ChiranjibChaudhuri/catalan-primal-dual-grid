//! Mass-conserving conforming primal-Delaunay / dual-Voronoi adaptive mesh refinement (AMR).
//!
//! Because hexagonal DGGS dual cells are non-nested across levels while their primal
//! vertex sets are strictly nested (`V_0 ⊂ V_1 ⊂ ... ⊂ V_L`), this module builds
//! mixed-resolution spherical meshes on the primal triangulation via:
//!
//! 1. **2:1 vertex-graded Bank–Sherman–Weiser red-green closure** on Aperture-4
//!    primal triangles (with optional Aperture-3 face-barycenter insertion for
//!    mixed-aperture `A4 -> A3` transitions).
//! 2. **Mandatory local spherical Lawson edge flips** restoring strict empty-circumcap
//!    Delaunay convexity across every interface edge.
//! 3. **Exact spherical Voronoi dual assembly** using cancellation-free tangent-frame
//!    circumcenters (`crate::hex_metric::circumcenter`) and Oosterom–Strackee areas
//!    (`crate::mesh::signed_triangle_area`), yielding convex variable-valence polygons
//!    (5-, 6-, 7-, 8-sided), zero hanging nodes, exact `4π` area closure, strictly
//!    orthogonal positive conductances `c_ij = l_ij / d_ij > 0`, machine-precision
//!    global mass conservation, symmetric negative semi-definite Laplacian `M L`,
//!    and conservative edge-tiered Local Time Stepping (LTS).

use crate::{
    Vec3,
    analytic_base::{BaseError, pentakis_seed},
    hex_a3::{Aperture, HexA3, HexCell, HexError, HexGeometry},
    hex_metric::{HexQuery, circumcenter},
    mesh::{MeshError, TriMesh, signed_triangle_area},
    spherical::metric_angle,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// JSON interchange schema identifier for exported adaptive finite-volume meshes.
pub const AMR_SCHEMA: &str = "catalan-amr-finite-volume-v1";

const DELAUNAY_MARGIN_EPSILON_FACTOR: f64 = 256.0;
const LAWSON_MARGIN_EPSILON_FACTOR: f64 = 64.0;
const VERTEX_ABSOLUTE_TOLERANCE: f64 = 256.0 * f64::EPSILON;
const VERTEX_RELATIVE_TOLERANCE: f64 = 1024.0 * f64::EPSILON;
const RESOLUTION_MARGIN: f64 = 32.0;
const AREA_CLOSURE_TOLERANCE: f64 = 1e-11;
const MIN_VALENCE: usize = 3;
const MAX_VALENCE: usize = u8::MAX as usize;
const MAX_AMR_LEVEL: u8 = 12;
const MAX_LTS_SUBSTEPS: usize = 1_000_000;

/// Typed error for adaptive mesh construction, validation, and stepping.
#[derive(Debug, thiserror::Error)]
pub enum AmrError {
    #[error("adaptive red-green refinement requires an aperture-4 hexagonal grid")]
    NonA4Grid,
    #[error("invalid AMR level range: coarse={coarse}, fine={fine}")]
    InvalidLevelRange { coarse: u8, fine: u8 },
    #[error("invalid AMR parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("AMR construction exceeded configured resource budget")]
    ResourceLimit,
    #[error("primal triangulation is not strictly spherical Delaunay")]
    NotDelaunay,
    #[error("degenerate or numerically unresolved Voronoi dual edge")]
    DegenerateDualEdge,
    #[error("spherical Voronoi cell areas failed 4*pi closure check")]
    AreaClosure,
    #[error("unsupported Voronoi polygon valence {0} (expected 3..=255)")]
    InvalidValence(usize),
    #[error(transparent)]
    Hex(#[from] HexError),
    #[error(transparent)]
    Mesh(#[from] MeshError),
    #[error(transparent)]
    Base(#[from] BaseError),
}

/// Resource limits guarding adaptive primal refinement and Lawson flipping.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AmrLimits {
    pub max_faces: usize,
    pub max_sites: usize,
    pub max_lawson_flips: usize,
}

impl Default for AmrLimits {
    fn default() -> Self {
        Self {
            max_faces: 200_000,
            max_sites: 200_000,
            max_lawson_flips: 1_000_000,
        }
    }
}

/// Spherical-cap refinement region requesting primal refinement up to `target_level`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphericalCap {
    pub center: Vec3,
    pub radius_rad: f64,
    pub target_level: u8,
}

impl SphericalCap {
    pub fn new(center: Vec3, radius_rad: f64, target_level: u8) -> Result<Self, AmrError> {
        let unit_center = normalize_unit_axis(center, "nonfinite or zero cap center")?;
        if !radius_rad.is_finite() || !(0.0..=std::f64::consts::PI).contains(&radius_rad) {
            return Err(AmrError::InvalidParameter(
                "cap radius must lie in [0, pi] radians",
            ));
        }
        if target_level > MAX_AMR_LEVEL {
            return Err(AmrError::InvalidParameter(
                "target level exceeds AMR maximum",
            ));
        }
        Ok(Self {
            center: unit_center,
            radius_rad,
            target_level,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct BarycenterRing {
    center: Vec3,
    inner_radius_rad: f64,
    outer_radius_rad: f64,
}

/// Specification and builder for 2:1 graded red-green + Lawson spherical AMR meshes.
#[derive(Clone, Debug)]
pub struct AmrRefinement {
    coarse_level: u8,
    fine_level: u8,
    caps: Vec<SphericalCap>,
    barycenter_rings: Vec<BarycenterRing>,
    vertex_grading: bool,
    limits: AmrLimits,
}

impl AmrRefinement {
    /// Create a refinement builder spanning `coarse_level..=fine_level`.
    pub fn new(coarse_level: u8, fine_level: u8) -> Result<Self, AmrError> {
        if coarse_level > fine_level || fine_level > MAX_AMR_LEVEL {
            return Err(AmrError::InvalidLevelRange {
                coarse: coarse_level,
                fine: fine_level,
            });
        }
        Ok(Self {
            coarse_level,
            fine_level,
            caps: Vec::new(),
            barycenter_rings: Vec::new(),
            vertex_grading: true,
            limits: AmrLimits::default(),
        })
    }

    /// Add a spherical-cap target refinement zone.
    pub fn with_cap(
        mut self,
        center: Vec3,
        radius_rad: f64,
        target_level: u8,
    ) -> Result<Self, AmrError> {
        if target_level < self.coarse_level || target_level > self.fine_level {
            return Err(AmrError::InvalidParameter(
                "cap target_level must lie in [coarse_level, fine_level]",
            ));
        }
        self.caps
            .push(SphericalCap::new(center, radius_rad, target_level)?);
        Ok(self)
    }

    /// Add multiple nested or disjoint spherical-cap refinement zones.
    pub fn with_caps(
        mut self,
        caps: impl IntoIterator<Item = SphericalCap>,
    ) -> Result<Self, AmrError> {
        for cap in caps {
            if cap.target_level < self.coarse_level || cap.target_level > self.fine_level {
                return Err(AmrError::InvalidParameter(
                    "cap target_level must lie in [coarse_level, fine_level]",
                ));
            }
            self.caps.push(SphericalCap::new(
                cap.center,
                cap.radius_rad,
                cap.target_level,
            )?);
        }
        Ok(self)
    }

    /// Add an Aperture-3 barycenter transition annulus on unrefined coarse faces.
    pub fn with_a3_barycenter_ring(
        mut self,
        center: Vec3,
        inner_radius_rad: f64,
        outer_radius_rad: f64,
    ) -> Result<Self, AmrError> {
        let unit_center = normalize_unit_axis(center, "invalid ring center")?;
        if !inner_radius_rad.is_finite()
            || !outer_radius_rad.is_finite()
            || inner_radius_rad < 0.0
            || outer_radius_rad <= inner_radius_rad
            || outer_radius_rad > std::f64::consts::PI
        {
            return Err(AmrError::InvalidParameter("invalid barycenter ring radii"));
        }
        self.barycenter_rings.push(BarycenterRing {
            center: unit_center,
            inner_radius_rad,
            outer_radius_rad,
        });
        Ok(self)
    }

    /// Enable or disable vertex-adjacent 2:1 grading (enabled by default).
    pub fn with_vertex_grading(mut self, enabled: bool) -> Self {
        self.vertex_grading = enabled;
        self
    }

    /// Override default face/site/flip budgets.
    pub fn with_limits(mut self, limits: AmrLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Build the default Catalan pentakis slice-and-dice Aperture-4 base grid.
    pub fn default_catalan_a4_grid() -> Result<HexA3, AmrError> {
        Ok(HexA3::with_aperture(pentakis_seed()?, Aperture::Four)?
            .with_geometry(HexGeometry::SliceDice)?)
    }

    /// Build the default Catalan pentakis SmoothCatalan Aperture-4 base grid.
    pub fn default_smooth_catalan_a4_grid() -> Result<HexA3, AmrError> {
        Ok(HexA3::with_aperture(pentakis_seed()?, Aperture::Four)?
            .with_geometry(HexGeometry::SmoothCatalan)?)
    }

    /// Build the AMR mesh on the default Catalan A4 slice-and-dice grid using configured caps.
    pub fn build_catalan_default(&self) -> Result<AmrMesh, AmrError> {
        let grid = Self::default_catalan_a4_grid()?;
        self.build(&grid)
    }

    /// Build the AMR mesh on `grid` using the configured spherical caps and optional A3 rings.
    pub fn build(&self, grid: &HexA3) -> Result<AmrMesh, AmrError> {
        let caps = &self.caps;
        let coarse = self.coarse_level;
        self.build_with_face_predicate(grid, |centroid, corners, _level| {
            let mut lvl = coarse;
            if !caps.is_empty() {
                let face_circumradius = metric_angle(centroid, corners[0])
                    .max(metric_angle(centroid, corners[1]))
                    .max(metric_angle(centroid, corners[2]));
                for cap in caps {
                    if metric_angle(centroid, cap.center) <= cap.radius_rad + face_circumradius {
                        lvl = lvl.max(cap.target_level);
                    }
                }
            }
            lvl
        })
    }

    /// Build a mixed-aperture `A4 -> A3` transition mesh:
    /// coarse A4 level `coarse_level` globally, Aperture-3 barycenter transition
    /// belt for `r_a4_fine <= theta < r_a3_belt`, and A4 level `coarse_level + 1`
    /// inside `theta < r_a4_fine`.
    pub fn mixed_aperture_a4_a3(
        grid: &HexA3,
        coarse_level: u8,
        center: Vec3,
        r_a4_fine: f64,
        r_a3_belt: f64,
        limits: AmrLimits,
    ) -> Result<AmrMesh, AmrError> {
        if coarse_level >= MAX_AMR_LEVEL {
            return Err(AmrError::InvalidLevelRange {
                coarse: coarse_level,
                fine: coarse_level.saturating_add(1),
            });
        }
        if !r_a4_fine.is_finite()
            || !r_a3_belt.is_finite()
            || r_a4_fine < 0.0
            || r_a3_belt <= r_a4_fine
            || r_a3_belt > std::f64::consts::PI
        {
            return Err(AmrError::InvalidParameter(
                "mixed-aperture radii must satisfy 0 <= r_a4_fine < r_a3_belt <= pi",
            ));
        }
        let mut builder = Self::new(coarse_level, coarse_level + 1)?.with_limits(limits);
        if r_a4_fine > 0.0 {
            builder = builder.with_cap(center, r_a4_fine, coarse_level + 1)?;
        }
        builder = builder.with_a3_barycenter_ring(center, r_a4_fine, r_a3_belt)?;
        builder.build(grid)
    }

    /// Build a conforming strictly Delaunay AMR mesh using an arbitrary face-centroid
    /// target-level predicate `target_level_fn(centroid) -> level`.
    pub fn build_with_predicate<F>(
        &self,
        grid: &HexA3,
        mut target_level_fn: F,
    ) -> Result<AmrMesh, AmrError>
    where
        F: FnMut(Vec3) -> u8,
    {
        let fine = self.fine_level;
        self.build_with_face_predicate(grid, |centroid, corners, level| {
            let mut req = target_level_fn(centroid);
            // When multiple levels remain below `level`, also sample corners so a tiny
            // fine patch cannot fall between coarse face centroids.
            if level + 1 < fine {
                req = req
                    .max(target_level_fn(corners[0]))
                    .max(target_level_fn(corners[1]))
                    .max(target_level_fn(corners[2]));
            }
            req
        })
    }

    fn build_with_face_predicate<F>(
        &self,
        grid: &HexA3,
        mut face_target_level: F,
    ) -> Result<AmrMesh, AmrError>
    where
        F: FnMut(Vec3, [Vec3; 3], u8) -> u8,
    {
        if grid.aperture() != Aperture::Four {
            return Err(AmrError::NonA4Grid);
        }
        let nf_coarse = grid.face_count(self.coarse_level)?;
        let nf_coarse_usize = usize::try_from(nf_coarse).map_err(|_| AmrError::ResourceLimit)?;
        if nf_coarse_usize > self.limits.max_faces {
            return Err(AmrError::ResourceLimit);
        }
        if self.limits.max_sites == 0 || self.limits.max_faces == 0 {
            return Err(AmrError::ResourceLimit);
        }

        let mut query = HexQuery::new(grid, self.limits.max_sites);

        // Uniform fast path when coarse_level == fine_level and no A3 rings requested.
        if self.coarse_level == self.fine_level && self.barycenter_rings.is_empty() {
            let n_sites_u64 = grid.cell_count(self.coarse_level)?;
            let n_sites = usize::try_from(n_sites_u64).map_err(|_| AmrError::ResourceLimit)?;
            if n_sites > self.limits.max_sites {
                return Err(AmrError::ResourceLimit);
            }
            let mut sites = Vec::with_capacity(n_sites);
            for v in 0..n_sites_u64 {
                sites.push(
                    query
                        .center(HexCell {
                            resolution: self.coarse_level,
                            vertex: v,
                        })?
                        .normalize(),
                );
            }
            let mut faces = Vec::with_capacity(nf_coarse_usize);
            for f in 0..nf_coarse {
                let [a, b, c] = grid.face_vertices(self.coarse_level, f)?;
                faces.push([
                    u32::try_from(a).map_err(|_| AmrError::ResourceLimit)?,
                    u32::try_from(b).map_err(|_| AmrError::ResourceLimit)?,
                    u32::try_from(c).map_err(|_| AmrError::ResourceLimit)?,
                ]);
            }
            orient_faces_outward(&sites, &mut faces);
            let cell_levels = vec![self.coarse_level; n_sites];
            return AmrMesh::from_primal_with_lawson(
                sites,
                faces,
                cell_levels,
                self.limits.max_lawson_flips,
            );
        }

        let span = usize::from(self.fine_level - self.coarse_level);
        let mut red_faces: Vec<BTreeSet<u64>> = vec![BTreeSet::new(); span];

        // 1. Seed red refinement top-down from coarse_level..fine_level.
        for offset in 0..span {
            let level = self.coarse_level + offset as u8;
            let active = active_faces_at_level(grid, self.coarse_level, offset, &red_faces)?;
            for f in active {
                let verts = grid.face_vertices(level, f)?;
                let p0 = query.center(HexCell {
                    resolution: level,
                    vertex: verts[0],
                })?;
                let p1 = query.center(HexCell {
                    resolution: level,
                    vertex: verts[1],
                })?;
                let p2 = query.center(HexCell {
                    resolution: level,
                    vertex: verts[2],
                })?;
                let centroid = (p0 + p1 + p2).normalize();
                let req = face_target_level(centroid, [p0, p1, p2], level);
                if req.min(self.fine_level) > level {
                    red_faces[offset].insert(f);
                }
            }
            if red_faces[offset].len().saturating_mul(4) > self.limits.max_faces {
                return Err(AmrError::ResourceLimit);
            }
        }

        // 2. Fixed-point 2:1 grading + Bank-Sherman-Weiser red-green closure via worklists.
        let mut grade_frontier: Vec<Vec<u64>> = (0..span)
            .map(|offset| {
                if offset >= 1 {
                    red_faces[offset].iter().copied().collect()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let mut rg_candidates: Vec<Vec<u64>> = vec![Vec::new(); span];
        for offset in 0..span {
            let level = self.coarse_level + offset as u8;
            for &f in &red_faces[offset] {
                for axis in 0..3 {
                    let (g, _) = grid.face_neighbor(level, f, axis)?;
                    rg_candidates[offset].push(g);
                }
            }
        }

        loop {
            let mut changed = false;

            // (a) Top-down ancestor & 2:1 neighbor grading propagation over newly-red faces only.
            for offset in (1..span).rev() {
                if grade_frontier[offset].is_empty() {
                    continue;
                }
                let level = self.coarse_level + offset as u8;
                let batch = std::mem::take(&mut grade_frontier[offset]);
                let mut parent_additions = Vec::new();
                for f in batch {
                    parent_additions.push(f / 4);
                    if self.vertex_grading {
                        let verts = grid.face_vertices(level, f)?;
                        for v in verts {
                            for fan_f in vertex_face_fan(grid, level, f, v)? {
                                parent_additions.push(fan_f / 4);
                            }
                        }
                    } else {
                        for axis in 0..3 {
                            let (g, _) = grid.face_neighbor(level, f, axis)?;
                            parent_additions.push(g / 4);
                        }
                    }
                }
                let parent_offset = offset - 1;
                let parent_level = self.coarse_level + parent_offset as u8;
                for pf in parent_additions {
                    if red_faces[parent_offset].insert(pf) {
                        changed = true;
                        if parent_offset >= 1 {
                            grade_frontier[parent_offset].push(pf);
                        }
                        for axis in 0..3 {
                            let (pg, _) = grid.face_neighbor(parent_level, pf, axis)?;
                            rg_candidates[parent_offset].push(pg);
                        }
                        let base = pf.checked_mul(4).ok_or(AmrError::ResourceLimit)?;
                        rg_candidates[offset].extend(base..base + 4);
                    }
                }
                if red_faces[parent_offset].len().saturating_mul(4) > self.limits.max_faces {
                    return Err(AmrError::ResourceLimit);
                }
            }

            // (b) Red-green edge rule: any active leaf with >=2 bisected edges is promoted to red.
            for offset in 0..span {
                if rg_candidates[offset].is_empty() {
                    continue;
                }
                let level = self.coarse_level + offset as u8;
                let batch = std::mem::take(&mut rg_candidates[offset]);
                let mut newly_promoted = Vec::new();
                for f in batch {
                    if red_faces[offset].contains(&f) {
                        continue;
                    }
                    if offset > 0 && !red_faces[offset - 1].contains(&(f / 4)) {
                        continue;
                    }
                    let mut bisected = 0usize;
                    for axis in 0..3 {
                        let (g, _) = grid.face_neighbor(level, f, axis)?;
                        if red_faces[offset].contains(&g) {
                            bisected += 1;
                        }
                    }
                    if bisected >= 2 && red_faces[offset].insert(f) {
                        newly_promoted.push(f);
                    }
                }
                if !newly_promoted.is_empty() {
                    changed = true;
                    if red_faces[offset].len().saturating_mul(4) > self.limits.max_faces {
                        return Err(AmrError::ResourceLimit);
                    }
                    for f in newly_promoted {
                        if offset >= 1 {
                            grade_frontier[offset].push(f);
                        }
                        for axis in 0..3 {
                            let (g, _) = grid.face_neighbor(level, f, axis)?;
                            rg_candidates[offset].push(g);
                        }
                        if offset + 1 < span {
                            let base = f.checked_mul(4).ok_or(AmrError::ResourceLimit)?;
                            rg_candidates[offset + 1].extend(base..base + 4);
                        }
                    }
                }
            }

            if !changed {
                break;
            }
        }

        // 3. Emit conforming primal triangles with exact persistent global vertex IDs.
        // Track (face_verts_global, face_level, is_unrefined_coarse_leaf).
        let mut raw_faces: Vec<([u64; 3], u8, bool)> = Vec::new();
        for offset in 0..=span {
            let level = self.coarse_level + offset as u8;
            let active = active_faces_at_level(grid, self.coarse_level, offset, &red_faces)?;
            if offset == span {
                if raw_faces.len().saturating_add(active.len()) > self.limits.max_faces {
                    return Err(AmrError::ResourceLimit);
                }
                let is_coarse_leaf = offset == 0;
                for f in active {
                    let verts = grid.face_vertices(level, f)?;
                    raw_faces.push((verts, level, is_coarse_leaf));
                }
            } else {
                for f in active {
                    if red_faces[offset].contains(&f) {
                        continue;
                    }
                    let verts = grid.face_vertices(level, f)?;
                    let mut bisected_slot: Option<usize> = None;
                    for axis in 0..3 {
                        let (g, _) = grid.face_neighbor(level, f, axis)?;
                        if red_faces[offset].contains(&g) {
                            if bisected_slot.is_some() {
                                return Err(AmrError::NotDelaunay);
                            }
                            bisected_slot = Some(axis);
                        }
                    }
                    match bisected_slot {
                        None => {
                            let is_coarse_leaf = level == self.coarse_level;
                            raw_faces.push((verts, level, is_coarse_leaf));
                        }
                        Some(slot) => {
                            let opp = verts[slot];
                            let u = verts[(slot + 1) % 3];
                            let v = verts[(slot + 2) % 3];
                            // In Aperture-4, center child 4*f + 3 has vertices [ab, bc, ca],
                            // so midpoint opposite `slot` is index `(slot + 1) % 3`.
                            let center_child = grid.face_vertices(level + 1, 4 * f + 3)?;
                            let mid = center_child[(slot + 1) % 3];
                            raw_faces.push(([opp, u, mid], level + 1, false));
                            raw_faces.push(([opp, mid, v], level + 1, false));
                        }
                    }
                    if raw_faces.len() > self.limits.max_faces {
                        return Err(AmrError::ResourceLimit);
                    }
                }
            }
            if raw_faces.len() > self.limits.max_faces {
                return Err(AmrError::ResourceLimit);
            }
        }

        // 4. Compact global vertex IDs to 0..N and evaluate exact unit-sphere sites.
        let mut global_ids = BTreeSet::new();
        for (verts, _, _) in &raw_faces {
            global_ids.extend(*verts);
        }
        if global_ids.len() > self.limits.max_sites {
            return Err(AmrError::ResourceLimit);
        }
        let mut g2l = BTreeMap::new();
        let mut sites = Vec::with_capacity(global_ids.len());
        for g in global_ids {
            let local = u32::try_from(sites.len()).map_err(|_| AmrError::ResourceLimit)?;
            g2l.insert(g, local);
            let p = query
                .center(HexCell {
                    resolution: self.fine_level,
                    vertex: g,
                })?
                .normalize();
            sites.push(p);
        }

        let mut cell_levels = vec![self.coarse_level; sites.len()];
        let mut local_faces: Vec<[u32; 3]> = Vec::with_capacity(raw_faces.len());
        let mut barycenter_targets: Vec<usize> = Vec::new();

        for (verts, face_level, is_coarse_leaf) in raw_faces {
            let tri = [g2l[&verts[0]], g2l[&verts[1]], g2l[&verts[2]]];
            for &vid in &tri {
                let slot = &mut cell_levels[vid as usize];
                *slot = (*slot).max(face_level);
            }
            let fi = local_faces.len();
            local_faces.push(tri);
            if is_coarse_leaf && !self.barycenter_rings.is_empty() {
                let c = (sites[tri[0] as usize] + sites[tri[1] as usize] + sites[tri[2] as usize])
                    .normalize();
                let in_ring = self.barycenter_rings.iter().any(|ring| {
                    let ang = metric_angle(c, ring.center);
                    ang >= ring.inner_radius_rad && ang < ring.outer_radius_rad
                });
                if in_ring {
                    barycenter_targets.push(fi);
                }
            }
        }

        orient_faces_outward(&sites, &mut local_faces);

        // 5. Optional mixed-aperture A4 -> A3 barycenter 1-to-3 star insertion.
        if !barycenter_targets.is_empty() {
            insert_barycenters_1_to_3(
                &mut sites,
                &mut local_faces,
                &mut cell_levels,
                &barycenter_targets,
                self.coarse_level.saturating_add(1).min(MAX_AMR_LEVEL),
                self.limits,
            )?;
        }

        // 6. Mandatory spherical Lawson flips + strict Voronoi dual finite-volume assembly.
        AmrMesh::from_primal_with_lawson(
            sites,
            local_faces,
            cell_levels,
            self.limits.max_lawson_flips,
        )
    }
}

/// Validated conforming primal-Delaunay / dual-Voronoi adaptive spherical mesh.
#[derive(Clone, Debug)]
pub struct AmrMesh {
    primal: TriMesh,
    circumcenters: Vec<Vec3>,
    polygons: Vec<Vec<Vec3>>,
    areas: Vec<f64>,
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
    degrees: Vec<u8>,
    edge_distances: Vec<f64>,
    dual_lengths: Vec<f64>,
    conductances: Vec<f64>,
    undirected_edges: Vec<(u32, u32, f64)>,
    cell_levels: Vec<u8>,
    max_stable_unit_step: f64,
    lawson_flip_count: usize,
    min_delaunay_margin: f64,
    area_closure_error: f64,
    max_orthogonality_error: f64,
}

#[derive(Clone, Copy)]
struct EdgeGeom {
    distance: f64,
    dual_length: f64,
    conductance: f64,
}

impl AmrMesh {
    /// Construct a validated `AmrMesh` from a closed primal triangulation by running
    /// spherical Lawson edge flips followed by strict Voronoi dual assembly.
    pub fn from_primal_with_lawson(
        sites: Vec<Vec3>,
        mut faces: Vec<[u32; 3]>,
        cell_levels: Vec<u8>,
        max_lawson_flips: usize,
    ) -> Result<Self, AmrError> {
        if sites.len() != cell_levels.len() {
            return Err(AmrError::InvalidParameter(
                "sites and cell_levels length mismatch",
            ));
        }
        if !cell_levels.iter().all(|&l| l <= 30) {
            return Err(AmrError::InvalidParameter(
                "cell level exceeds schema maximum 30",
            ));
        }
        if faces.is_empty() || sites.len() > u32::MAX as usize || faces.len() > u32::MAX as usize {
            return Err(AmrError::Mesh(MeshError::Empty));
        }
        if sites.len() < 4 {
            return Err(AmrError::Mesh(MeshError::NotSphere));
        }
        if sites.iter().any(|v| {
            !v.is_finite() || !v.length_squared().is_finite() || (v.length() - 1.0).abs() > 1e-12
        }) {
            return Err(AmrError::Mesh(MeshError::NotUnitSphere));
        }
        let n_sites = u32::try_from(sites.len()).map_err(|_| AmrError::Mesh(MeshError::Empty))?;
        for &[a, b, c] in &faces {
            if a >= n_sites || b >= n_sites || c >= n_sites {
                return Err(AmrError::Mesh(MeshError::BadVertexIndex));
            }
            if a == b || b == c || c == a {
                return Err(AmrError::Mesh(MeshError::Degenerate));
            }
        }
        orient_faces_outward(&sites, &mut faces);
        let lawson_flip_count = lawson_flip_spherical(&sites, &mut faces, max_lawson_flips)?;
        let primal = TriMesh::new(sites, faces)?;
        Self::assemble_dual(primal, cell_levels, lawson_flip_count)
    }

    /// Insert Aperture-3 barycenter sites into selected primal faces of an existing
    /// `AmrMesh`, re-Delaunay via Lawson flips, and rebuild the exact Voronoi dual.
    pub fn refine_barycenter_faces(
        &self,
        face_indices: &[usize],
        new_level: u8,
        limits: AmrLimits,
    ) -> Result<Self, AmrError> {
        if new_level > 30 || !self.cell_levels.iter().all(|&l| l <= 30) {
            return Err(AmrError::InvalidParameter(
                "cell level exceeds schema maximum 30",
            ));
        }
        let mut sites = self.primal.vertices().to_vec();
        let mut faces = self.primal.faces().to_vec();
        let mut cell_levels = self.cell_levels.clone();
        insert_barycenters_1_to_3(
            &mut sites,
            &mut faces,
            &mut cell_levels,
            face_indices,
            new_level,
            limits,
        )?;
        Self::from_primal_with_lawson(sites, faces, cell_levels, limits.max_lawson_flips)
    }

    fn assemble_dual(
        primal: TriMesh,
        cell_levels: Vec<u8>,
        lawson_flip_count: usize,
    ) -> Result<Self, AmrError> {
        let verts = primal.vertices();
        let faces = primal.faces();
        let face_nbrs = primal.neighbors();
        let n_cells = verts.len();
        let n_faces = faces.len();

        // 1. Compute cancellation-free tangent-frame spherical circumcenters.
        let mut circumcenters = Vec::with_capacity(n_faces);
        for f in faces {
            let pts = f.map(|id| verts[id as usize]);
            circumcenters.push(circumcenter(pts)?);
        }

        // 2. Certify strict spherical Delaunay empty-circumcap margin on every edge.
        let mut min_delaunay_margin = f64::INFINITY;
        for (fi, f) in faces.iter().enumerate() {
            let c = circumcenters[fi];
            let r2 = (c - verts[f[0] as usize]).length_squared();
            for axis in 0..3 {
                let gi = face_nbrs[fi][axis].ok_or(AmrError::NotDelaunay)? as usize;
                let a = f[(axis + 1) % 3];
                let b = f[(axis + 2) % 3];
                let opp = *faces[gi]
                    .iter()
                    .find(|&&v| v != a && v != b)
                    .ok_or(AmrError::NotDelaunay)?;
                let other2 = (c - verts[opp as usize]).length_squared();
                if other2 - r2 <= DELAUNAY_MARGIN_EPSILON_FACTOR * f64::EPSILON * (other2 + r2) {
                    return Err(AmrError::NotDelaunay);
                }
                let margin = (other2 - r2) / (other2 + r2);
                if !margin.is_finite() {
                    return Err(AmrError::NotDelaunay);
                }
                min_delaunay_margin = min_delaunay_margin.min(margin);
            }
        }

        // 3. Map each vertex to one incident primal face to seed CCW fan traversal.
        let mut start_face = vec![u32::MAX; n_cells];
        for (fi, f) in faces.iter().enumerate() {
            let fi_u32 = u32::try_from(fi).map_err(|_| AmrError::ResourceLimit)?;
            for &v in f {
                if start_face[v as usize] == u32::MAX {
                    start_face[v as usize] = fi_u32;
                }
            }
        }

        // 4. Walk CCW fans to build convex Voronoi polygons, areas, and CSR flux tables.
        let mut polygons = Vec::with_capacity(n_cells);
        let mut areas = Vec::with_capacity(n_cells);
        let mut offsets = Vec::with_capacity(n_cells + 1);
        offsets.push(0u32);
        let mut neighbors = Vec::with_capacity(n_cells * 6);
        let mut degrees = Vec::with_capacity(n_cells);
        let mut edge_distances = Vec::with_capacity(n_cells * 6);
        let mut dual_lengths = Vec::with_capacity(n_cells * 6);
        let mut conductances = Vec::with_capacity(n_cells * 6);
        let mut edge_cache: BTreeMap<(u32, u32), EdgeGeom> = BTreeMap::new();
        let mut max_orthogonality_error = 0.0_f64;
        let mut max_stable_unit_step = f64::INFINITY;

        for i in 0..n_cells {
            let vi = u32::try_from(i).map_err(|_| AmrError::ResourceLimit)?;
            let f_start = start_face[i] as usize;
            let mut f_cur = f_start;
            let mut ring = Vec::with_capacity(8);
            let mut nbr_ring = Vec::with_capacity(8);

            loop {
                let f = faces[f_cur];
                let pos = f
                    .iter()
                    .position(|&x| x == vi)
                    .ok_or(AmrError::NotDelaunay)?;
                let next_v = f[(pos + 2) % 3];
                ring.push(circumcenters[f_cur]);
                nbr_ring.push(next_v);
                // Edge (vi, next_v) is opposite local vertex (pos + 1) % 3.
                f_cur = face_nbrs[f_cur][(pos + 1) % 3].ok_or(AmrError::NotDelaunay)? as usize;
                if f_cur == f_start {
                    break;
                }
                if ring.len() > MAX_VALENCE {
                    return Err(AmrError::InvalidValence(ring.len()));
                }
            }

            let deg = ring.len();
            if !(MIN_VALENCE..=MAX_VALENCE).contains(&deg) {
                return Err(AmrError::InvalidValence(deg));
            }
            let xi = verts[i];
            let mut area = 0.0;
            for k in 0..deg {
                let tri_area = signed_triangle_area([xi, ring[k], ring[(k + 1) % deg]]);
                if !tri_area.is_finite() || tri_area <= 0.0 {
                    return Err(AmrError::DegenerateDualEdge);
                }
                area += tri_area;
            }
            if !area.is_finite() || area <= 0.0 {
                return Err(AmrError::DegenerateDualEdge);
            }
            areas.push(area);
            degrees.push(deg as u8);

            let mut row_cond_sum = 0.0;
            for k in 0..deg {
                let vj = nbr_ring[k];
                let p0 = ring[k];
                let p1 = ring[(k + 1) % deg];
                let key = (vi.min(vj), vi.max(vj));
                let geom = match edge_cache.get(&key) {
                    Some(&g) => g,
                    None => {
                        let g = compute_edge_geom(
                            verts[key.0 as usize],
                            verts[key.1 as usize],
                            p0,
                            p1,
                        )?;
                        edge_cache.insert(key, g);
                        g
                    }
                };
                // Orthogonality check: (x_j - x_i) . (p1 - p0) == 0 on spherical bisector.
                let primal_vec = verts[vj as usize] - xi;
                let dual_vec = p1 - p0;
                let orth =
                    primal_vec.dot(dual_vec).abs() / (primal_vec.length() * dual_vec.length());
                max_orthogonality_error = max_orthogonality_error.max(orth);

                neighbors.push(vj);
                edge_distances.push(geom.distance);
                dual_lengths.push(geom.dual_length);
                conductances.push(geom.conductance);
                row_cond_sum += geom.conductance;
            }
            let stable = area / row_cond_sum;
            if !stable.is_finite() || stable <= 0.0 {
                return Err(AmrError::DegenerateDualEdge);
            }
            max_stable_unit_step = max_stable_unit_step.min(stable);
            offsets.push(u32::try_from(neighbors.len()).map_err(|_| AmrError::ResourceLimit)?);
            polygons.push(ring);
        }

        // Kahan-compensated spherical area closure check.
        let (mut total_area, mut comp) = (0.0_f64, 0.0_f64);
        for &a in &areas {
            let y = a - comp;
            let t = total_area + y;
            comp = (t - total_area) - y;
            total_area = t;
        }
        let area_closure_error = (total_area - 4.0 * std::f64::consts::PI).abs();
        if !area_closure_error.is_finite() || area_closure_error > AREA_CLOSURE_TOLERANCE {
            return Err(AmrError::AreaClosure);
        }

        let undirected_edges = edge_cache
            .into_iter()
            .map(|((u, v), g)| (u, v, g.conductance))
            .collect();

        Ok(Self {
            primal,
            circumcenters,
            polygons,
            areas,
            offsets,
            neighbors,
            degrees,
            edge_distances,
            dual_lengths,
            conductances,
            undirected_edges,
            cell_levels,
            max_stable_unit_step,
            lawson_flip_count,
            min_delaunay_margin,
            area_closure_error,
            max_orthogonality_error,
        })
    }

    pub fn primal_mesh(&self) -> &TriMesh {
        &self.primal
    }
    pub fn sites(&self) -> &[Vec3] {
        self.primal.vertices()
    }
    pub fn circumcenters(&self) -> &[Vec3] {
        &self.circumcenters
    }
    pub fn polygons(&self) -> &[Vec<Vec3>] {
        &self.polygons
    }
    pub fn areas(&self) -> &[f64] {
        &self.areas
    }
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }
    pub fn neighbors(&self) -> &[u32] {
        &self.neighbors
    }
    pub fn degrees(&self) -> &[u8] {
        &self.degrees
    }
    pub fn edge_distances(&self) -> &[f64] {
        &self.edge_distances
    }
    pub fn dual_lengths(&self) -> &[f64] {
        &self.dual_lengths
    }
    pub fn conductances(&self) -> &[f64] {
        &self.conductances
    }
    pub fn cell_levels(&self) -> &[u8] {
        &self.cell_levels
    }
    pub fn max_stable_unit_step(&self) -> f64 {
        self.max_stable_unit_step
    }
    pub fn lawson_flip_count(&self) -> usize {
        self.lawson_flip_count
    }
    pub fn min_delaunay_margin(&self) -> f64 {
        self.min_delaunay_margin
    }
    pub fn area_closure_error(&self) -> f64 {
        self.area_closure_error
    }
    pub fn max_orthogonality_error(&self) -> f64 {
        self.max_orthogonality_error
    }
    pub fn cell_count(&self) -> usize {
        self.areas.len()
    }
    pub fn undirected_edge_count(&self) -> usize {
        self.undirected_edges.len()
    }

    /// Evaluate the exact unit-sphere two-point finite-volume Laplacian
    /// `(L u)_i = (1 / A_i) * sum_{j in N(i)} c_ij * (u_j - u_i)`.
    pub fn laplacian(&self, u: &[f64]) -> Result<Vec<f64>, AmrError> {
        if u.len() != self.areas.len() {
            return Err(AmrError::InvalidParameter(
                "field length must match AMR cell count",
            ));
        }
        if u.iter().any(|x| !x.is_finite()) {
            return Err(AmrError::InvalidParameter("field values must be finite"));
        }
        let n = self.areas.len();
        let mut out = vec![0.0; n];
        for i in 0..n {
            let start = self.offsets[i] as usize;
            let end = self.offsets[i + 1] as usize;
            let ui = u[i];
            let mut flux_sum = 0.0;
            for k in start..end {
                flux_sum += self.conductances[k] * (u[self.neighbors[k] as usize] - ui);
            }
            out[i] = flux_sum / self.areas[i];
        }
        Ok(out)
    }

    /// Advance one explicit CFL-bounded diffusion step `u^{n+1} = u^n + dt * L u^n`
    /// using bit-exact antisymmetric undirected edge flux accumulation.
    pub fn diffuse_step(&self, u: &[f64], dt: f64) -> Result<Vec<f64>, AmrError> {
        if u.len() != self.areas.len() {
            return Err(AmrError::InvalidParameter(
                "field length must match AMR cell count",
            ));
        }
        if u.iter().any(|x| !x.is_finite()) {
            return Err(AmrError::InvalidParameter("field values must be finite"));
        }
        if !dt.is_finite() || dt < 0.0 || dt > self.max_stable_unit_step {
            return Err(AmrError::InvalidParameter(
                "dt must lie in [0, max_stable_unit_step]",
            ));
        }
        if dt == 0.0 {
            return Ok(u.to_vec());
        }
        let n = self.areas.len();
        let mut delta_mass = vec![0.0; n];
        for &(eu, ev, c_e) in &self.undirected_edges {
            let dm = dt * c_e * (u[ev as usize] - u[eu as usize]);
            delta_mass[eu as usize] += dm;
            delta_mass[ev as usize] -= dm;
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(u[i] + delta_mass[i] / self.areas[i]);
        }
        Ok(out)
    }

    /// Compute smoothed dyadic CFL tiers (`0` = coarsest, `K` = finest) with
    /// neighbor smoothness `|tier[i] - tier[j]| <= 1` across every edge.
    pub fn lts_tiers(&self) -> Vec<u8> {
        let n = self.areas.len();
        let mut tau = Vec::with_capacity(n);
        let mut tau_min = f64::INFINITY;
        let mut tau_max = 0.0_f64;
        for i in 0..n {
            let start = self.offsets[i] as usize;
            let end = self.offsets[i + 1] as usize;
            let row_sum: f64 = self.conductances[start..end].iter().sum();
            let t = self.areas[i] / row_sum;
            tau_min = tau_min.min(t);
            tau_max = tau_max.max(t);
            tau.push(t);
        }
        let ratio = (tau_max / tau_min).max(1.0);
        let max_tier = (ratio.log2().floor() as u32).min(12) as u8;
        let dt_coarse = tau_min * f64::from(1u32 << max_tier);

        let mut tiers = vec![0u8; n];
        for i in 0..n {
            let mut k = 0u8;
            while k < max_tier && (dt_coarse / f64::from(1u32 << k)) > tau[i] {
                k += 1;
            }
            tiers[i] = k;
        }

        // Enforce 1-tier smoothness across every undirected edge for stability.
        for _ in 0..=max_tier {
            let mut changed = false;
            for &(eu, ev, _) in &self.undirected_edges {
                let (u, v) = (eu as usize, ev as usize);
                if tiers[u] > tiers[v] + 1 {
                    tiers[v] = tiers[u] - 1;
                    changed = true;
                } else if tiers[v] > tiers[u] + 1 {
                    tiers[u] = tiers[v] - 1;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        tiers
    }

    /// Advance diffusion by `macro_dt` using strictly mass-conserving edge-tiered
    /// Local Time Stepping (LTS). Every edge fires at `max(tier[u], tier[v])` with
    /// exact antisymmetric mass exchange `+/- dt_k * c_e * (u_v - u_u)`.
    pub fn lts_diffuse_step(
        &self,
        u: &[f64],
        macro_dt: f64,
        cfl_safety: f64,
    ) -> Result<Vec<f64>, AmrError> {
        if u.len() != self.areas.len() {
            return Err(AmrError::InvalidParameter(
                "field length must match AMR cell count",
            ));
        }
        if u.iter().any(|x| !x.is_finite()) {
            return Err(AmrError::InvalidParameter("field values must be finite"));
        }
        if !macro_dt.is_finite() || macro_dt < 0.0 {
            return Err(AmrError::InvalidParameter(
                "macro_dt must be finite and nonnegative",
            ));
        }
        if !cfl_safety.is_finite() || cfl_safety <= 0.0 || cfl_safety > 1.0 {
            return Err(AmrError::InvalidParameter("cfl_safety must lie in (0, 1]"));
        }
        if macro_dt == 0.0 {
            return Ok(u.to_vec());
        }

        let n = self.areas.len();
        let tiers = self.lts_tiers();
        let max_tier = tiers.iter().copied().max().unwrap_or(0);

        // Compute required macro sub-steps so every cell obeys its local CFL limit.
        let mut required_macro = 1.0_f64;
        for (i, &tier) in tiers.iter().enumerate() {
            let start = self.offsets[i] as usize;
            let end = self.offsets[i + 1] as usize;
            let row_sum: f64 = self.conductances[start..end].iter().sum();
            let tau_i = self.areas[i] / row_sum;
            let cell_dt = macro_dt / f64::from(1u32 << tier);
            let ratio = cell_dt / (cfl_safety * tau_i);
            if !ratio.is_finite() {
                return Err(AmrError::ResourceLimit);
            }
            required_macro = required_macro.max(ratio);
        }
        let n_sub = 1usize << max_tier;
        if !required_macro.is_finite() || required_macro > (MAX_LTS_SUBSTEPS as f64) {
            return Err(AmrError::ResourceLimit);
        }
        let n_macro = required_macro.ceil() as usize;
        if n_macro == 0 || n_macro.saturating_mul(n_sub) > MAX_LTS_SUBSTEPS {
            return Err(AmrError::ResourceLimit);
        }
        let dt_macro = macro_dt / (n_macro as f64);

        let n_tiers = usize::from(max_tier) + 1;
        let mut edges_by_tier: Vec<Vec<(u32, u32, f64)>> = vec![Vec::new(); n_tiers];
        let mut active_cells_by_tier: Vec<Vec<usize>> = vec![Vec::new(); n_tiers];
        for &(eu, ev, c_e) in &self.undirected_edges {
            let et = usize::from(tiers[eu as usize].max(tiers[ev as usize]));
            edges_by_tier[et].push((eu, ev, c_e));
            active_cells_by_tier[et].push(eu as usize);
            active_cells_by_tier[et].push(ev as usize);
        }
        for cells in &mut active_cells_by_tier {
            cells.sort_unstable();
            cells.dedup();
        }

        let mut state = u.to_vec();
        let mut delta_mass = vec![0.0; n];

        for _ in 0..n_macro {
            for s in 0..n_sub {
                for (tier, edges) in edges_by_tier.iter().enumerate() {
                    if edges.is_empty() {
                        continue;
                    }
                    let stride = 1usize << (usize::from(max_tier) - tier);
                    if (s & (stride - 1)) != 0 {
                        continue;
                    }
                    let dt_k = dt_macro / (1u32 << tier) as f64;
                    for &(eu, ev, c_e) in edges {
                        let dm = dt_k * c_e * (state[ev as usize] - state[eu as usize]);
                        delta_mass[eu as usize] += dm;
                        delta_mass[ev as usize] -= dm;
                    }
                }
                for (tier, cells) in active_cells_by_tier.iter().enumerate() {
                    if cells.is_empty() {
                        continue;
                    }
                    let stride = 1usize << (usize::from(max_tier) - tier);
                    if (s & (stride - 1)) != 0 {
                        continue;
                    }
                    for &cell in cells {
                        let dm = delta_mass[cell];
                        if dm != 0.0 {
                            state[cell] += dm / self.areas[cell];
                            delta_mass[cell] = 0.0;
                        }
                    }
                }
            }
        }
        Ok(state)
    }

    /// Export the validated AMR geometry under schema `"catalan-amr-finite-volume-v1"`.
    pub fn to_json_document(&self, radius_meters: f64) -> Result<Value, AmrError> {
        if !radius_meters.is_finite()
            || radius_meters <= 0.0
            || !(radius_meters * radius_meters).is_finite()
        {
            return Err(AmrError::InvalidParameter(
                "radius_meters must be finite, positive, and square-finite",
            ));
        }
        let sites: Vec<[f64; 3]> = self.sites().iter().map(|p| p.to_array()).collect();
        let tiers = self.lts_tiers();
        Ok(json!({
            "schema": AMR_SCHEMA,
            "sites": sites,
            "cellLevels": self.cell_levels,
            "areas": self.areas,
            "offsets": self.offsets,
            "neighbors": self.neighbors,
            "degrees": self.degrees,
            "edgeDistances": self.edge_distances,
            "dualLengths": self.dual_lengths,
            "conductances": self.conductances,
            "radiusMeters": radius_meters,
            "maxStableUnitStep": self.max_stable_unit_step,
            "ltsTiers": tiers,
            "lawsonFlips": self.lawson_flip_count,
            "minDelaunayMargin": self.min_delaunay_margin,
            "areaClosureError": self.area_closure_error,
            "maxOrthogonalityError": self.max_orthogonality_error,
            "units": {
                "areas": "steradians",
                "edgeDistances": "radians",
                "dualLengths": "radians",
                "conductances": "dimensionless"
            }
        }))
    }
}

fn normalize_unit_axis(v: Vec3, msg: &'static str) -> Result<Vec3, AmrError> {
    if !v.is_finite() {
        return Err(AmrError::InvalidParameter(msg));
    }
    let len_sq = v.length_squared();
    if !len_sq.is_finite() || len_sq <= 1e-24 {
        return Err(AmrError::InvalidParameter(msg));
    }
    let unit = v / len_sq.sqrt();
    if !unit.is_finite() || (unit.length() - 1.0).abs() > 1e-12 {
        return Err(AmrError::InvalidParameter(msg));
    }
    Ok(unit)
}

fn compute_edge_geom(
    site_a: Vec3,
    site_b: Vec3,
    dual_p0: Vec3,
    dual_p1: Vec3,
) -> Result<EdgeGeom, AmrError> {
    let distance = metric_angle(site_a, site_b);
    let tolerance = VERTEX_ABSOLUTE_TOLERANCE + VERTEX_RELATIVE_TOLERANCE * distance;
    if !distance.is_finite()
        || distance <= RESOLUTION_MARGIN * tolerance
        || distance >= std::f64::consts::PI
    {
        return Err(AmrError::DegenerateDualEdge);
    }
    let dual_length = metric_angle(dual_p0, dual_p1);
    let conductance = dual_length / distance;
    if (dual_p1 - dual_p0).length() <= RESOLUTION_MARGIN * tolerance
        || !dual_length.is_finite()
        || dual_length <= 0.0
        || dual_length >= std::f64::consts::PI
        || !conductance.is_finite()
        || conductance <= 0.0
    {
        return Err(AmrError::DegenerateDualEdge);
    }
    Ok(EdgeGeom {
        distance,
        dual_length,
        conductance,
    })
}

fn active_faces_at_level(
    grid: &HexA3,
    coarse_level: u8,
    offset: usize,
    red_faces: &[BTreeSet<u64>],
) -> Result<Vec<u64>, AmrError> {
    if offset == 0 {
        let nf = grid.face_count(coarse_level)?;
        Ok((0..nf).collect())
    } else {
        let parents = &red_faces[offset - 1];
        let mut out = Vec::with_capacity(parents.len().saturating_mul(4));
        for &pf in parents {
            let base = pf.checked_mul(4).ok_or(AmrError::ResourceLimit)?;
            out.extend(base..base + 4);
        }
        Ok(out)
    }
}

fn vertex_face_fan(
    grid: &HexA3,
    level: u8,
    start_face: u64,
    vertex: u64,
) -> Result<Vec<u64>, AmrError> {
    let mut fan = Vec::with_capacity(6);
    let mut cur = start_face;
    loop {
        fan.push(cur);
        let verts = grid.face_vertices(level, cur)?;
        let pos = verts
            .iter()
            .position(|&v| v == vertex)
            .ok_or(AmrError::NotDelaunay)?;
        let (next, _) = grid.face_neighbor(level, cur, (pos + 1) % 3)?;
        if next == start_face {
            break;
        }
        cur = next;
        if fan.len() > MAX_VALENCE {
            return Err(AmrError::InvalidValence(fan.len()));
        }
    }
    Ok(fan)
}

fn orient_faces_outward(sites: &[Vec3], faces: &mut [[u32; 3]]) {
    for f in faces {
        let a = sites[f[0] as usize];
        let b = sites[f[1] as usize];
        let c = sites[f[2] as usize];
        if a.dot((b - a).cross(c - a)) < 0.0 {
            f.swap(1, 2);
        }
    }
}

fn insert_barycenters_1_to_3(
    sites: &mut Vec<Vec3>,
    faces: &mut Vec<[u32; 3]>,
    cell_levels: &mut Vec<u8>,
    target_faces: &[usize],
    new_level: u8,
    limits: AmrLimits,
) -> Result<(), AmrError> {
    let mut unique: BTreeSet<usize> = BTreeSet::new();
    for &fi in target_faces {
        if fi >= faces.len() {
            return Err(AmrError::InvalidParameter(
                "barycenter target face index out of bounds",
            ));
        }
        unique.insert(fi);
    }
    if sites.len().saturating_add(unique.len()) > limits.max_sites
        || faces.len().saturating_add(unique.len().saturating_mul(2)) > limits.max_faces
    {
        return Err(AmrError::ResourceLimit);
    }
    for fi in unique {
        let [a, b, c] = faces[fi];
        let sum = sites[a as usize] + sites[b as usize] + sites[c as usize];
        let mid = normalize_unit_axis(sum, "degenerate barycenter face")?;
        let m = u32::try_from(sites.len()).map_err(|_| AmrError::ResourceLimit)?;
        sites.push(mid);
        cell_levels.push(new_level);
        faces[fi] = [a, b, m];
        faces.push([b, c, m]);
        faces.push([c, a, m]);
    }
    Ok(())
}

/// Restore strict spherical Delaunay convexity via local Lawson edge flips on a closed
/// oriented triangulation of `S^2`, using tangent-frame circumcenters and strict
/// post-flip margin improvement to prevent floating-point flip cycles at deep levels.
fn lawson_flip_spherical(
    sites: &[Vec3],
    faces: &mut [[u32; 3]],
    max_flips: usize,
) -> Result<usize, AmrError> {
    let mut dir_edge: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for (fi, &[a, b, c]) in faces.iter().enumerate() {
        if dir_edge.insert((a, b), fi).is_some()
            || dir_edge.insert((b, c), fi).is_some()
            || dir_edge.insert((c, a), fi).is_some()
        {
            return Err(AmrError::NotDelaunay);
        }
    }

    let mut queue: VecDeque<(u32, u32)> = VecDeque::new();
    let mut in_queue: BTreeSet<(u32, u32)> = BTreeSet::new();
    for &(u, v) in dir_edge.keys() {
        if u < v {
            queue.push_back((u, v));
            in_queue.insert((u, v));
        }
    }

    let mut flip_count = 0usize;
    while let Some((u, v)) = queue.pop_front() {
        in_queue.remove(&(u, v));
        let (Some(&f1), Some(&f2)) = (dir_edge.get(&(u, v)), dir_edge.get(&(v, u))) else {
            continue;
        };
        let c = opposite_vertex(faces[f1], u, v)?;
        let d = opposite_vertex(faces[f2], v, u)?;
        if c == d || dir_edge.contains_key(&(c, d)) || dir_edge.contains_key(&(d, c)) {
            continue;
        }

        let (pu, pv, pc, pd) = (
            sites[u as usize],
            sites[v as usize],
            sites[c as usize],
            sites[d as usize],
        );

        let (Ok(c1), Ok(c2)) = (circumcenter([pu, pv, pc]), circumcenter([pv, pu, pd])) else {
            continue;
        };
        let r1_2 = (c1 - pu).length_squared();
        let other1_2 = (c1 - pd).length_squared();
        let denom1 = r1_2 + other1_2;
        let r2_2 = (c2 - pv).length_squared();
        let other2_2 = (c2 - pc).length_squared();
        let denom2 = r2_2 + other2_2;
        if !denom1.is_finite() || denom1 <= 0.0 || !denom2.is_finite() || denom2 <= 0.0 {
            continue;
        }
        let need_flip = (r1_2 - other1_2 > LAWSON_MARGIN_EPSILON_FACTOR * f64::EPSILON * denom1)
            || (r2_2 - other2_2 > LAWSON_MARGIN_EPSILON_FACTOR * f64::EPSILON * denom2);
        if !need_flip {
            continue;
        }
        let old_worst_margin = ((other1_2 - r1_2) / denom1).min((other2_2 - r2_2) / denom2);

        // Guard strict outward convexity of the two post-flip triangles (u, d, c) and (v, c, d).
        let n1 = (pd - pu).cross(pc - pu);
        let n2 = (pc - pv).cross(pd - pv);
        if n1.dot(pu) <= 1e-14 * n1.length() || n2.dot(pv) <= 1e-14 * n2.length() {
            continue;
        }

        // Verify the post-flip pair strictly improves the worst empty-circumcap margin.
        let (Ok(c1_new), Ok(c2_new)) = (circumcenter([pu, pd, pc]), circumcenter([pv, pc, pd]))
        else {
            continue;
        };
        let r1_new = (c1_new - pu).length_squared();
        let other1_new = (c1_new - pv).length_squared();
        let denom1_new = r1_new + other1_new;
        let r2_new = (c2_new - pv).length_squared();
        let other2_new = (c2_new - pu).length_squared();
        let denom2_new = r2_new + other2_new;
        if !denom1_new.is_finite()
            || denom1_new <= 0.0
            || !denom2_new.is_finite()
            || denom2_new <= 0.0
        {
            continue;
        }
        let new_worst_margin =
            ((other1_new - r1_new) / denom1_new).min((other2_new - r2_new) / denom2_new);
        if !new_worst_margin.is_finite()
            || new_worst_margin <= old_worst_margin
            || new_worst_margin <= 0.0
        {
            continue;
        }

        if flip_count >= max_flips {
            return Err(AmrError::ResourceLimit);
        }
        for edge in [(u, v), (v, c), (c, u), (v, u), (u, d), (d, v)] {
            dir_edge.remove(&edge);
        }
        faces[f1] = [u, d, c];
        faces[f2] = [v, c, d];
        for (fi_new, [a0, b0, c0]) in [(f1, faces[f1]), (f2, faces[f2])] {
            dir_edge.insert((a0, b0), fi_new);
            dir_edge.insert((b0, c0), fi_new);
            dir_edge.insert((c0, a0), fi_new);
        }
        flip_count += 1;

        for (e0, e1) in [(u, d), (d, v), (v, c), (c, u)] {
            let key = (e0.min(e1), e0.max(e1));
            if in_queue.insert(key) {
                queue.push_back(key);
            }
        }
    }
    Ok(flip_count)
}

fn opposite_vertex(face: [u32; 3], u: u32, v: u32) -> Result<u32, AmrError> {
    face.into_iter()
        .find(|&x| x != u && x != v)
        .ok_or(AmrError::NotDelaunay)
}
