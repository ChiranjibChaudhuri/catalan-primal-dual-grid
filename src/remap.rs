//! Universal exact spherical polygon-overlay conservative remapping across DGGSs.
//!
//! Provides:
//! - [`SphericalCellMesh`]: generic spherical convex-polygon tessellations with
//!   analytical global constructors (`from_native_grid`, `regular_lon_lat`,
//!   `cubed_sphere_s2`, `healpix_like`, and arbitrary `from_polygons`), all
//!   validated for strict positive area and $4\pi$ global closure.
//! - [`ConservativeRemapper`]: hierarchical spherical bounding-cap BVH overlap
//!   discovery ($O(N \log N)$), exact spherical polygon intersection areas via
//!   [`SphericalPolygon::intersection_area`], CSR forward (`target <- source`)
//!   and mass-adjoint (`source <- target`) operators, 1st-order conservative
//!   remapping, and 2nd-order Barth-Jespersen slope-limited conservative
//!   remapping using exact overlap-polygon centroids.

use crate::{
    Vec3,
    geographic::Surface,
    hex_a3::HexError,
    native::{NativeError, NativeGrid},
    spherical::{PolygonError, SphericalPolygon, metric_angle, side},
};
use serde_json::{Value, json};
use std::collections::BinaryHeap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Exact surface area of the unit sphere $S^2$ in steradians.
pub const SPHERE_AREA: f64 = 4.0 * PI;

/// Relative overlap cutoff below which touching-edge roundoff is ignored.
pub const OVERLAP_RELATIVE_THRESHOLD: f64 = 2048.0 * f64::EPSILON;

/// Maximum permitted relative area closure discrepancy for global meshes and
/// conservative overlap rows/columns.
pub const AREA_CLOSURE_TOLERANCE: f64 = 1e-9;

const BVH_LEAF_SIZE: usize = 8;
const MAX_SOURCE_NEIGHBORS: usize = 64;

/// Typed errors for spherical tessellation construction and conservative remapping.
#[derive(Debug, thiserror::Error)]
pub enum RemapError {
    #[error("spherical cell mesh is empty")]
    EmptyMesh,
    #[error("invalid, degenerate, or non-positive-area spherical polygon")]
    InvalidPolygon,
    #[error("spherical area closure tolerance exceeded")]
    AreaClosure,
    #[error("field length or metadata dimension mismatch")]
    DimensionMismatch,
    #[error("invalid parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("requested remapping exceeds configured resource limit")]
    ResourceLimit,
    #[error(transparent)]
    Native(#[from] NativeError),
    #[error(transparent)]
    Polygon(#[from] PolygonError),
    #[error(transparent)]
    Hex(#[from] HexError),
}

/// Generic spherical convex-polygon tessellation on the unit sphere $S^2$.
///
/// Global meshes are validated to have strictly positive finite polygon areas
/// summing to $4\pi$ steradians within [`AREA_CLOSURE_TOLERANCE`], and store
/// spherical bounding-cap cosines (`cap_cosines[i] = min_v (v . centers[i])`)
/// alongside cancellation-free angular cap radii (`cap_radii[i]`) for exact
/// conservative BVH pruning at all length scales.
#[derive(Clone, Debug)]
pub struct SphericalCellMesh {
    pub name: String,
    pub polygons: Vec<SphericalPolygon>,
    pub centers: Vec<Vec3>,
    pub areas: Vec<f64>,
    pub ids: Vec<u128>,
    pub cap_cosines: Vec<f64>,
    pub cap_radii: Vec<f64>,
}

impl SphericalCellMesh {
    /// Number of cells in the mesh.
    pub fn len(&self) -> usize {
        self.polygons.len()
    }

    /// Returns `true` if the mesh has zero cells.
    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty()
    }

    /// Compensated sum of all cell areas in steradians.
    pub fn total_area(&self) -> f64 {
        kahan_sum(&self.areas)
    }

    /// Cancellation-free angular bounding-cap radius (radians) of cell `idx`
    /// around `self.centers[idx]`.
    pub fn cap_radius(&self, idx: usize) -> f64 {
        self.cap_radii[idx]
    }

    fn build_checked(
        name: String,
        polygons: Vec<SphericalPolygon>,
        ids: Option<Vec<u128>>,
        require_global_closure: bool,
    ) -> Result<Self, RemapError> {
        if polygons.is_empty() {
            return Err(RemapError::EmptyMesh);
        }
        let n = polygons.len();
        let ids = match ids {
            Some(ids) => {
                if ids.len() != n {
                    return Err(RemapError::DimensionMismatch);
                }
                ids
            }
            None => (0..n as u128).collect(),
        };

        let mut centers = Vec::with_capacity(n);
        let mut areas = Vec::with_capacity(n);
        let mut cap_cosines = Vec::with_capacity(n);
        let mut cap_radii = Vec::with_capacity(n);

        for poly in &polygons {
            let area = poly.area();
            if !area.is_finite() || area <= 0.0 {
                return Err(RemapError::InvalidPolygon);
            }
            // Prefer the exact spherical area centroid whenever every vertex
            // stays strictly inside its open hemisphere; fall back to vertex
            // mean center (guaranteed strictly hemispherical by SphericalPolygon::new).
            let mut center = match poly.area_centroid() {
                Ok(c) if poly.vertices().iter().all(|&v| v.dot(c) > 1e-6) => c,
                _ => poly.center(),
            };
            let mut cap_cos = poly
                .vertices()
                .iter()
                .map(|&v| v.dot(center))
                .fold(1.0_f64, f64::min)
                .clamp(-1.0, 1.0);
            if !cap_cos.is_finite() || cap_cos <= 0.0 {
                center = poly.center();
                cap_cos = poly
                    .vertices()
                    .iter()
                    .map(|&v| v.dot(center))
                    .fold(1.0_f64, f64::min)
                    .clamp(-1.0, 1.0);
                if !cap_cos.is_finite() || cap_cos <= 0.0 {
                    return Err(RemapError::InvalidPolygon);
                }
            }
            let cap_radius = (poly
                .vertices()
                .iter()
                .map(|&v| metric_angle(v, center))
                .fold(0.0_f64, f64::max)
                + 64.0 * f64::EPSILON)
                .min(PI);
            if !cap_radius.is_finite() || cap_radius <= 0.0 {
                return Err(RemapError::InvalidPolygon);
            }
            centers.push(center);
            areas.push(area);
            cap_cosines.push(cap_cos);
            cap_radii.push(cap_radius);
        }

        if require_global_closure {
            let total = kahan_sum(&areas);
            if !total.is_finite() || (total - SPHERE_AREA).abs() > AREA_CLOSURE_TOLERANCE {
                return Err(RemapError::AreaClosure);
            }
        }

        Ok(Self {
            name,
            polygons,
            centers,
            areas,
            ids,
            cap_cosines,
            cap_radii,
        })
    }

    /// Construct a validated global spherical cell mesh from any [`NativeGrid`]
    /// family (Catalan A3/A4/A7/A13 hex dual or triangular MBD) at `level`.
    pub fn from_native_grid(grid: &NativeGrid, level: u8) -> Result<Self, RemapError> {
        let count_u128 = grid.count_zones(level)?;
        if count_u128 == 0 {
            return Err(RemapError::EmptyMesh);
        }
        if count_u128 > grid.limits().max_zones as u128 {
            return Err(RemapError::ResourceLimit);
        }
        let count = usize::try_from(count_u128).map_err(|_| RemapError::ResourceLimit)?;
        let mut query = grid.query();
        let mut polygons = Vec::with_capacity(count);
        let mut ids = Vec::with_capacity(count);
        for rank in 0..count_u128 {
            let zone = grid.zone_at_rank(level, rank)?;
            polygons.push(query.polygon(zone)?);
            ids.push(rank);
        }
        let name = format!("native-{:?}-L{level}", grid.family());
        Self::build_checked(name, polygons, Some(ids), true)
    }

    /// Construct a global regular longitude-latitude spherical mesh whose rows
    /// are equal steps of latitude **on the unit sphere**.
    ///
    /// - Longitude spans $[-\pi, \pi)$ in `n_lon >= 3` equal sectors.
    /// - Latitude spans $[-\pi/2, \pi/2]$ in `n_lat >= 2` equal bands of
    ///   spherical latitude. On the WGS84 authalic surface used by the Catalan
    ///   grids and by [`crate::geographic::Surface::Wgs84Authalic`] lookups, that
    ///   is **authalic** latitude, not geodetic latitude: row edges sit up to
    ///   about 0.13 degrees (near 45 degrees) from the geodetic latitudes of a
    ///   regular geodetic (for example ERA5) grid. For data on a regular geodetic
    ///   grid use [`Self::regular_lon_lat_geodetic`].
    /// - Polar rows (`j = 0` at $-90^\circ$ and `j = n_lat - 1` at $+90^\circ$)
    ///   are emitted as non-degenerate 3-vertex spherical triangles sharing the
    ///   exact pole vector; interior rows are 4-vertex minor-arc quads.
    /// - Cell ordering is row-major `(j * n_lon + i)` from south to north and
    ///   west to east, tiling $S^2$ watertightly with exact $4\pi$ area closure.
    pub fn regular_lon_lat(n_lon: usize, n_lat: usize) -> Result<Self, RemapError> {
        Self::lon_lat_rows(n_lon, n_lat, "regular-lon-lat", |j| {
            let lat = -FRAC_PI_2 + PI * (j as f64) / (n_lat as f64);
            Ok((lat.cos(), lat.sin()))
        })
    }

    /// Construct a global regular longitude-latitude spherical mesh whose rows
    /// are equal steps of **geodetic** (WGS84) latitude.
    ///
    /// Row `j` spans geodetic latitudes $-90^\circ + 180^\circ j / n_{lat}$ to
    /// $-90^\circ + 180^\circ (j + 1) / n_{lat}$; each row edge is placed on the
    /// unit sphere at the corresponding authalic latitude, exactly as
    /// [`crate::geographic::Surface::Wgs84Authalic`] places a geodetic point, so
    /// a field on a regular geodetic grid (for example ERA5) lands where the
    /// geodetic lookups put the same latitude. Longitude origin ($-180^\circ$),
    /// row order (south to north), cell indexing (`j * n_lon + i`), pole
    /// triangles, parameter limits and errors are identical to
    /// [`Self::regular_lon_lat`].
    pub fn regular_lon_lat_geodetic(n_lon: usize, n_lat: usize) -> Result<Self, RemapError> {
        Self::lon_lat_rows(n_lon, n_lat, "regular-lon-lat-geodetic", |j| {
            let lat_deg = -90.0 + 180.0 * (j as f64) / (n_lat as f64);
            let p = Surface::Wgs84Authalic
                .direction(lat_deg, 0.0)
                .map_err(|_| RemapError::InvalidParameter("invalid geodetic row latitude"))?;
            Ok((p.x, p.z))
        })
    }

    /// Shared regular longitude-latitude constructor. `interior_edge(j)` returns
    /// `(cos, sin)` of the unit-sphere latitude of row edge `j` for
    /// `0 < j < n_lat`; the pole edges are fixed.
    fn lon_lat_rows(
        n_lon: usize,
        n_lat: usize,
        prefix: &str,
        interior_edge: impl Fn(usize) -> Result<(f64, f64), RemapError>,
    ) -> Result<Self, RemapError> {
        if n_lon < 3 {
            return Err(RemapError::InvalidParameter("n_lon must be at least 3"));
        }
        if n_lat < 2 {
            return Err(RemapError::InvalidParameter("n_lat must be at least 2"));
        }
        let total_cells = n_lon.checked_mul(n_lat).ok_or(RemapError::ResourceLimit)?;
        if total_cells > 2_000_000 {
            return Err(RemapError::ResourceLimit);
        }

        // Precompute exact ring unit vectors so shared seam & antimeridian vertices
        // are bit-identical across neighboring cells.
        let lon_cs: Vec<(f64, f64)> = (0..n_lon)
            .map(|i| {
                let lon = -PI + TAU * (i as f64) / (n_lon as f64);
                (lon.cos(), lon.sin())
            })
            .collect();
        let lat_cs: Vec<(f64, f64)> = (0..=n_lat)
            .map(|j| {
                if j == 0 {
                    Ok((0.0, -1.0))
                } else if j == n_lat {
                    Ok((0.0, 1.0))
                } else {
                    interior_edge(j)
                }
            })
            .collect::<Result<_, _>>()?;

        let south_pole = Vec3::new(0.0, 0.0, -1.0);
        let north_pole = Vec3::new(0.0, 0.0, 1.0);
        let pt = |i: usize, j: usize| -> Vec3 {
            let (clon, slon) = lon_cs[i % n_lon];
            let (clat, slat) = lat_cs[j];
            Vec3::new(clat * clon, clat * slon, slat).normalize()
        };

        let mut polygons = Vec::with_capacity(total_cells);
        let mut ids = Vec::with_capacity(total_cells);
        for j in 0..n_lat {
            for i in 0..n_lon {
                let i_next = (i + 1) % n_lon;
                let verts = if j == 0 {
                    vec![south_pole, pt(i_next, 1), pt(i, 1)]
                } else if j + 1 == n_lat {
                    vec![pt(i, j), pt(i_next, j), north_pole]
                } else {
                    vec![pt(i, j), pt(i_next, j), pt(i_next, j + 1), pt(i, j + 1)]
                };
                polygons.push(SphericalPolygon::new(verts)?);
                ids.push((j * n_lon + i) as u128);
            }
        }
        Self::build_checked(
            format!("{prefix}-{n_lon}x{n_lat}"),
            polygons,
            Some(ids),
            true,
        )
    }

    /// Construct a global S2-style 6-face gnomonic cubed-sphere quad tessellation
    /// with `n_per_face x n_per_face` cells per cube face (`6 * n_per_face^2` total).
    ///
    /// Uses equiangular gnomonic spacing $u(k) = \tan(\frac{\pi}{4}(2k/n - 1))$
    /// with exact symmetry $u(n - k) = -u(k)$ so all 12 cube-edge seams are
    /// watertight and cell areas sum to $4\pi$.
    pub fn cubed_sphere_s2(n_per_face: usize) -> Result<Self, RemapError> {
        if n_per_face == 0 {
            return Err(RemapError::InvalidParameter("n_per_face must be positive"));
        }
        let per_face = n_per_face
            .checked_mul(n_per_face)
            .ok_or(RemapError::ResourceLimit)?;
        let total_cells = per_face.checked_mul(6).ok_or(RemapError::ResourceLimit)?;
        if total_cells > 2_000_000 {
            return Err(RemapError::ResourceLimit);
        }

        let mut coords = vec![0.0_f64; n_per_face + 1];
        for (k, slot) in coords.iter_mut().enumerate() {
            *slot = if k == 0 {
                -1.0
            } else if k == n_per_face {
                1.0
            } else if 2 * k == n_per_face {
                0.0
            } else if 2 * k < n_per_face {
                let t = 2.0 * (k as f64) / (n_per_face as f64) - 1.0;
                (FRAC_PI_4 * t).tan()
            } else {
                let sym = n_per_face - k;
                let t = 2.0 * (sym as f64) / (n_per_face as f64) - 1.0;
                -(FRAC_PI_4 * t).tan()
            };
        }

        let face_point = |face: usize, u: f64, v: f64| -> Vec3 {
            let raw = match face {
                0 => Vec3::new(1.0, u, v),
                1 => Vec3::new(-u, 1.0, v),
                2 => Vec3::new(-1.0, -u, v),
                3 => Vec3::new(u, -1.0, v),
                4 => Vec3::new(-v, u, 1.0),
                _ => Vec3::new(v, u, -1.0),
            };
            raw.normalize()
        };

        let mut polygons = Vec::with_capacity(total_cells);
        let mut ids = Vec::with_capacity(total_cells);
        for face in 0..6 {
            for j in 0..n_per_face {
                let v0 = coords[j];
                let v1 = coords[j + 1];
                for i in 0..n_per_face {
                    let u0 = coords[i];
                    let u1 = coords[i + 1];
                    let verts = vec![
                        face_point(face, u0, v0),
                        face_point(face, u1, v0),
                        face_point(face, u1, v1),
                        face_point(face, u0, v1),
                    ];
                    polygons.push(SphericalPolygon::new(verts)?);
                    ids.push((face * per_face + j * n_per_face + i) as u128);
                }
            }
        }
        Self::build_checked(
            format!("cubed-sphere-s2-n{n_per_face}"),
            polygons,
            Some(ids),
            true,
        )
    }

    /// Construct a global HEALPix-style 12-base-face iso-latitude spherical quad
    /// tessellation with `12 * nside^2` cells summing to exact $4\pi$.
    ///
    /// Vertices are placed via the exact Górski et al. (2005) cylindrical +
    /// Collignon equal-area projection on the 12 base diamonds and connected by
    /// minor great-circle arcs.
    pub fn healpix_like(nside: usize) -> Result<Self, RemapError> {
        if nside == 0 {
            return Err(RemapError::InvalidParameter("nside must be positive"));
        }
        let per_face = nside.checked_mul(nside).ok_or(RemapError::ResourceLimit)?;
        let total_cells = per_face.checked_mul(12).ok_or(RemapError::ResourceLimit)?;
        if total_cells > 2_000_000 {
            return Err(RemapError::ResourceLimit);
        }

        let hp_vertex = |face: usize, ix: usize, iy: usize| -> Vec3 {
            let u = (ix as f64) / (nside as f64);
            let v = (iy as f64) / (nside as f64);
            let (xc, yc) = if face < 4 {
                (FRAC_PI_4 + (face as f64) * FRAC_PI_2, FRAC_PI_4)
            } else if face < 8 {
                (((face - 4) as f64) * FRAC_PI_2, 0.0)
            } else {
                (FRAC_PI_4 + ((face - 8) as f64) * FRAC_PI_2, -FRAC_PI_4)
            };
            let x = xc + FRAC_PI_4 * (u - v);
            let y = yc + FRAC_PI_4 * (u + v - 1.0);
            let ay = y.abs();
            let (z, phi) = if ay <= FRAC_PI_4 + 1e-15 {
                ((8.0 / (3.0 * PI)) * y, x)
            } else {
                let sigma = 2.0 - (4.0 / PI) * ay;
                if sigma <= 1e-15 {
                    return Vec3::new(0.0, 0.0, if y >= 0.0 { 1.0 } else { -1.0 });
                }
                let sign = if y >= 0.0 { 1.0 } else { -1.0 };
                (sign * (1.0 - sigma * sigma / 3.0), xc + (x - xc) / sigma)
            };
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = phi.rem_euclid(TAU);
            Vec3::new(r * phi.cos(), r * phi.sin(), z).normalize()
        };

        let mut polygons = Vec::with_capacity(total_cells);
        let mut ids = Vec::with_capacity(total_cells);
        for face in 0..12 {
            for iy in 0..nside {
                for ix in 0..nside {
                    let verts = vec![
                        hp_vertex(face, ix, iy),
                        hp_vertex(face, ix + 1, iy),
                        hp_vertex(face, ix + 1, iy + 1),
                        hp_vertex(face, ix, iy + 1),
                    ];
                    polygons.push(SphericalPolygon::new(verts)?);
                    ids.push((face * per_face + iy * nside + ix) as u128);
                }
            }
        }
        Self::build_checked(
            format!("healpix-like-nside{nside}"),
            polygons,
            Some(ids),
            true,
        )
    }

    /// Construct a validated global spherical cell mesh from arbitrary user
    /// polygons (e.g., H3, A5, GeoJSON polygons), checking strictly positive
    /// areas and $4\pi$ global closure within [`AREA_CLOSURE_TOLERANCE`].
    pub fn from_polygons(
        polygons: Vec<SphericalPolygon>,
        ids: Option<Vec<u128>>,
    ) -> Result<Self, RemapError> {
        Self::build_checked("custom-polygons".to_string(), polygons, ids, true)
    }

    /// Construct a validated global spherical cell mesh from the exact Voronoi
    /// dual cell polygons of a conforming strictly Delaunay [`crate::amr::AmrMesh`].
    pub fn from_amr(amr: &crate::amr::AmrMesh) -> Result<Self, RemapError> {
        let raw_polys = amr.polygons();
        if raw_polys.is_empty() {
            return Err(RemapError::EmptyMesh);
        }
        let mut polygons = Vec::with_capacity(raw_polys.len());
        for ring in raw_polys {
            polygons.push(SphericalPolygon::new(ring.clone())?);
        }
        let name = format!("amr-cells-{}", polygons.len());
        Self::build_checked(name, polygons, None, true)
    }

    /// Construct a validated global spherical cell mesh from the exact Voronoi
    /// dual cell polygons of a validated [`crate::dec::DecMesh`].
    pub fn from_dec(dec: &crate::dec::DecMesh) -> Result<Self, RemapError> {
        let n = dec.vertex_count();
        if n == 0 {
            return Err(RemapError::EmptyMesh);
        }
        let offsets = dec.vertex_edge_offsets();
        let vertex_faces = dec.vertex_faces();
        let circumcenters = dec.circumcenters();
        if offsets.len() != n + 1 {
            return Err(RemapError::DimensionMismatch);
        }
        let mut polygons = Vec::with_capacity(n);
        for i in 0..n {
            let a0 = offsets[i] as usize;
            let a1 = offsets[i + 1] as usize;
            if a1 < a0 || a1 > vertex_faces.len() {
                return Err(RemapError::InvalidPolygon);
            }
            let mut ring = Vec::with_capacity(a1 - a0);
            for &fi in &vertex_faces[a0..a1] {
                let cc = *circumcenters
                    .get(fi as usize)
                    .ok_or(RemapError::InvalidPolygon)?;
                ring.push(cc);
            }
            polygons.push(SphericalPolygon::new(ring)?);
        }
        let name = format!("dec-cells-{n}");
        Self::build_checked(name, polygons, None, true)
    }

    /// Construct a validated regional (non-global) spherical cell mesh from
    /// arbitrary user polygons without requiring $4\pi$ global closure.
    pub fn from_regional_polygons(
        polygons: Vec<SphericalPolygon>,
        ids: Option<Vec<u128>>,
    ) -> Result<Self, RemapError> {
        Self::build_checked("custom-regional-polygons".to_string(), polygons, ids, false)
    }
}

/// Internal node of the hierarchical spherical bounding-cap BVH.
#[derive(Clone, Debug)]
struct BvhNode {
    center: Vec3,
    radius: f64,
    /// Maximum angle (radians) from `center` to the cell *centers* below this
    /// node, excluding cell cap radii; bounds center-to-center distances.
    center_radius: f64,
    /// Leaf range `[start, end)` in `Bvh::indices`, or `0` for internal nodes.
    start: usize,
    end: usize,
    /// Child node indices (`0` when leaf).
    left: usize,
    right: usize,
}

impl BvhNode {
    #[inline]
    fn is_leaf(&self) -> bool {
        self.left == 0 && self.right == 0
    }
}

/// Binary spherical bounding-cap BVH splitting along the maximum-variance 3D
/// axis of cell centers.
#[derive(Clone, Debug)]
struct SphericalCapBvh {
    nodes: Vec<BvhNode>,
    indices: Vec<usize>,
}

/// Query spherical cap `(center, radius + margin)` for BVH traversal.
#[derive(Clone, Copy, Debug)]
struct CapQuery {
    center: Vec3,
    radius: f64,
    margin: f64,
}

impl SphericalCapBvh {
    fn build(centers: &[Vec3], radii: &[f64]) -> Self {
        let n = centers.len();
        let mut indices: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::with_capacity((2 * n / BVH_LEAF_SIZE).max(4));
        if n > 0 {
            Self::build_node(centers, radii, &mut indices, 0, n, &mut nodes);
        }
        Self { nodes, indices }
    }

    fn compute_cap(centers: &[Vec3], radii: &[f64], slice: &[usize]) -> (Vec3, f64, f64) {
        let mut sum = Vec3::ZERO;
        for &idx in slice {
            sum += centers[idx];
        }
        let len_sq = sum.length_squared();
        if len_sq <= 1e-24 {
            return (Vec3::Z, PI, PI);
        }
        let center = sum / len_sq.sqrt();
        let mut max_r = 0.0_f64;
        let mut max_c = 0.0_f64;
        for &idx in slice {
            let a = metric_angle(center, centers[idx]);
            let r = a + radii[idx] + 64.0 * f64::EPSILON;
            if r > max_r {
                max_r = r;
            }
            if a > max_c {
                max_c = a;
            }
        }
        (center, max_r.min(PI), max_c)
    }

    fn build_node(
        centers: &[Vec3],
        radii: &[f64],
        indices: &mut [usize],
        start: usize,
        end: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> usize {
        let node_idx = nodes.len();
        let (center, radius, center_radius) =
            Self::compute_cap(centers, radii, &indices[start..end]);
        let count = end - start;
        nodes.push(BvhNode {
            center,
            radius,
            center_radius,
            start,
            end,
            left: 0,
            right: 0,
        });
        if count <= BVH_LEAF_SIZE {
            return node_idx;
        }

        // Split along maximum-variance 3D axis of cell centers.
        let inv_n = 1.0 / (count as f64);
        let mut mean = Vec3::ZERO;
        for &idx in &indices[start..end] {
            mean += centers[idx];
        }
        mean *= inv_n;
        let mut var = Vec3::ZERO;
        for &idx in &indices[start..end] {
            let d = centers[idx] - mean;
            var += d * d;
        }
        let axis = if var.x >= var.y && var.x >= var.z {
            0
        } else if var.y >= var.z {
            1
        } else {
            2
        };

        let mid_local = count / 2;
        indices[start..end].select_nth_unstable_by(mid_local, |&a, &b| {
            let ca = centers[a].to_array()[axis];
            let cb = centers[b].to_array()[axis];
            ca.total_cmp(&cb).then(a.cmp(&b))
        });
        let mid = start + mid_local;
        let left = Self::build_node(centers, radii, indices, start, mid, nodes);
        let right = Self::build_node(centers, radii, indices, mid, end, nodes);
        nodes[node_idx].left = left;
        nodes[node_idx].right = right;
        node_idx
    }

    /// Traverse the BVH and invoke `visit(idx)` for every leaf entry whose
    /// bounding cap can intersect `query`.
    fn query_cap(
        &self,
        query: CapQuery,
        centers: &[Vec3],
        radii: &[f64],
        stack: &mut Vec<usize>,
        mut visit: impl FnMut(usize),
    ) {
        if self.nodes.is_empty() {
            return;
        }
        stack.clear();
        stack.push(0);
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            let sum_r = query.radius + node.radius + query.margin;
            if sum_r < PI - 1e-12
                && metric_angle(query.center, node.center) > sum_r + 64.0 * f64::EPSILON
            {
                continue;
            }
            if node.is_leaf() {
                for &idx in &self.indices[node.start..node.end] {
                    let cell_r = query.radius + radii[idx] + query.margin;
                    if cell_r < PI - 1e-12
                        && metric_angle(query.center, centers[idx]) > cell_r + 64.0 * f64::EPSILON
                    {
                        continue;
                    }
                    visit(idx);
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
    }

    /// Visit the cells that [`Self::query_cap`] would visit, except `exclude`,
    /// skipping only cells that cannot be among the `k` smallest
    /// `(|c - query.center|^2, idx)` pairs. Pushes `(d2, idx)` into `out`; the
    /// `k` smallest pairs in `out` are exactly the `k` smallest among all cells
    /// `query_cap` visits, so a caller selecting them gets an identical set.
    #[allow(clippy::too_many_arguments)]
    fn query_cap_nearest(
        &self,
        query: CapQuery,
        exclude: usize,
        k: usize,
        centers: &[Vec3],
        radii: &[f64],
        stack: &mut Vec<usize>,
        best: &mut BinaryHeap<(u64, usize)>,
        out: &mut Vec<(f64, usize)>,
    ) {
        stack.clear();
        best.clear();
        if self.nodes.is_empty() || k == 0 {
            return;
        }
        // Current k-th smallest squared chord (the bits of a non-negative f64
        // order like its value), or infinity while fewer than k are known.
        let worst = |best: &BinaryHeap<(u64, usize)>| -> f64 {
            if best.len() < k {
                f64::INFINITY
            } else {
                best.peek()
                    .map_or(f64::INFINITY, |&(bits, _)| f64::from_bits(bits))
            }
        };
        stack.push(0);
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            let node_angle = metric_angle(query.center, node.center);
            let sum_r = query.radius + node.radius + query.margin;
            if sum_r < PI - 1e-12 && node_angle > sum_r + 64.0 * f64::EPSILON {
                continue;
            }
            // Every center below this node is at least `lower` radians from the
            // query center; skip the node when all of them are strictly farther
            // than the current k-th nearest (with a generous rounding margin).
            let lower = node_angle - node.center_radius - 1e-9;
            if lower > 0.0 {
                let chord = 2.0 * (0.5 * lower).sin();
                if chord * chord * (1.0 - 1e-9) > worst(best) {
                    continue;
                }
            }
            if node.is_leaf() {
                for &idx in &self.indices[node.start..node.end] {
                    let cell_r = query.radius + radii[idx] + query.margin;
                    if cell_r < PI - 1e-12
                        && metric_angle(query.center, centers[idx]) > cell_r + 64.0 * f64::EPSILON
                    {
                        continue;
                    }
                    if idx == exclude {
                        continue;
                    }
                    let d2 = (centers[idx] - query.center).length_squared();
                    if d2 > worst(best) {
                        continue;
                    }
                    out.push((d2, idx));
                    best.push((d2.to_bits(), idx));
                    if best.len() > k {
                        best.pop();
                    }
                }
            } else {
                // Visit the nearer child first so the k-th distance shrinks early.
                let (l, r) = (node.left, node.right);
                let dl = metric_angle(query.center, self.nodes[l].center);
                let dr = metric_angle(query.center, self.nodes[r].center);
                if dl <= dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
    }
}

/// Exact conservative cross-DGGS remapper supporting 1st-order, 2nd-order
/// Barth-Jespersen slope-limited, and exact mass-adjoint transfers.
#[derive(Clone, Debug)]
pub struct ConservativeRemapper {
    pub source_name: String,
    pub target_name: String,
    pub source_ids: Vec<u128>,
    pub target_ids: Vec<u128>,
    pub source_areas: Vec<f64>,
    pub target_areas: Vec<f64>,
    pub source_centers: Vec<Vec3>,
    pub target_centers: Vec<Vec3>,
    /// Forward CSR `target <- source`: row `i` covers target cell `i`.
    pub r_offsets: Vec<usize>,
    pub r_indices: Vec<usize>,
    pub r_overlaps: Vec<f64>,
    pub r_balanced_overlaps: Vec<f64>,
    pub r_weights: Vec<f64>,
    /// Exact zero-mean-corrected tangent displacement from source center to
    /// overlap polygon centroid, aligned with `r_indices` / `r_overlaps`.
    r_disp_corr: Vec<Vec3>,
    /// Adjoint CSR `source <- target`: row `j` covers source cell `j`.
    pub p_offsets: Vec<usize>,
    pub p_indices: Vec<usize>,
    pub p_weights: Vec<f64>,
    /// Source-mesh 1-ring neighborhood CSR for 2nd-order gradient reconstruction.
    src_nbr_offsets: Vec<usize>,
    src_nbr_indices: Vec<usize>,
    /// Maximum relative row closure error `max_i |sum_j O_{i,j} - A_t[i]| / A_t[i]`.
    pub max_row_closure_error: f64,
    /// Maximum relative column closure error `max_j |sum_i O_{i,j} - A_s[j]| / A_s[j]`.
    pub max_col_closure_error: f64,
}

impl ConservativeRemapper {
    /// Build an exact conservative remapper from `source` to `target` using a
    /// hierarchical spherical bounding-cap BVH over `target` cells.
    pub fn build(
        source: &SphericalCellMesh,
        target: &SphericalCellMesh,
        max_pairs: usize,
    ) -> Result<Self, RemapError> {
        if max_pairs == 0 {
            return Err(RemapError::InvalidParameter("max_pairs must be positive"));
        }
        validate_mesh_slices(source)?;
        validate_mesh_slices(target)?;

        let n_src = source.len();
        let n_tgt = target.len();

        let src_radii: Vec<f64> = (0..n_src).map(|j| source.cap_radius(j)).collect();
        let tgt_radii: Vec<f64> = (0..n_tgt).map(|i| target.cap_radius(i)).collect();

        // Build hierarchical spherical bounding-cap BVH over target cells.
        let target_bvh = SphericalCapBvh::build(&target.centers, &tgt_radii);

        // Collect all positive overlaps grouped by source cell (outer loop)
        // while tracking per-target row counts for O(nnz) CSR transpose.
        let mut p_offsets = Vec::with_capacity(n_src + 1);
        p_offsets.push(0usize);
        let mut p_indices = Vec::new();
        let mut p_overlaps = Vec::new();
        let mut p_centroids = Vec::new();
        let mut tgt_counts = vec![0usize; n_tgt];

        let mut stack = Vec::with_capacity(64);
        let mut row_candidates: Vec<usize> = Vec::with_capacity(32);

        for (j, &s_rad) in src_radii.iter().enumerate() {
            row_candidates.clear();
            target_bvh.query_cap(
                CapQuery {
                    center: source.centers[j],
                    radius: s_rad,
                    margin: 0.0,
                },
                &target.centers,
                &tgt_radii,
                &mut stack,
                |i| row_candidates.push(i),
            );
            row_candidates.sort_unstable();

            let s_poly = &source.polygons[j];
            let s_area = source.areas[j];
            let s_center = source.centers[j];

            for &i in &row_candidates {
                let t_poly = &target.polygons[i];
                let t_area = target.areas[i];
                let ov = s_poly.intersection_area(t_poly);
                if !ov.is_finite() {
                    return Err(RemapError::InvalidPolygon);
                }
                if ov <= OVERLAP_RELATIVE_THRESHOLD * s_area.min(t_area) {
                    continue;
                }
                if p_indices.len() >= max_pairs {
                    return Err(RemapError::ResourceLimit);
                }
                let centroid = overlap_centroid(s_poly, t_poly, s_center, target.centers[i]);
                p_indices.push(i);
                p_overlaps.push(ov);
                p_centroids.push(centroid);
                tgt_counts[i] += 1;
            }
            p_offsets.push(p_indices.len());
        }

        let nnz = p_indices.len();

        // Verify column closure (per source cell) on exact raw overlaps.
        let mut max_col_closure_error = 0.0_f64;
        for j in 0..n_src {
            let range = p_offsets[j]..p_offsets[j + 1];
            let col_sum = kahan_sum(&p_overlaps[range.clone()]);
            let s_area = source.areas[j];
            let rel = (col_sum - s_area).abs() / s_area;
            if range.is_empty() || !rel.is_finite() || rel > AREA_CLOSURE_TOLERANCE {
                return Err(RemapError::AreaClosure);
            }
            if rel > max_col_closure_error {
                max_col_closure_error = rel;
            }
        }

        // Transpose P -> R in O(nnz) time; iterating j in 0..n_src produces
        // strictly ascending source indices inside every target row i.
        let mut r_offsets = Vec::with_capacity(n_tgt + 1);
        r_offsets.push(0usize);
        let mut acc = 0usize;
        for &cnt in &tgt_counts {
            acc += cnt;
            r_offsets.push(acc);
        }
        let mut r_indices = vec![0usize; nnz];
        let mut r_overlaps = vec![0.0_f64; nnz];
        let mut r_to_p = vec![0usize; nnz];
        let mut p_to_r = vec![0usize; nnz];
        let mut cursor = r_offsets[..n_tgt].to_vec();

        for j in 0..n_src {
            for e in p_offsets[j]..p_offsets[j + 1] {
                let i = p_indices[e];
                let dst = cursor[i];
                cursor[i] += 1;
                r_indices[dst] = j;
                r_overlaps[dst] = p_overlaps[e];
                r_to_p[dst] = e;
                p_to_r[e] = dst;
            }
        }

        // Verify row closure (per target cell) on exact raw overlaps.
        let mut max_row_closure_error = 0.0_f64;
        for i in 0..n_tgt {
            let range = r_offsets[i]..r_offsets[i + 1];
            let row_sum = kahan_sum(&r_overlaps[range.clone()]);
            let t_area = target.areas[i];
            let rel = (row_sum - t_area).abs() / t_area;
            if range.is_empty() || !rel.is_finite() || rel > AREA_CLOSURE_TOLERANCE {
                return Err(RemapError::AreaClosure);
            }
            if rel > max_row_closure_error {
                max_row_closure_error = rel;
            }
        }

        // Apply a tiny O(1e-14) biproportional (RAS/Sinkhorn) polish to a
        // working overlap copy so row/column sums hit exact IEEE-754 machine
        // precision while preserving exact symmetry <R u_s, u_t>_{M_t} == <u_s, P u_t>_{M_s}
        // and keeping raw geometric `r_overlaps` completely untouched.
        let mut r_ov_bal = r_overlaps.clone();
        for _ in 0..6 {
            // Scale each source column j to match source.areas[j].
            for j in 0..n_src {
                let mut col_sum = 0.0_f64;
                let mut comp = 0.0_f64;
                for pe in p_offsets[j]..p_offsets[j + 1] {
                    let y = r_ov_bal[p_to_r[pe]] - comp;
                    let t = col_sum + y;
                    comp = (t - col_sum) - y;
                    col_sum = t;
                }
                if col_sum > 0.0 {
                    let scale = source.areas[j] / col_sum;
                    for pe in p_offsets[j]..p_offsets[j + 1] {
                        r_ov_bal[p_to_r[pe]] *= scale;
                    }
                }
            }
            // Scale each target row i to match target.areas[i].
            for i in 0..n_tgt {
                let range = r_offsets[i]..r_offsets[i + 1];
                let row_sum = kahan_sum(&r_ov_bal[range.clone()]);
                if row_sum > 0.0 {
                    let scale = target.areas[i] / row_sum;
                    for ov in &mut r_ov_bal[range] {
                        *ov *= scale;
                    }
                }
            }
        }

        // Assemble exact forward weights R and mass-adjoint weights P from `r_ov_bal`.
        let mut r_weights = Vec::with_capacity(nnz);
        for i in 0..n_tgt {
            let t_area = target.areas[i];
            for &ov in &r_ov_bal[r_offsets[i]..r_offsets[i + 1]] {
                r_weights.push(ov / t_area);
            }
        }
        let mut p_weights = Vec::with_capacity(nnz);
        for j in 0..n_src {
            let s_area = source.areas[j];
            for pe in p_offsets[j]..p_offsets[j + 1] {
                p_weights.push(r_ov_bal[p_to_r[pe]] / s_area);
            }
        }

        // Compute per-source zero-mean-corrected tangent overlap displacements
        // using `r_ov_bal` so that sum_{i} O_bal_{i,j} * d_corr_{i,j} == 0 identically.
        let mut p_disp_corr = vec![Vec3::ZERO; nnz];
        for j in 0..n_src {
            let start = p_offsets[j];
            let end = p_offsets[j + 1];
            let c_s = source.centers[j];
            let mut sum_ov = 0.0_f64;
            let mut sum_w_disp = Vec3::ZERO;
            for pe in start..end {
                let raw = p_centroids[pe] - c_s;
                let tang = raw - c_s * c_s.dot(raw);
                p_disp_corr[pe] = tang;
                let ov = r_ov_bal[p_to_r[pe]];
                sum_ov += ov;
                sum_w_disp += tang * ov;
            }
            if sum_ov > 0.0 {
                let mean_disp = sum_w_disp / sum_ov;
                for d in &mut p_disp_corr[start..end] {
                    *d -= mean_disp;
                }
            }
        }
        let mut r_disp_corr = vec![Vec3::ZERO; nnz];
        for re in 0..nnz {
            r_disp_corr[re] = p_disp_corr[r_to_p[re]];
        }

        // Build source-mesh 1-ring adjacency via spherical cap BVH on source cells
        // for universal 2nd-order Barth-Jespersen tangent gradient reconstruction.
        let (src_nbr_offsets, src_nbr_indices) =
            build_source_neighbors(&source.centers, &src_radii);

        Ok(Self {
            source_name: source.name.clone(),
            target_name: target.name.clone(),
            source_ids: source.ids.clone(),
            target_ids: target.ids.clone(),
            source_areas: source.areas.clone(),
            target_areas: target.areas.clone(),
            source_centers: source.centers.clone(),
            target_centers: target.centers.clone(),
            r_offsets,
            r_indices,
            r_overlaps,
            r_balanced_overlaps: r_ov_bal,
            r_weights,
            r_disp_corr,
            p_offsets,
            p_indices,
            p_weights,
            src_nbr_offsets,
            src_nbr_indices,
            max_row_closure_error,
            max_col_closure_error,
        })
    }

    /// Number of source cells.
    pub fn source_count(&self) -> usize {
        self.source_areas.len()
    }

    /// Number of target cells.
    pub fn target_count(&self) -> usize {
        self.target_areas.len()
    }

    /// Total number of nonzero overlap pairs between source and target meshes.
    pub fn nnz(&self) -> usize {
        self.r_overlaps.len()
    }

    /// Exact 1st-order area-conservative remapping `target <- source`.
    ///
    /// Preserves global mass (`sum A_t u_t == sum A_s u_s`), constant fields,
    /// and the discrete maximum principle strictly.
    pub fn remap_first_order(&self, u_source: &[f64]) -> Result<Vec<f64>, RemapError> {
        if u_source.len() != self.source_count() {
            return Err(RemapError::DimensionMismatch);
        }
        if u_source.iter().any(|x| !x.is_finite()) {
            return Err(RemapError::InvalidParameter(
                "u_source must contain only finite values",
            ));
        }
        let n_tgt = self.target_count();
        let mut out = vec![0.0_f64; n_tgt];
        for (i, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for e in self.r_offsets[i]..self.r_offsets[i + 1] {
                let term = self.r_weights[e] * u_source[self.r_indices[e]];
                let y = term - comp;
                let t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
            *slot = sum;
        }
        Ok(out)
    }

    /// Exact 2nd-order Barth-Jespersen slope-limited conservative remapping
    /// `target <- source`.
    ///
    /// Reconstructs tangent least-squares gradients on each source cell's 1-ring
    /// neighborhood, applies a per-source-cell Barth-Jespersen scalar limiter over
    /// all outgoing zero-mean-corrected exact overlap-polygon centroid
    /// displacements, and integrates linearly over exact spherical overlaps.
    ///
    /// Guarantees:
    /// - Exact global mass conservation (`sum A_t u_t == sum A_s u_s` to `< 1e-14`)
    /// - Exact constant preservation
    /// - Exact discrete maximum principle (`min(u_s) <= u_t <= max(u_s)`)
    /// - $O(h^2)$ accuracy on smooth spherical fields.
    pub fn remap_second_order(&self, u_source: &[f64]) -> Result<Vec<f64>, RemapError> {
        if u_source.len() != self.source_count() {
            return Err(RemapError::DimensionMismatch);
        }
        if u_source.iter().any(|x| !x.is_finite()) {
            return Err(RemapError::InvalidParameter(
                "u_source must contain only finite values",
            ));
        }
        let n_src = self.source_count();
        let n_tgt = self.target_count();

        // 1. Reconstruct 3D tangent gradients g_j (g_j . c_j = 0) and 1-ring bounds.
        let mut grads = vec![Vec3::ZERO; n_src];
        let mut s_min = vec![0.0_f64; n_src];
        let mut s_max = vec![0.0_f64; n_src];

        for j in 0..n_src {
            let uj = u_source[j];
            let nbrs = &self.src_nbr_indices[self.src_nbr_offsets[j]..self.src_nbr_offsets[j + 1]];
            let mut umin = uj;
            let mut umax = uj;
            for &k in nbrs {
                let uk = u_source[k];
                if uk < umin {
                    umin = uk;
                }
                if uk > umax {
                    umax = uk;
                }
            }
            s_min[j] = umin;
            s_max[j] = umax;
            if nbrs.len() < 2 || (umax - umin) == 0.0 {
                continue;
            }

            let cj = self.source_centers[j];
            // Build orthonormal tangent basis (e1, e2) at cj.
            let basis = if cj.x.abs() <= cj.y.abs() && cj.x.abs() <= cj.z.abs() {
                Vec3::X
            } else if cj.y.abs() <= cj.z.abs() {
                Vec3::Y
            } else {
                Vec3::Z
            };
            let e1 = (basis - cj * cj.dot(basis)).normalize();
            let e2 = cj.cross(e1);

            // Inverse-distance-squared weighted least squares in tangent plane.
            let mut g00 = 0.0_f64;
            let mut g01 = 0.0_f64;
            let mut g11 = 0.0_f64;
            let mut b0 = 0.0_f64;
            let mut b1 = 0.0_f64;
            for &k in nbrs {
                let raw = self.source_centers[k] - cj;
                let tang = raw - cj * cj.dot(raw);
                let ax = tang.dot(e1);
                let ay = tang.dot(e2);
                let d2 = ax * ax + ay * ay;
                if d2 <= 1e-24 {
                    continue;
                }
                let w = 1.0 / d2;
                let du = u_source[k] - uj;
                g00 += w * ax * ax;
                g01 += w * ax * ay;
                g11 += w * ay * ay;
                b0 += w * ax * du;
                b1 += w * ay * du;
            }
            let det = g00 * g11 - g01 * g01;
            let trace = g00 + g11;
            if det <= 1e-14 * trace * trace || !det.is_finite() {
                continue;
            }
            let gx = (g11 * b0 - g01 * b1) / det;
            let gy = (-g01 * b0 + g00 * b1) / det;
            let g3 = e1 * gx + e2 * gy;
            if g3.is_finite() {
                grads[j] = g3;
            }
        }

        // 2. Single scalar Barth-Jespersen limiter alpha_j in [0, 1] per source
        //    cell across ALL outgoing overlap centroid displacements. Because
        //    sum_i O_{i,j} * d_corr_{i,j} == 0, scaling g_j by ANY scalar alpha_j
        //    preserves exact global mass conservation while strictly enforcing
        //    u_min_j <= u_j + alpha_j (g_j . d_corr_{i,j}) <= u_max_j!
        let mut alpha = vec![1.0_f64; n_src];
        for e in 0..self.r_indices.len() {
            let j = self.r_indices[e];
            let s = grads[j].dot(self.r_disp_corr[e]);
            let uj = u_source[j];
            if s > 0.0 {
                let cap = (((s_max[j] - uj) / s) * (1.0 - 16.0 * f64::EPSILON)).clamp(0.0, 1.0);
                if cap < alpha[j] {
                    alpha[j] = cap;
                }
            } else if s < 0.0 {
                let cap = (((s_min[j] - uj) / s) * (1.0 - 16.0 * f64::EPSILON)).clamp(0.0, 1.0);
                if cap < alpha[j] {
                    alpha[j] = cap;
                }
            }
        }
        for j in 0..n_src {
            grads[j] *= alpha[j];
        }

        // 3. Integrate linearly over exact spherical overlaps onto each target cell.
        let mut out = vec![0.0_f64; n_tgt];
        for (i, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for e in self.r_offsets[i]..self.r_offsets[i + 1] {
                let j = self.r_indices[e];
                let edge_val = u_source[j] + grads[j].dot(self.r_disp_corr[e]);
                let term = self.r_weights[e] * edge_val;
                let y = term - comp;
                let t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
            *slot = sum;
        }
        Ok(out)
    }

    /// Exact mass-adjoint conservative transfer `source <- target`.
    ///
    /// Satisfies $\langle R u_s, u_t \rangle_{M_t} = \langle u_s, P u_t \rangle_{M_s}$
    /// to machine precision (`< 1e-14`), exact global mass conservation, constant
    /// field preservation, and the discrete maximum principle.
    pub fn remap_adjoint(&self, u_target: &[f64]) -> Result<Vec<f64>, RemapError> {
        if u_target.len() != self.target_count() {
            return Err(RemapError::DimensionMismatch);
        }
        if u_target.iter().any(|x| !x.is_finite()) {
            return Err(RemapError::InvalidParameter(
                "u_target must contain only finite values",
            ));
        }
        let n_src = self.source_count();
        let mut out = vec![0.0_f64; n_src];
        for (j, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for e in self.p_offsets[j]..self.p_offsets[j + 1] {
                let term = self.p_weights[e] * u_target[self.p_indices[e]];
                let y = term - comp;
                let t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
            *slot = sum;
        }
        Ok(out)
    }

    /// Serialize this remapping operator as a portable `"catalan-cross-dggs-remap-v1"` JSON document.
    pub fn to_json_document(&self) -> Value {
        let source_centers: Vec<[f64; 3]> =
            self.source_centers.iter().map(|c| c.to_array()).collect();
        let target_centers: Vec<[f64; 3]> =
            self.target_centers.iter().map(|c| c.to_array()).collect();
        json!({
            "schema": "catalan-cross-dggs-remap-v1",
            "sourceName": self.source_name,
            "targetName": self.target_name,
            "sourceCount": self.source_count(),
            "targetCount": self.target_count(),
            "overlapCount": self.nnz(),
            "sourceIds": self.source_ids.iter().map(u128::to_string).collect::<Vec<_>>(),
            "targetIds": self.target_ids.iter().map(u128::to_string).collect::<Vec<_>>(),
            "sourceAreas": self.source_areas,
            "targetAreas": self.target_areas,
            "sourceCenters": source_centers,
            "targetCenters": target_centers,
            "areaUnits": "steradians",
            "rOffsets": self.r_offsets,
            "rIndices": self.r_indices,
            "rOverlaps": self.r_overlaps,
            "rBalancedOverlaps": self.r_balanced_overlaps,
            "rWeights": self.r_weights,
            "pOffsets": self.p_offsets,
            "pIndices": self.p_indices,
            "pWeights": self.p_weights,
            "maxRowClosureError": self.max_row_closure_error,
            "maxColClosureError": self.max_col_closure_error
        })
    }
}

fn validate_mesh_slices(mesh: &SphericalCellMesh) -> Result<(), RemapError> {
    let n = mesh.polygons.len();
    if n == 0 {
        return Err(RemapError::EmptyMesh);
    }
    if mesh.centers.len() != n
        || mesh.areas.len() != n
        || mesh.ids.len() != n
        || mesh.cap_cosines.len() != n
        || mesh.cap_radii.len() != n
    {
        return Err(RemapError::DimensionMismatch);
    }
    for i in 0..n {
        if !mesh.areas[i].is_finite() || mesh.areas[i] <= 0.0 {
            return Err(RemapError::InvalidPolygon);
        }
        if !mesh.centers[i].is_finite()
            || !mesh.cap_cosines[i].is_finite()
            || mesh.cap_cosines[i] <= 0.0
            || !mesh.cap_radii[i].is_finite()
            || mesh.cap_radii[i] <= 0.0
            || mesh.cap_radii[i] > PI
        {
            return Err(RemapError::InvalidPolygon);
        }
    }
    Ok(())
}

fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    for &x in values {
        let y = x - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Build universal 1-ring neighborhood CSR for arbitrary spherical meshes using
/// a spherical bounding-cap BVH.
fn build_source_neighbors(centers: &[Vec3], radii: &[f64]) -> (Vec<usize>, Vec<usize>) {
    let n = centers.len();
    let bvh = SphericalCapBvh::build(centers, radii);
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0usize);
    let mut indices = Vec::with_capacity(n * 8);
    let mut stack = Vec::with_capacity(64);
    let mut candidates: Vec<(f64, usize)> = Vec::with_capacity(32);
    let mut best = BinaryHeap::with_capacity(MAX_SOURCE_NEIGHBORS + 1);

    for j in 0..n {
        candidates.clear();
        // Only the MAX_SOURCE_NEIGHBORS nearest centers among the cap-overlapping
        // cells are kept, so the search prunes cells that cannot be among them
        // (instead of visiting O(n) cells per query when cell caps are large).
        bvh.query_cap_nearest(
            CapQuery {
                center: centers[j],
                radius: radii[j],
                margin: 1e-6,
            },
            j,
            MAX_SOURCE_NEIGHBORS,
            centers,
            radii,
            &mut stack,
            &mut best,
            &mut candidates,
        );
        if candidates.len() > MAX_SOURCE_NEIGHBORS {
            candidates.select_nth_unstable_by(MAX_SOURCE_NEIGHBORS, |a, b| {
                a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
            });
            candidates.truncate(MAX_SOURCE_NEIGHBORS);
        }
        candidates.sort_unstable_by_key(|&(_, k)| k);
        for &(_, k) in &candidates {
            indices.push(k);
        }
        offsets.push(indices.len());
    }
    (offsets, indices)
}

/// Compute the spherical centroid of the intersection polygon `a cap b`.
fn overlap_centroid(
    a: &SphericalPolygon,
    b: &SphericalPolygon,
    a_center: Vec3,
    b_center: Vec3,
) -> Vec3 {
    if a.contains_polygon(b) {
        return b_center;
    }
    if b.contains_polygon(a) {
        return a_center;
    }
    let clipped = clip_spherical_polygons(a, b);
    if clipped.len() >= 3 {
        if let Ok(poly) = SphericalPolygon::new(clipped.clone())
            && let Ok(c) = poly.area_centroid()
        {
            return c;
        }
        let sum: Vec3 = clipped.iter().copied().sum();
        if sum.length_squared() > 1e-24 {
            return sum.normalize();
        }
    }
    let mid = a_center + b_center;
    if mid.length_squared() > 1e-24 {
        mid.normalize()
    } else {
        a_center
    }
}

/// Clip two convex hemispherical spherical polygons and return deduplicated unit vertices.
fn clip_spherical_polygons(a: &SphericalPolygon, b: &SphericalPolygon) -> Vec<Vec3> {
    let (origin, subject, clip) = if a.area() < b.area() {
        (a.center(), a.vertices(), b.vertices())
    } else {
        (b.center(), b.vertices(), a.vertices())
    };
    let raw = if a.vertices().iter().all(|p| p.dot(origin) > 0.5)
        && b.vertices().iter().all(|p| p.dot(origin) > 0.5)
    {
        clip_gnomonic_tangent(origin, subject, clip)
    } else {
        clip_3d_spherical(subject, clip)
    };
    dedup_polygon_vertices(raw)
}

fn clip_gnomonic_tangent(origin: Vec3, subject: &[Vec3], clip: &[Vec3]) -> Vec<Vec3> {
    let basis = if origin.x.abs() <= origin.y.abs() && origin.x.abs() <= origin.z.abs() {
        Vec3::X
    } else if origin.y.abs() <= origin.z.abs() {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let e1 = (basis - origin * origin.dot(basis)).normalize();
    let e2 = origin.cross(e1);
    let project = |p: Vec3| -> [f64; 2] {
        let d = p - origin;
        let denom = p.dot(origin);
        [d.dot(e1) / denom, d.dot(e2) / denom]
    };
    let mut output: Vec<[f64; 2]> = subject.iter().map(|&p| project(p)).collect();
    let clip_2d: Vec<[f64; 2]> = clip.iter().map(|&p| project(p)).collect();
    for i in 0..clip_2d.len() {
        if output.len() < 3 {
            return Vec::new();
        }
        let va = clip_2d[i];
        let vb = clip_2d[(i + 1) % clip_2d.len()];
        let ex = vb[0] - va[0];
        let ey = vb[1] - va[1];
        let side2 = |p: [f64; 2]| ex * (p[1] - va[1]) - ey * (p[0] - va[0]);
        let input = std::mem::take(&mut output);
        let mut p = *input.last().unwrap();
        let mut dp = side2(p);
        for q in input {
            let dq = side2(q);
            if (dp > 0.0 && dq < 0.0) || (dp < 0.0 && dq > 0.0) {
                let t = (dp / (dp - dq)).clamp(0.0, 1.0);
                output.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
            }
            if dq >= 0.0 {
                output.push(q);
            }
            p = q;
            dp = dq;
        }
    }
    output
        .into_iter()
        .map(|[u, v]| (origin + e1 * u + e2 * v).normalize())
        .collect()
}

fn clip_3d_spherical(subject: &[Vec3], clip: &[Vec3]) -> Vec<Vec3> {
    let mut output = subject.to_vec();
    for i in 0..clip.len() {
        if output.len() < 3 {
            return Vec::new();
        }
        let va = clip[i];
        let vb = clip[(i + 1) % clip.len()];
        let input = std::mem::take(&mut output);
        let mut p = *input.last().unwrap();
        let mut dp = side(va, vb, p);
        for q in input {
            let dq = side(va, vb, q);
            if (dp >= 0.0) != (dq >= 0.0) {
                let t = (dp / (dp - dq)).clamp(0.0, 1.0);
                output.push(if dp == 0.0 {
                    p
                } else if dq == 0.0 {
                    q
                } else {
                    (p + (q - p) * t).normalize()
                });
            }
            if dq >= 0.0 {
                output.push(q);
            }
            p = q;
            dp = dq;
        }
    }
    output
}

fn dedup_polygon_vertices(vertices: Vec<Vec3>) -> Vec<Vec3> {
    const EPS_SQ: f64 = 1e-24;
    let mut out: Vec<Vec3> = Vec::with_capacity(vertices.len());
    for v in vertices {
        if out
            .last()
            .is_some_and(|&prev| (v - prev).length_squared() <= EPS_SQ)
        {
            continue;
        }
        out.push(v);
    }
    while out.len() > 1 && (out[0] - *out.last().unwrap()).length_squared() <= EPS_SQ {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The previous exhaustive neighbor selection: every cell whose cap meets
    /// the query cap, then the `MAX_SOURCE_NEIGHBORS` smallest `(d2, k)`.
    fn exhaustive_neighbors(centers: &[Vec3], radii: &[f64]) -> (Vec<usize>, Vec<usize>) {
        let bvh = SphericalCapBvh::build(centers, radii);
        let mut offsets = vec![0usize];
        let mut indices = Vec::new();
        let mut stack = Vec::new();
        for j in 0..centers.len() {
            let mut candidates: Vec<(f64, usize)> = Vec::new();
            let cj = centers[j];
            let query = CapQuery {
                center: cj,
                radius: radii[j],
                margin: 1e-6,
            };
            bvh.query_cap(query, centers, radii, &mut stack, |k| {
                if k != j {
                    candidates.push(((centers[k] - cj).length_squared(), k));
                }
            });
            if candidates.len() > MAX_SOURCE_NEIGHBORS {
                candidates.select_nth_unstable_by(MAX_SOURCE_NEIGHBORS, |a, b| {
                    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
                });
                candidates.truncate(MAX_SOURCE_NEIGHBORS);
            }
            candidates.sort_unstable_by_key(|&(_, k)| k);
            indices.extend(candidates.iter().map(|&(_, k)| k));
            offsets.push(indices.len());
        }
        (offsets, indices)
    }

    #[test]
    fn pruned_neighbor_search_matches_exhaustive_selection() {
        let grid = NativeGrid::default_grid().unwrap();
        let smooth = NativeGrid::smooth_catalan_grid().unwrap();
        let meshes = [
            SphericalCellMesh::regular_lon_lat(3, 2).unwrap(),
            SphericalCellMesh::regular_lon_lat(400, 2).unwrap(),
            SphericalCellMesh::regular_lon_lat(3, 300).unwrap(),
            SphericalCellMesh::regular_lon_lat(72, 36).unwrap(),
            SphericalCellMesh::regular_lon_lat_geodetic(90, 45).unwrap(),
            SphericalCellMesh::cubed_sphere_s2(6).unwrap(),
            SphericalCellMesh::from_native_grid(&grid, 0).unwrap(),
            SphericalCellMesh::from_native_grid(&grid, 3).unwrap(),
            SphericalCellMesh::from_native_grid(&smooth, 3).unwrap(),
        ];
        for mesh in &meshes {
            let fast = build_source_neighbors(&mesh.centers, &mesh.cap_radii);
            let slow = exhaustive_neighbors(&mesh.centers, &mesh.cap_radii);
            assert_eq!(fast, slow, "{}", mesh.name);
        }
    }
}
