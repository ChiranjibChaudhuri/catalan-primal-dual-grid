//! Conservative latitude/longitude candidate buckets, with exhaustive fallback.
use crate::{
    Vec3,
    mesh::TriMesh,
    projection::{ProjectionError, inverse_project},
};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Default ceiling for stored face/bucket references, including the broad
/// phase used to construct an intersection table.
pub const DEFAULT_MAX_CANDIDATES: usize = 16_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LookupError {
    #[error(transparent)]
    Projection(#[from] ProjectionError),
    #[error("invalid or excessive bucket dimensions")]
    Dimensions,
    #[error("lookup candidate storage exceeds its configured budget")]
    CandidateLimit,
    #[error("direction was not covered by the validated mesh")]
    Uncovered,
}
#[derive(Debug, Clone, Copy)]
pub struct FaceHit {
    pub face: u32,
    pub used_fallback: bool,
}
#[derive(Debug, Clone)]
pub struct FaceLocator {
    mesh: TriMesh,
    rows: usize,
    cols: usize,
    buckets: Vec<Vec<u32>>,
    /// Per face, the three edge-plane normals of `contains` and their
    /// tolerances, computed once with the same arithmetic.
    edge_planes: Vec<[(Vec3, f64); 3]>,
}

impl FaceLocator {
    pub(crate) fn check_dimensions(rows: usize, cols: usize) -> Result<(), LookupError> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols).is_none_or(|n| n > 4_000_000) {
            Err(LookupError::Dimensions)
        } else {
            Ok(())
        }
    }
    /// Construct the paper's face/bucket intersection candidate table.
    /// Caps supply a conservative broad phase; an analytic spherical
    /// triangle versus latitude/longitude bucket test removes false positives.
    pub fn new_intersections(mesh: TriMesh, rows: usize, cols: usize) -> Result<Self, LookupError> {
        Self::new_intersections_with_candidate_budget(mesh, rows, cols, DEFAULT_MAX_CANDIDATES)
    }
    /// Bound peak candidate references during both broad and narrow phases.
    pub fn new_intersections_with_candidate_budget(
        mesh: TriMesh,
        rows: usize,
        cols: usize,
        max_candidates: usize,
    ) -> Result<Self, LookupError> {
        let mut out = Self::new_with_candidate_budget(mesh, rows, cols, max_candidates)?;
        for row in 0..rows {
            let south = -FRAC_PI_2 + PI * row as f64 / rows as f64;
            let north = -FRAC_PI_2 + PI * (row + 1) as f64 / rows as f64;
            for col in 0..cols {
                let west = -PI + TAU * col as f64 / cols as f64;
                let east = -PI + TAU * (col + 1) as f64 / cols as f64;
                let mesh = &out.mesh;
                out.buckets[row * cols + col].retain(|&face| {
                    let v = mesh.face_vertices(face).unwrap();
                    Self::face_intersects_bucket(v, south, north, west, east)
                });
            }
        }
        Ok(out)
    }

    fn face_intersects_bucket(v: [Vec3; 3], south: f64, north: f64, west: f64, east: f64) -> bool {
        const EPS: f64 = 1e-11;
        fn point_in_bucket(p: Vec3, s: f64, n: f64, w: f64, e: f64) -> bool {
            let lat = p.z.atan2(p.x.hypot(p.y));
            if lat < s - EPS || lat > n + EPS {
                return false;
            }
            if p.x.hypot(p.y) < EPS {
                return true;
            }
            let lon = p.y.atan2(p.x);
            [-TAU, 0.0, TAU]
                .into_iter()
                .any(|shift| lon + shift >= w - EPS && lon + shift <= e + EPS)
        }
        fn on_arc(p: Vec3, a: Vec3, b: Vec3) -> bool {
            use crate::spherical::angle;
            (angle(a, p) + angle(p, b) - angle(a, b)).abs() <= EPS
        }
        if v.iter()
            .any(|&p| point_in_bucket(p, south, north, west, east))
        {
            return true;
        }
        for lat in [south, north] {
            for lon in [west, east] {
                let p = Vec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
                if [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])]
                    .into_iter()
                    .all(|(a, b)| {
                        let n = Self::edge_normal(a, b);
                        p.dot(n) >= -EPS * n.length()
                    })
                {
                    return true;
                }
            }
        }
        for (a, b) in [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])] {
            let n = Self::edge_normal(a, b);
            if n.length() < 1e-14 {
                return true;
            }
            for lon in [west, east] {
                let meridian = Vec3::new(-lon.sin(), lon.cos(), 0.0);
                let cross = n.cross(meridian);
                if cross.length() < 1e-14 * n.length() {
                    continue;
                }
                let p = cross.normalize();
                for p in [p, -p] {
                    if point_in_bucket(p, south, north, west, east) && on_arc(p, a, b) {
                        return true;
                    }
                }
            }
            let horiz = n.x.hypot(n.y);
            if horiz < 1e-14 * n.length() {
                continue;
            }
            for lat in [south, north] {
                let z = lat.sin();
                let r = lat.cos().abs();
                let nx = n.x / horiz;
                let ny = n.y / horiz;
                let x = -n.z * z / horiz;
                if x.abs() > r + EPS {
                    continue;
                }
                let y = (r * r - x * x).max(0.0).sqrt();
                for y in [y, -y] {
                    let p = Vec3::new(nx * x - ny * y, ny * x + nx * y, z);
                    if point_in_bucket(p, south, north, west, east) && on_arc(p, a, b) {
                        return true;
                    }
                }
            }
        }
        false
    }
    pub fn new(mesh: TriMesh, rows: usize, cols: usize) -> Result<Self, LookupError> {
        Self::new_with_candidate_budget(mesh, rows, cols, DEFAULT_MAX_CANDIDATES)
    }
    /// Construct conservative cap buckets with an explicit candidate budget.
    pub fn new_with_candidate_budget(
        mesh: TriMesh,
        rows: usize,
        cols: usize,
        max_candidates: usize,
    ) -> Result<Self, LookupError> {
        Self::check_dimensions(rows, cols)?;
        if max_candidates == 0 {
            return Err(LookupError::CandidateLimit);
        }
        let edge_planes = (0..mesh.faces().len() as u32)
            .map(|face| {
                let [a, b, c] = mesh.face_vertices(face).unwrap();
                [(a, b), (b, c), (c, a)].map(|(u, v)| {
                    let n = Self::edge_normal(u, v);
                    (n, -64.0 * f64::EPSILON * n.length())
                })
            })
            .collect();
        let mut this = Self {
            mesh,
            rows,
            cols,
            buckets: vec![Vec::new(); rows * cols],
            edge_planes,
        };
        let mut candidate_count = 0usize;
        for face in 0..this.mesh.faces().len() as u32 {
            let v = this.mesh.face_vertices(face).unwrap();
            let center = (v[0] + v[1] + v[2]).normalize();
            let cos_radius = v.map(|p| center.dot(p)).into_iter().fold(1.0, f64::min);
            // A cap of radius < pi/2 is geodesically convex. Since it
            // contains every vertex it contains the entire face. Broader
            // faces conservatively enter every bucket.
            let (lat, lon, radius) = if cos_radius > 1e-12 {
                (
                    Self::latitude(center),
                    center.y.atan2(center.x),
                    // atan2 retains absolute angular accuracy for tiny caps;
                    // acos(dot) amplifies dot-product error near dot == 1.
                    v.map(|p| Self::edge_normal(center, p).length().atan2(center.dot(p)))
                        .into_iter()
                        .fold(0.0, f64::max)
                        + 1e-12,
                )
            } else {
                (0.0, 0.0, PI)
            };
            let min_lat = (lat - radius).max(-FRAC_PI_2);
            let max_lat = (lat + radius).min(FRAC_PI_2);
            let all_lon = min_lat <= -FRAC_PI_2 || max_lat >= FRAC_PI_2;
            let half_lon = if all_lon {
                PI
            } else {
                // hypot avoids reconstructing a tiny cos(latitude) near a
                // pole. Inflate the ratio before asin's steep endpoint.
                (radius.sin() / center.x.hypot(center.y) + 64.0 * f64::EPSILON)
                    .clamp(-1.0, 1.0)
                    .asin()
                    + 1e-12
            };
            let first = this.row(min_lat);
            let last = this.row(max_lat);
            let ranges: Vec<_> = if all_lon {
                vec![(0, cols - 1)]
            } else {
                [-TAU, 0.0, TAU]
                    .into_iter()
                    .filter_map(|shift| {
                        let lo = (lon - half_lon + shift).max(-PI);
                        let hi = (lon + half_lon + shift).min(PI);
                        (lo <= hi).then(|| {
                            let column = |x: f64| {
                                (((x + PI) / TAU * cols as f64).floor() as usize).min(cols - 1)
                            };
                            (column(lo), column(hi))
                        })
                    })
                    .collect()
            };
            for row in first..=last {
                for &(left, right) in &ranges {
                    for col in left..=right {
                        if candidate_count == max_candidates {
                            return Err(LookupError::CandidateLimit);
                        }
                        this.buckets[row * cols + col].push(face);
                        candidate_count += 1;
                    }
                }
            }
        }
        for bucket in &mut this.buckets {
            bucket.sort_unstable();
            bucket.dedup();
        }
        Ok(this)
    }
    pub fn mesh(&self) -> &TriMesh {
        &self.mesh
    }
    fn row(&self, lat: f64) -> usize {
        (((lat + FRAC_PI_2) / PI * self.rows as f64).floor() as usize).min(self.rows - 1)
    }
    fn latitude(p: Vec3) -> f64 {
        p.z.atan2(p.x.hypot(p.y))
    }
    fn edge_normal(a: Vec3, b: Vec3) -> Vec3 {
        // The algebraic cross product is unchanged. Subtracting the nearby
        // endpoint first avoids catastrophic cancellation in tiny edges;
        // adding handles nearly antipodal endpoints for the same reason.
        a.cross(if a.dot(b) >= 0.0 { b - a } else { b + a })
    }
    fn bucket(&self, p: Vec3) -> usize {
        let row = self.row(Self::latitude(p));
        let col =
            (((p.y.atan2(p.x) + PI) / TAU * self.cols as f64).floor() as usize).min(self.cols - 1);
        row * self.cols + col
    }
    pub fn candidates(&self, p: Vec3) -> Result<&[u32], LookupError> {
        let p = inverse_project(p)?;
        Ok(&self.buckets[self.bucket(p)])
    }
    fn contains(&self, face: u32, p: Vec3) -> bool {
        self.edge_planes[face as usize]
            .iter()
            .all(|&(n, tolerance)| p.dot(n) >= tolerance)
    }
    /// Lowest face ID wins ties within the documented angular tolerance.
    pub fn locate_exhaustive(&self, p: Vec3) -> Result<u32, LookupError> {
        let p = inverse_project(p)?;
        (0..self.mesh.faces().len() as u32)
            .find(|&f| self.contains(f, p))
            .ok_or(LookupError::Uncovered)
    }
    pub fn locate(&self, p: Vec3) -> Result<FaceHit, LookupError> {
        let p = inverse_project(p)?;
        if let Some(&face) = self.buckets[self.bucket(p)]
            .iter()
            .find(|&&f| self.contains(f, p))
        {
            return Ok(FaceHit {
                face,
                used_fallback: false,
            });
        }
        Ok(FaceHit {
            face: self.locate_exhaustive(p)?,
            used_fallback: true,
        })
    }
}
