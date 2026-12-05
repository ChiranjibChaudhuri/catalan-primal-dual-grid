//! Sparse metric evaluation of the multi-aperture dual embeddings.
//!
//! Stars are checked for local Delaunay convexity. A global Voronoi
//! interpretation requires the entire embedding to be Delaunay; these local
//! checks do not certify arbitrary custom meshes globally.
use crate::{
    Vec3,
    hex_a3::{HexA3, HexCell, HexError},
    mesh::signed_triangle_area,
    projection::inverse_project,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// An f64 direction can be displaced by O(epsilon) in each coordinate.
/// For squared chord distance the corresponding uncertainty is O(epsilon*d).
pub(crate) fn tie_tolerance(distance_squared: f64) -> f64 {
    24.0 * f64::EPSILON * distance_squared.sqrt()
        + 64.0 * f64::EPSILON * distance_squared
        + 64.0 * f64::EPSILON.powi(2)
}

pub struct HexQuery<'a> {
    grid: &'a HexA3,
    sites: BTreeMap<u64, Vec3>,
    budget: usize,
}
impl<'a> HexQuery<'a> {
    pub fn new(grid: &'a HexA3, max_sites: usize) -> Self {
        Self {
            grid,
            sites: BTreeMap::new(),
            budget: max_sites,
        }
    }
    pub fn evaluated_sites(&self) -> usize {
        self.sites.len()
    }
    pub fn center(&mut self, cell: HexCell) -> Result<Vec3, HexError> {
        if cell.vertex >= self.grid.cell_count(cell.resolution)? {
            return Err(HexError::InvalidIndex);
        }
        self.site(cell.vertex, cell.resolution)
    }
    fn site(&mut self, vertex: u64, level: u8) -> Result<Vec3, HexError> {
        if let Some(&p) = self.sites.get(&vertex) {
            return Ok(p);
        }
        if self.sites.len() >= self.budget {
            return Err(HexError::ResourceLimit);
        }
        let p = if vertex < self.grid.base().vertices().len() as u64 {
            self.grid.base().vertices()[vertex as usize]
        } else {
            let born = (1..=level)
                .find(|&k| vertex < self.grid.cell_count(k).unwrap())
                .ok_or(HexError::InvalidIndex)?;
            if self.grid.geometry() == crate::hex_a3::HexGeometry::Intrinsic {
                let p = self.grid.intrinsic_site(vertex, born)?;
                self.sites.insert(vertex, p);
                return Ok(p);
            }
            let dependencies = self.grid.birth_dependencies(vertex, born)?;
            let mut point = Vec3::ZERO;
            for (id, weight) in dependencies {
                point += self.site(id, born - 1)? * weight;
            }
            self.grid
                .correct_birth_site(vertex, born, point.normalize())?
        };
        if self.sites.len() >= self.budget {
            return Err(HexError::ResourceLimit);
        }
        self.sites.insert(vertex, p);
        Ok(p)
    }
    fn face_points(&mut self, w: u8, f: u64) -> Result<[Vec3; 3], HexError> {
        let [a, b, c] = self.grid.face_vertices(w, f)?;
        Ok([self.site(a, w)?, self.site(b, w)?, self.site(c, w)?])
    }
    pub fn boundary(&mut self, cell: HexCell) -> Result<Vec<Vec3>, HexError> {
        Ok(self.boundary_with_margin(cell)?.0)
    }
    pub(crate) fn boundary_with_margin(
        &mut self,
        cell: HexCell,
    ) -> Result<(Vec<Vec3>, f64), HexError> {
        let center = self.center(cell)?;
        let fan = self.grid.fan(cell)?;
        let mut ring = Vec::with_capacity(fan.len());
        let mut min_margin = f64::INFINITY;
        for (f, _) in fan {
            let points = self.face_points(cell.resolution, f)?;
            let c = circumcenter(points)?;
            let radius = (c - points[0]).length_squared();
            for axis in 0..3 {
                let (g, j) = self.grid.face_neighbor(cell.resolution, f, axis)?;
                let v = self.grid.face_vertices(cell.resolution, g)?[j];
                let opposite = self.site(v, cell.resolution)?;
                let other = (c - opposite).length_squared();
                if other - radius <= 256.0 * f64::EPSILON * (other + radius) {
                    return Err(HexError::NotDelaunay);
                }
                let margin = (other - radius) / (other + radius);
                if !margin.is_finite() {
                    return Err(HexError::NotDelaunay);
                }
                min_margin = min_margin.min(margin);
            }
            ring.push(c);
        }
        if polygon_area(center, &ring) < 0.0 {
            ring.reverse()
        }
        Ok((ring, min_margin))
    }
    pub fn area(&mut self, cell: HexCell) -> Result<f64, HexError> {
        let p = self.center(cell)?;
        let ring = self.boundary(cell)?;
        Ok(polygon_area(p, &ring))
    }
    pub fn point_to_cell(&mut self, p: Vec3, w: u8) -> Result<HexCell, HexError> {
        self.grid.cell_count(w)?;
        let p = inverse_project(p)?;
        let face = self.grid.locate_base_face(p)?;
        let mut current = u64::from(self.grid.base().faces()[face as usize][0]);
        for level in 0..=w {
            // Retained old sites seed each level; a Delaunay graph has no
            // nonglobal local minima of distance to a spherical query point.
            let mut steps = 0;
            loop {
                steps += 1;
                if steps > self.budget {
                    return Err(HexError::ResourceLimit);
                }
                let mut best = current;
                let mut d = (p - self.site(current, level)?).length_squared();
                for n in self.grid.neighbors(HexCell {
                    resolution: level,
                    vertex: current,
                })? {
                    let nd = (p - self.site(n.vertex, level)?).length_squared();
                    if nd < d {
                        best = n.vertex;
                        d = nd
                    }
                }
                if best == current {
                    break;
                }
                current = best;
            }
        }
        // Fixed-peak tie traversal cannot drift through a chain of tolerances.
        let peak = (p - self.site(current, w)?).length_squared();
        let tolerance = tie_tolerance(peak);
        let mut seen = BTreeSet::from([current]);
        let mut queue = VecDeque::from([current]);
        while let Some(v) = queue.pop_front() {
            for n in self.grid.neighbors(HexCell {
                resolution: w,
                vertex: v,
            })? {
                let d = (p - self.site(n.vertex, w)?).length_squared();
                if (d - peak).abs() <= tolerance && seen.insert(n.vertex) {
                    queue.push_back(n.vertex)
                }
            }
        }
        let result = HexCell {
            resolution: w,
            vertex: *seen.first().unwrap(),
        };
        self.boundary(result)?;
        Ok(result)
    }
}

fn polygon_area(p: Vec3, ring: &[Vec3]) -> f64 {
    (0..ring.len())
        .map(|i| signed_triangle_area([p, ring[i], ring[(i + 1) % ring.len()]]))
        .sum()
}

/// Solve perpendicular-bisector equations in a tangent frame. Chord squared
/// lengths supply 1-cos(theta) without subtracting nearly equal dot products.
pub fn circumcenter([a, b, c]: [Vec3; 3]) -> Result<Vec3, HexError> {
    let u = b - a;
    let v = c - a;
    let e = (u - a * a.dot(u)).normalize();
    let f = a.cross(e).normalize();
    let (u1, u2, v1, v2) = (u.dot(e), u.dot(f), v.dot(e), v.dot(f));
    let det = u1 * v2 - u2 * v1;
    if !det.is_finite() || det <= 0.0 {
        return Err(HexError::NotDelaunay);
    }
    let (r, s) = (u.length_squared() / 2.0, v.length_squared() / 2.0);
    let x = (r * v2 - s * u2) / det;
    let y = (u1 * s - v1 * r) / det;
    let result = (a + x * e + y * f).normalize();
    if !result.is_finite() {
        return Err(HexError::NotDelaunay);
    }
    Ok(result)
}
