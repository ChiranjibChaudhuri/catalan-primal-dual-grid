//! Closed, oriented triangular meshes radially embedded on the unit sphere.
use crate::Vec3;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub struct TriMesh {
    vertices: Vec<Vec3>,
    faces: Vec<[u32; 3]>,
    neighbors: Vec<[Option<u32>; 3]>,
}
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum MeshError {
    #[error("mesh is empty or exceeds u32 index capacity")]
    Empty,
    #[error("vertex index out of bounds")]
    BadVertexIndex,
    #[error("degenerate or duplicate face")]
    Degenerate,
    #[error("vertices must be finite unit vectors")]
    NotUnitSphere,
    #[error("face is inward or its plane meets the origin")]
    Inward,
    #[error("edge or vertex link is not an oriented closed manifold")]
    NonManifold,
    #[error("mesh is disconnected or does not embed a sphere")]
    NotSphere,
}
/// Signed area in steradians, for a minor-arc spherical triangle.
pub fn signed_triangle_area([a, b, c]: [Vec3; 3]) -> f64 {
    let u = b - a;
    let v = c - a;
    let w = c - b;
    let (u2, v2, w2) = (u.length_squared(), v.length_squared(), w.length_squared());
    let cross = if w2 >= u2 && w2 >= v2 {
        u.cross(v)
    } else if v2 >= u2 {
        u.cross(w)
    } else {
        v.cross(w)
    };
    2.0 * a.dot(cross).atan2(1.0 + a.dot(b) + b.dot(c) + c.dot(a))
}
impl TriMesh {
    pub fn new(vertices: Vec<Vec3>, faces: Vec<[u32; 3]>) -> Result<Self, MeshError> {
        if faces.is_empty() || vertices.len() > u32::MAX as usize || faces.len() > u32::MAX as usize
        {
            return Err(MeshError::Empty);
        }
        if vertices
            .iter()
            .any(|v| !v.is_finite() || (v.length() - 1.0).abs() > 1e-12)
        {
            return Err(MeshError::NotUnitSphere);
        }
        type EdgeUses = BTreeMap<(u32, u32), Vec<(usize, usize, bool)>>;
        let mut edges: EdgeUses = BTreeMap::new();
        let mut seen = BTreeSet::new();
        let mut incident = vec![Vec::new(); vertices.len()];
        for (fi, f) in faces.iter().enumerate() {
            if f.iter().any(|&i| i as usize >= vertices.len()) {
                return Err(MeshError::BadVertexIndex);
            }
            let mut key = *f;
            key.sort();
            if key[0] == key[1] || key[1] == key[2] || !seen.insert(key) {
                return Err(MeshError::Degenerate);
            }
            let [a, b, c] = f.map(|i| vertices[i as usize]);
            let normal = (b - a).cross(c - a);
            if normal.length_squared() < 1e-28 {
                return Err(MeshError::Degenerate);
            }
            if normal.dot(a) <= 1e-14 * normal.length() {
                return Err(MeshError::Inward);
            }
            for &v in f {
                incident[v as usize].push(fi);
            }
            for (ei, (x, y)) in [(f[1], f[2]), (f[2], f[0]), (f[0], f[1])]
                .into_iter()
                .enumerate()
            {
                edges
                    .entry((x.min(y), x.max(y)))
                    .or_default()
                    .push((fi, ei, x < y));
            }
        }
        if edges.values().any(|e| e.len() != 2 || e[0].2 == e[1].2) {
            return Err(MeshError::NonManifold);
        }
        if incident.iter().any(Vec::is_empty)
            || vertices.len() as i64 - edges.len() as i64 + faces.len() as i64 != 2
        {
            return Err(MeshError::NotSphere);
        }
        let mut neighbors = vec![[None; 3]; faces.len()];
        for e in edges.values() {
            neighbors[e[0].0][e[0].1] = Some(e[1].0 as u32);
            neighbors[e[1].0][e[1].1] = Some(e[0].0 as u32);
        }
        let mut visited = vec![false; faces.len()];
        let mut stack = vec![0];
        visited[0] = true;
        while let Some(f) = stack.pop() {
            for n in neighbors[f].into_iter().flatten() {
                if !visited[n as usize] {
                    visited[n as usize] = true;
                    stack.push(n as usize);
                }
            }
        }
        if visited.iter().any(|v| !*v) {
            return Err(MeshError::NotSphere);
        }
        // Each vertex link must be one cycle, not several disjoint fans.
        for (v, fan) in incident.iter().enumerate() {
            let start = fan[0];
            let mut current = start;
            let mut steps = 0;
            loop {
                steps += 1;
                let axis = faces[current]
                    .iter()
                    .position(|&i| i as usize == v)
                    .unwrap();
                current = neighbors[current][(axis + 1) % 3].unwrap() as usize;
                if current == start {
                    break;
                }
                if steps > fan.len() {
                    return Err(MeshError::NonManifold);
                }
            }
            if steps != fan.len() {
                return Err(MeshError::NonManifold);
            }
        }
        let mesh = Self {
            vertices,
            faces,
            neighbors,
        };
        if (mesh.area() - 4.0 * std::f64::consts::PI).abs() > 1e-9 {
            return Err(MeshError::NotSphere);
        }
        Ok(mesh)
    }
    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }
    pub fn faces(&self) -> &[[u32; 3]] {
        &self.faces
    }
    /// Slot i is the adjacent face across the edge opposite local vertex i.
    pub fn neighbors(&self) -> &[[Option<u32>; 3]] {
        &self.neighbors
    }
    pub fn face_vertices(&self, face: u32) -> Option<[Vec3; 3]> {
        self.faces
            .get(face as usize)
            .map(|f| f.map(|i| self.vertices[i as usize]))
    }
    pub fn area(&self) -> f64 {
        let (mut sum, mut correction) = (0.0, 0.0);
        for f in &self.faces {
            let x = signed_triangle_area(f.map(|i| self.vertices[i as usize])) - correction;
            let t = sum + x;
            correction = (t - sum) - x;
            sum = t;
        }
        sum
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn signed_triangle_area_preserves_precision_and_sign_on_slender_triangles() {
        // Exact axis-aligned slender triangle: area = atan(eps).
        let eps = 1e-12;
        let exact = signed_triangle_area([Vec3::X, Vec3::Y, (Vec3::Y + Vec3::Z * eps).normalize()]);
        assert!((exact - eps.atan()).abs() / eps < 1e-14);

        // Rotated slender triangle with O(1e-14) short edge c - b: old (b-a)x(c-a)
        // suffered ~O(eps_mach / 1e-14) ~ 2% cancellation error, whereas crossing
        // the two shortest edges retains full relative precision across all cyclic
        // permutations and exact negation under reversal.
        let rot = glam::DQuat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.731);
        let a = rot * Vec3::X;
        let b = rot * Vec3::Y;
        let c = (b + (rot * Vec3::Z) * 1e-14).normalize();
        let area_abc = signed_triangle_area([a, b, c]);
        let area_bca = signed_triangle_area([b, c, a]);
        let area_cab = signed_triangle_area([c, a, b]);
        let area_rev = signed_triangle_area([a, c, b]);
        assert!(area_abc > 0.0);
        assert!(
            (area_abc - area_bca).abs() / area_abc < 1e-14,
            "cyclic mismatch: {area_abc:e} vs {area_bca:e}"
        );
        assert!(
            (area_abc - area_cab).abs() / area_abc < 1e-14,
            "cyclic mismatch: {area_abc:e} vs {area_cab:e}"
        );
        assert!((area_abc + area_rev).abs() / area_abc < 1e-14);
        // Compare against naive cancellation-prone (b-a).cross(c-a) to confirm
        // we match the short-edge reference to machine precision.
        let ref_area = 2.0
            * a.dot((b - a).cross(c - b))
                .atan2(1.0 + a.dot(b) + b.dot(c) + c.dot(a));
        assert!((area_abc - ref_area).abs() / ref_area < 1e-15);
    }
}
