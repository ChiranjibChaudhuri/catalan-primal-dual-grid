//! Paper-reference and experimental low-distortion spherical base construction.
//!
//! `paper_pentakis_base` uses the paper's slice-and-dice preprocessing.
//! `pentakis_base` is an alternative with coefficients selected for low observed
//! area variation, not an optimality theorem.
use crate::{
    Vec3,
    hex_a3::{HexA3, HexError},
    mesh::{MeshError, TriMesh},
    polyhedra::icosahedron,
};
use std::collections::BTreeMap;

#[derive(Debug, thiserror::Error)]
pub enum BaseError {
    #[error("frequency must be positive")]
    InvalidFrequency,
    #[error("invalid spherical triangle or barycentric coordinate")]
    InvalidCoordinate,
    #[error("base face count exceeds the specified budget or index capacity")]
    ResourceLimit,
    #[error(transparent)]
    Mesh(#[from] MeshError),
    #[error(transparent)]
    Hex(#[from] HexError),
}

/// Invert the vertex-oriented slice-and-dice equal-area projection on a
/// spherical triangle. The first corner is its slicing vertex B; the second
/// and third are A and C. Barycentric coordinates use that same order.
/// The spherical slice BAD has area `m * area(BAC)`, while the squared
/// chord distance from B is the squared planar radial fraction times BD².
/// See Hall et al. (2020), sections 3.3–3.4. Accepted near-unit inputs are
/// normalized. Nearly antipodal edges and slicing vertices within 1e-10
/// radians of the opposite edge's great circle are rejected as ill-conditioned.
pub fn slice_dice_inverse(vertices: [Vec3; 3], mut bary: [f64; 3]) -> Result<Vec3, BaseError> {
    if vertices
        .iter()
        .any(|v| !v.is_finite() || (v.length() - 1.0).abs() > 1e-12)
        || bary.iter().any(|x| !x.is_finite() || *x < 0.0 || *x > 1.0)
        || (bary.iter().sum::<f64>() - 1.0).abs() > 1e-12
    {
        return Err(BaseError::InvalidCoordinate);
    }
    let [b, a, c] = vertices.map(Vec3::normalize);
    let ac = a.dot(c).clamp(-1.0, 1.0);
    let edge_normal = a.cross(if ac >= 0.0 { c - a } else { c + a });
    let cross = edge_normal.length();
    if cross < 1e-14 {
        return Err(BaseError::InvalidCoordinate);
    }
    let unit_normal = edge_normal / cross;
    let offset = if (b - a).length_squared() <= (b - c).length_squared() {
        b - a
    } else {
        b - c
    };
    let det = offset.dot(unit_normal).abs();
    // Use the same determinant for the spherical area and its inversion.
    // Independent cancellation-prone forms disagree badly on thin faces.
    let opposite_sum = a + c;
    let denominator = opposite_sum.length_squared() + offset.dot(opposite_sum);
    let half_area = (det * cross).atan2(denominator);
    let total = 2.0 * half_area;
    if total < 1e-14
        || total >= std::f64::consts::PI
        || ac <= -1.0 + 1e-8
        || b.dot(a) <= -1.0 + 1e-8
        || b.dot(c) <= -1.0 + 1e-8
        || det <= 1e-10
    {
        return Err(BaseError::InvalidCoordinate);
    }
    let sum = bary.iter().sum::<f64>();
    for v in &mut bary {
        *v /= sum;
    }
    let s = bary[1] + bary[2];
    if s == 0.0 {
        return Ok(b);
    }
    let m = bary[2] / s;
    let u = unit_normal.cross(a);
    let ac_angle = cross.atan2(ac);
    let t = if m == 0.0 {
        0.0
    } else if m == 1.0 {
        ac_angle
    } else {
        let ratio = (m * half_area).tan() / det;
        2.0 * (ratio * (a + b).length_squared() * 0.5).atan2(1.0 - ratio * b.dot(u))
    };
    if !t.is_finite() || t < -64.0 * f64::EPSILON || t > ac_angle + 64.0 * f64::EPSILON {
        return Err(BaseError::InvalidCoordinate);
    }
    let t = t.clamp(0.0, ac_angle);
    let d = (a * t.cos() + u * t.sin()).normalize();
    let angle = b.cross(d).length().atan2(b.dot(d));
    if angle < 1e-14 || angle >= std::f64::consts::PI - 1e-14 {
        return Err(BaseError::InvalidCoordinate);
    }
    let x = 2.0 * (s * (0.5 * angle).sin()).clamp(0.0, 1.0).asin();
    let p = (b * (angle - x).sin() + d * x.sin()).normalize();
    if !p.is_finite() {
        return Err(BaseError::InvalidCoordinate);
    }
    Ok(p)
}

/// Original unrefined pentakis dodecahedral seed: 32 vertices, 60 triangles.
/// Keep its pre-projection coordinates for direct level-indexed slice-and-dice.
pub fn pentakis_seed() -> Result<TriMesh, BaseError> {
    Ok(HexA3::new(icosahedron())?
        .materialize(1, 32)?
        .primal_mesh()
        .clone())
}

/// Construct the paper's P R^k M_s base: refine each planar pentakis face
/// k times, then inverse-map its vertices with slice-and-dice and join them
/// by great-circle edges. All base faces and vertices are budget checked.
pub fn paper_pentakis_base(refinements: u8, max_faces: usize) -> Result<TriMesh, BaseError> {
    let frequency = 1u32
        .checked_shl(refinements.into())
        .ok_or(BaseError::ResourceLimit)?;
    let nf = 60u64
        .checked_mul(u64::from(frequency).pow(2))
        .ok_or(BaseError::ResourceLimit)?;
    if nf > max_faces as u64 || nf > u32::MAX as u64 || nf / 2 + 2 > u32::MAX as u64 {
        return Err(BaseError::ResourceLimit);
    }
    let seed = pentakis_seed()?;
    let mut vertices: Vec<Vec3> = Vec::with_capacity(nf as usize / 2 + 2);
    let mut faces = Vec::with_capacity(nf as usize);
    let mut index = BTreeMap::<Vec<(u32, u32)>, u32>::new();
    for &triangle in seed.faces() {
        let apex = triangle
            .iter()
            .position(|&v| v < 12)
            .ok_or(BaseError::InvalidCoordinate)?;
        let order = [
            triangle[apex],
            triangle[(apex + 1) % 3],
            triangle[(apex + 2) % 3],
        ];
        let points = order.map(|v| seed.vertices()[v as usize]);
        let mut vertex = |i: u32, j: u32| -> Result<u32, BaseError> {
            let nums = [frequency - i - j, i, j];
            let mut key: Vec<_> = order
                .into_iter()
                .zip(nums)
                .filter(|(_, w)| *w > 0)
                .collect();
            key.sort_unstable();
            let p = slice_dice_inverse(points, nums.map(|x| f64::from(x) / f64::from(frequency)))?;
            if let Some(&id) = index.get(&key) {
                if (vertices[id as usize] - p).length() > 1e-12 {
                    return Err(BaseError::InvalidCoordinate);
                }
                return Ok(id);
            }
            let id = u32::try_from(vertices.len()).map_err(|_| BaseError::ResourceLimit)?;
            vertices.push(p);
            index.insert(key, id);
            Ok(id)
        };
        for i in 0..frequency {
            for j in 0..frequency - i {
                faces.push([vertex(i, j)?, vertex(i + 1, j)?, vertex(i, j + 1)?]);
                if i + j < frequency - 1 {
                    faces.push([vertex(i + 1, j)?, vertex(i + 1, j + 1)?, vertex(i, j + 1)?]);
                }
            }
        }
    }
    Ok(TriMesh::new(vertices, faces)?)
}

/// An analytic permutation-equivariant mapping from planar barycentrics to
/// the sphere. At an edge its expression depends only on the two endpoints,
/// so independently parameterized adjacent faces agree on their common edge.
pub fn warp_triangle(vertices: [Vec3; 3], mut bary: [f64; 3]) -> Result<Vec3, BaseError> {
    if vertices
        .iter()
        .any(|v| !v.is_finite() || (v.length() - 1.0).abs() > 1e-12)
        || bary.iter().any(|x| !x.is_finite() || *x < 0.0 || *x > 1.0)
        || (bary.iter().sum::<f64>() - 1.0).abs() > 1e-12
    {
        return Err(BaseError::InvalidCoordinate);
    }
    let [a, b, c] = vertices;
    let normal = (b - a).cross(c - a);
    if normal.length_squared() < 1e-28 || normal.dot(a).abs() <= 1e-14 * normal.length() {
        return Err(BaseError::InvalidCoordinate);
    }
    if let Some(i) = bary.iter().position(|&x| x == 1.0) {
        return Ok(vertices[i]);
    }
    let sum = bary.iter().sum::<f64>();
    for v in &mut bary {
        *v /= sum;
    }
    let q = a * bary[0] + b * bary[1] + c * bary[2];
    let q2 = q.length_squared();
    let mut weights = [0.; 3];
    for i in 0..3 {
        let d = vertices[i].dot(q) - q2;
        weights[i] = bary[i] * (0.03 * bary[i] - 0.54 * d).exp();
    }
    let point = a * weights[0] + b * weights[1] + c * weights[2];
    if !point.is_finite() || point.length_squared() == 0.0 {
        return Err(BaseError::InvalidCoordinate);
    }
    Ok(point.normalize())
}

/// Build a geodesic mesh with 60 * frequency^2 faces and 12 degree-five
/// vertices. `max_faces` is checked before allocating the refined mesh.
pub fn pentakis_base(frequency: u32, max_faces: usize) -> Result<TriMesh, BaseError> {
    if frequency == 0 {
        return Err(BaseError::InvalidFrequency);
    }
    let nf = 60u64
        .checked_mul(
            u64::from(frequency)
                .checked_mul(u64::from(frequency))
                .ok_or(BaseError::ResourceLimit)?,
        )
        .ok_or(BaseError::ResourceLimit)?;
    if nf > max_faces as u64 || nf > u32::MAX as u64 || nf / 2 + 2 > u32::MAX as u64 {
        return Err(BaseError::ResourceLimit);
    }
    let seed = HexA3::new(icosahedron())?
        .materialize(1, 32)?
        .primal_mesh()
        .clone();
    let mut vertices = Vec::with_capacity(nf as usize / 2 + 2);
    let mut faces = Vec::with_capacity(nf as usize);
    let mut index = BTreeMap::<Vec<(u32, u32)>, u32>::new();
    for &triangle in seed.faces() {
        let points = triangle.map(|v| seed.vertices()[v as usize]);
        let mut vertex = |i: u32, j: u32| -> Result<u32, BaseError> {
            let numerators = [frequency - i - j, i, j];
            let mut key: Vec<_> = triangle
                .into_iter()
                .zip(numerators)
                .filter(|(_, w)| *w > 0)
                .collect();
            key.sort_unstable();
            if let Some(&id) = index.get(&key) {
                return Ok(id);
            }
            let bary = numerators.map(|x| f64::from(x) / f64::from(frequency));
            let point = warp_triangle(points, bary)?;
            let id = u32::try_from(vertices.len()).map_err(|_| BaseError::ResourceLimit)?;
            vertices.push(point);
            index.insert(key, id);
            Ok(id)
        };
        for i in 0..frequency {
            for j in 0..frequency - i {
                faces.push([vertex(i, j)?, vertex(i + 1, j)?, vertex(i, j + 1)?]);
                if i + j < frequency - 1 {
                    faces.push([vertex(i + 1, j)?, vertex(i + 1, j + 1)?, vertex(i, j + 1)?]);
                }
            }
        }
    }
    let mesh = TriMesh::new(vertices, faces)?;
    HexA3::new(mesh.clone())?.validate_base_delaunay()?;
    Ok(mesh)
}
