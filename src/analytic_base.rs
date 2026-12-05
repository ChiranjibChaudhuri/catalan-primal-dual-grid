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
pub fn slice_dice_inverse(vertices: [Vec3; 3], bary: [f64; 3]) -> Result<Vec3, BaseError> {
    SliceDiceFrame::new(vertices)?.inverse(bary)
}

/// Forward vertex-oriented slice-and-dice equal-area projection on a spherical
/// triangle. Inverts `slice_dice_inverse` in closed form for a point on (or
/// within numerical tolerance of) the spherical triangle `[B, A, C]`.
///
/// The containment tolerances are absolute (about `1e-9`) and assume faces with
/// edges of roughly `1e-5` rad or longer, as all shipped base faces are. On much
/// smaller faces the relative rounding error of the chord ratios exceeds them,
/// so boundary points, including points that `slice_dice_inverse` produced on
/// the same face, may be rejected with `InvalidCoordinate`.
pub fn slice_dice_forward(vertices: [Vec3; 3], point: Vec3) -> Result<[f64; 3], BaseError> {
    SliceDiceFrame::new(vertices)?.forward(point)
}

/// Triangle-dependent constants, validated once for an immutable root face.
/// Keep the arithmetic order identical to the public historical map.
#[derive(Clone, Debug)]
pub(crate) struct SliceDiceFrame {
    b: Vec3,
    a: Vec3,
    u: Vec3,
    unit_normal: Vec3,
    det: f64,
    half_area: f64,
    ac_angle: f64,
    ab_squared: f64,
}
impl SliceDiceFrame {
    pub(crate) fn new(vertices: [Vec3; 3]) -> Result<Self, BaseError> {
        if vertices
            .iter()
            .any(|v| !v.is_finite() || (v.length() - 1.0).abs() > 1e-12)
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
        Ok(Self {
            b,
            a,
            u: unit_normal.cross(a),
            unit_normal,
            det,
            half_area,
            ac_angle: cross.atan2(ac),
            ab_squared: (a + b).length_squared(),
        })
    }
    pub(crate) fn inverse(&self, mut bary: [f64; 3]) -> Result<Vec3, BaseError> {
        if bary.iter().any(|x| !x.is_finite() || *x < 0.0 || *x > 1.0)
            || (bary.iter().sum::<f64>() - 1.0).abs() > 1e-12
        {
            return Err(BaseError::InvalidCoordinate);
        }
        let Self {
            b,
            a,
            u,
            unit_normal: _,
            det,
            half_area,
            ac_angle,
            ab_squared,
        } = *self;
        let sum = bary.iter().sum::<f64>();
        for v in &mut bary {
            *v /= sum;
        }
        let s = bary[1] + bary[2];
        if s == 0.0 {
            return Ok(b);
        }
        let m = bary[2] / s;
        let t = if m == 0.0 {
            0.0
        } else if m == 1.0 {
            ac_angle
        } else {
            let ratio = (m * half_area).tan() / det;
            2.0 * (ratio * ab_squared * 0.5).atan2(1.0 - ratio * b.dot(u))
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

    pub(crate) fn forward(&self, point: Vec3) -> Result<[f64; 3], BaseError> {
        if !point.is_finite() || (point.length() - 1.0).abs() > 1e-12 {
            return Err(BaseError::InvalidCoordinate);
        }
        let p = point.normalize();
        let b = self.b;
        let dp = p - b;
        let bp_chord = dp.length();
        if bp_chord <= 1e-15 {
            return Ok([1.0, 0.0, 0.0]);
        }
        let radial = if b.dot(p) >= 0.0 {
            dp - b * b.dot(dp)
        } else {
            p - b * b.dot(p)
        };
        let radial_len = radial.length();
        if radial_len <= 1e-15 {
            return if b.dot(p) > 0.0 {
                Ok([1.0, 0.0, 0.0])
            } else {
                Err(BaseError::InvalidCoordinate)
            };
        }
        let t_dir = radial / radial_len;
        let bn = b.dot(self.unit_normal);
        let tn = t_dir.dot(self.unit_normal);
        let sign = if bn >= 0.0 { 1.0 } else { -1.0 };
        let d_raw = t_dir * (bn * sign) - b * (tn * sign);
        let d_len = d_raw.length();
        if !d_len.is_finite() || d_len <= 1e-15 {
            return Err(BaseError::InvalidCoordinate);
        }
        let d = d_raw / d_len;
        let t = d.dot(self.u).atan2(d.dot(self.a));
        if !t.is_finite() {
            return Err(BaseError::InvalidCoordinate);
        }
        let (t, d) = if t < -1e-9 || t > self.ac_angle + 1e-9 {
            let tol = 1e-9;
            let c = (self.a * self.ac_angle.cos() + self.u * self.ac_angle.sin()).normalize();
            let ba_cross = b.cross(if b.dot(self.a) >= 0.0 {
                self.a - b
            } else {
                self.a + b
            });
            let bc_cross = (if b.dot(c) >= 0.0 { c - b } else { c + b }).cross(b);
            let n_ba = (ba_cross * sign).normalize();
            let n_bc = (bc_cross * sign).normalize();
            let t_a = (if b.dot(self.a) >= 0.0 {
                let da = self.a - b;
                da - b * b.dot(da)
            } else {
                self.a - b * b.dot(self.a)
            })
            .normalize();
            let t_c = (if b.dot(c) >= 0.0 {
                let dc = c - b;
                dc - b * b.dot(dc)
            } else {
                c - b * b.dot(c)
            })
            .normalize();
            let dist_ba = if radial.dot(t_a) > 0.0 {
                radial.dot(n_ba).abs()
            } else {
                bp_chord
            };
            let dist_bc = if radial.dot(t_c) > 0.0 {
                radial.dot(n_bc).abs()
            } else {
                bp_chord
            };
            let min_dist = dist_ba.min(dist_bc).min(bp_chord);
            if !min_dist.is_finite() || min_dist > tol {
                return Err(BaseError::InvalidCoordinate);
            }
            if bp_chord <= tol
                && (t < -std::f64::consts::FRAC_PI_2
                    || t > self.ac_angle + std::f64::consts::FRAC_PI_2
                    || (radial.dot(t_a) <= 0.0 && radial.dot(t_c) <= 0.0))
            {
                return Ok([1.0, 0.0, 0.0]);
            }
            if dist_ba <= dist_bc {
                (0.0, self.a)
            } else {
                (self.ac_angle, c)
            }
        } else {
            let tc = t.clamp(0.0, self.ac_angle);
            let dc = if tc == 0.0 {
                self.a
            } else if tc == self.ac_angle {
                (self.a * self.ac_angle.cos() + self.u * self.ac_angle.sin()).normalize()
            } else {
                d
            };
            (tc, dc)
        };
        let m = if t == 0.0 {
            0.0
        } else if t == self.ac_angle {
            1.0
        } else {
            let (st, ct) = (0.5 * t).sin_cos();
            let area = (self.det * st).atan2(0.5 * self.ab_squared * ct + b.dot(self.u) * st);
            (area / self.half_area).clamp(0.0, 1.0)
        };
        let bd_chord = (d - b).length();
        if !bd_chord.is_finite() || bd_chord <= 1e-15 {
            return Err(BaseError::InvalidCoordinate);
        }
        let s = bp_chord / bd_chord;
        if !s.is_finite() || s < -1e-9 || s > 1.0 + 1e-9 {
            return Err(BaseError::InvalidCoordinate);
        }
        let s = s.clamp(0.0, 1.0);
        let bary = [1.0 - s, s * (1.0 - m), s * m];
        if bary.iter().any(|x| !x.is_finite()) {
            return Err(BaseError::InvalidCoordinate);
        }
        Ok(bary)
    }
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
        let frame = SliceDiceFrame::new(points)?;
        let mut vertex = |i: u32, j: u32| -> Result<u32, BaseError> {
            let nums = [frequency - i - j, i, j];
            let mut key: Vec<_> = order
                .into_iter()
                .zip(nums)
                .filter(|(_, w)| *w > 0)
                .collect();
            key.sort_unstable();
            let p = frame.inverse(nums.map(|x| f64::from(x) / f64::from(frequency)))?;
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
    let vertices = vertices.map(Vec3::normalize);
    let [a, b, c] = vertices;
    let normal = (b - a).cross(c - a);
    if normal.length_squared() < 1e-28 || normal.dot(a).abs() <= 1e-14 * normal.length() {
        return Err(BaseError::InvalidCoordinate);
    }
    let sum = bary.iter().sum::<f64>();
    for v in &mut bary {
        *v /= sum;
    }
    if let Some(i) = bary.iter().position(|&x| x == 1.0) {
        return Ok(vertices[i]);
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

#[cfg(test)]
mod prepared_slice_tests {
    use super::*;

    // Independent pre-optimization arithmetic. Catches reordered products,
    // altered normalization, endpoint drift and weakened error checks.
    fn historical_slice_dice_inverse(
        vertices: [Vec3; 3],
        mut bary: [f64; 3],
    ) -> Result<Vec3, BaseError> {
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

    fn compare(vertices: [Vec3; 3], bary: [f64; 3]) {
        let old = historical_slice_dice_inverse(vertices, bary);
        let new = SliceDiceFrame::new(vertices).and_then(|frame| frame.inverse(bary));
        match (old, new) {
            (Ok(a), Ok(b)) => assert_eq!(
                a.to_array().map(f64::to_bits),
                b.to_array().map(f64::to_bits),
                "{vertices:?} {bary:?}"
            ),
            (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
            other => panic!("{vertices:?} {bary:?}: {other:?}"),
        }
    }
    #[test]
    fn prepared_slice_frames_preserve_all_root_face_bits_and_rotations() {
        let mesh = pentakis_seed().unwrap();
        let rotation = glam::DQuat::from_axis_angle(Vec3::new(1., 2., 3.).normalize(), 0.731);
        for face in mesh.faces() {
            let apex = face.iter().position(|&v| v < 12).unwrap();
            let points = std::array::from_fn(|i| mesh.vertices()[face[(apex + i) % 3] as usize]);
            for vertices in [
                points,
                points.map(|v| rotation * v),
                points.map(|v| v * (1.0 + 2e-13)),
            ] {
                for denominator in [1, 3, 7, 16] {
                    for a in 0..=denominator {
                        for c in 0..=denominator - a {
                            let x = a as f64 / denominator as f64;
                            let y = c as f64 / denominator as f64;
                            compare(vertices, [1.0 - x - y, x, y]);
                        }
                    }
                }
                compare(vertices, [0.2, 0.3, 0.5 + 5e-13]);
            }
        }
    }
    #[test]
    fn prepared_slice_frames_retain_historical_domain_and_barycentric_errors() {
        let [b, a, c] = [Vec3::Z, Vec3::X, Vec3::Y];
        let vertices = [b, a, c];
        for bary in [
            [-0.1, 0.3, 0.8],
            [0., 0., 0.],
            [f64::NAN, 0., 1.],
            [f64::INFINITY, 0., 1.],
            [1.1, -0.1, 0.],
            [0.2, 0.3, 0.5 + 2e-12],
        ] {
            compare(vertices, bary);
        }
        for vertices in [
            [Vec3::ZERO, a, c],
            [b, a, -a],
            [a, a, c],
            [b * 1.01, a, c],
            [b, Vec3::new(f64::NAN, 0., 0.), c],
            [(a + c + Vec3::Z * 1e-12).normalize(), a, c],
        ] {
            compare(vertices, [0.5, 0.25, 0.25]);
            compare(vertices, [1., 0., 0.]);
        }
        for edge in [1e-7, 1e-5, 1e-3] {
            let vertices = [
                Vec3::Z,
                (Vec3::Z + Vec3::X * edge).normalize(),
                (Vec3::Z + Vec3::Y * edge).normalize(),
            ];
            for bary in [[0., 0.63, 0.37], [0.3, 0.2, 0.5], [1., 0., 0.]] {
                compare(vertices, bary);
            }
        }
    }

    #[test]
    fn warp_triangle_normalizes_vertices_and_checks_corner_after_bary_normalization() {
        let base = [Vec3::X, Vec3::Y, Vec3::Z];
        let scaled = base.map(|v| v * (1.0 + 5e-13));
        let corner = warp_triangle(scaled, [1.0, 0.0, 0.0]).unwrap();
        assert!((corner.length() - 1.0).abs() < 1e-15);
        assert!((corner - Vec3::X).length() < 1e-15);

        // [1.0, 5e-13, 0.0] sums within 1e-12 of 1.0 and must NOT discard the 5e-13 weight.
        let shifted = warp_triangle(base, [1.0, 5e-13, 0.0]).unwrap();
        assert!(
            (shifted - Vec3::X).length() > 1e-13,
            "corner fast path ignored nonzero weight"
        );

        // [1.0 - 5e-13, 0.0, 0.0] normalizes to [1.0, 0.0, 0.0] and returns exact unit vertex.
        let exact = warp_triangle(scaled, [1.0 - 5e-13, 0.0, 0.0]).unwrap();
        assert_eq!(exact, Vec3::X);
    }
}
