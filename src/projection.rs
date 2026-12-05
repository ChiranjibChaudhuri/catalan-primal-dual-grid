//! Radial piecewise gnomonic projection and planar barycentric coordinates.
use crate::{Vec3, mesh::TriMesh};
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ProjectionError {
    #[error("face index out of bounds")]
    BadFace,
    #[error("direction meets or exceeds the face horizon")]
    Horizon,
    #[error("direction is zero or nonfinite")]
    InvalidDirection,
    #[error("computed barycentric coordinates are not finite")]
    NonFiniteCoordinates,
}
/// Normalize without overflow or underflow for finite nonzero input.
pub fn inverse_project(p: Vec3) -> Result<Vec3, ProjectionError> {
    let scale = p.abs().max_element();
    if !p.is_finite() || scale == 0.0 {
        return Err(ProjectionError::InvalidDirection);
    }
    Ok((p / scale).normalize())
}
pub fn project_to_face(mesh: &TriMesh, face: u32, p: Vec3) -> Result<Vec3, ProjectionError> {
    let [a, b, c] = mesh.face_vertices(face).ok_or(ProjectionError::BadFace)?;
    let p = inverse_project(p)?;
    let normal = (b - a).cross(c - a);
    let den = p.dot(normal);
    if den <= 0.0 {
        return Err(ProjectionError::Horizon);
    }
    let q = p * (a.dot(normal) / den);
    if !q.is_finite() {
        return Err(ProjectionError::Horizon);
    }
    Ok(q)
}
/// Coordinates of a planar point; off-plane points are rejected.
pub fn barycentric(mesh: &TriMesh, face: u32, p: Vec3) -> Result<[f64; 3], ProjectionError> {
    let [a, b, c] = mesh.face_vertices(face).ok_or(ProjectionError::BadFace)?;
    if !p.is_finite() {
        return Err(ProjectionError::InvalidDirection);
    }
    let n = (b - a).cross(c - a);
    let length = n.length();
    let unit = n / length;
    let scale = p.abs().max_element().max(1.0);
    let delta = p / scale - a / scale;
    if delta.dot(unit).abs() > 1e-12 {
        return Err(ProjectionError::Horizon);
    }
    let beta = delta.cross(c - a).dot(unit) / length * scale;
    let gamma = (b - a).cross(delta).dot(unit) / length * scale;
    let bary = [1.0 - beta - gamma, beta, gamma];
    if bary.iter().any(|x| !x.is_finite()) {
        return Err(ProjectionError::NonFiniteCoordinates);
    }
    Ok(bary)
}
