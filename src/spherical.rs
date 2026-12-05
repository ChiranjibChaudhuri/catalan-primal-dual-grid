//! Convex minor-arc polygons in an open spherical hemisphere.
use crate::{Vec3, mesh::signed_triangle_area, projection::inverse_project};
use std::collections::HashSet;
use std::f64::consts::{PI, TAU};

#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error(
    "invalid, degenerate, nonconvex, non-hemispherical, or numerically ill-conditioned spherical polygon"
)]
pub struct PolygonError;

#[derive(Clone, Debug)]
pub struct SphericalPolygon {
    vertices: Vec<Vec3>,
    center: Vec3,
}

/// Cancellation-free unnormalized great-circle normal `a x b` for unit directions.
pub fn edge_normal(a: Vec3, b: Vec3) -> Vec3 {
    a.cross(if a.dot(b) >= 0.0 { b - a } else { b + a })
}

/// Normalized sum of the unit edge normals of a vertex ring, oriented so that
/// every vertex lies strictly on its positive side; `None` if no such sign exists.
fn edge_normal_center(vertices: &[Vec3]) -> Option<Vec3> {
    let n = vertices.len();
    let mut sum = Vec3::ZERO;
    for i in 0..n {
        sum += edge_normal(vertices[i], vertices[(i + 1) % n]).try_normalize()?;
    }
    let center = inverse_project(sum).ok()?;
    if vertices.iter().all(|p| p.dot(center) > 0.0) {
        Some(center)
    } else if vertices.iter().all(|p| p.dot(center) < 0.0) {
        Some(-center)
    } else {
        None
    }
}

pub(crate) fn side(a: Vec3, b: Vec3, p: Vec3) -> f64 {
    if p == a || p == b {
        return 0.0;
    }
    let n = edge_normal(a, b);
    let len = n.length();
    if len == 0.0 {
        return 0.0;
    }
    let offset = if (p - a).length_squared() <= (p - b).length_squared() {
        p - a
    } else {
        p - b
    };
    (n / len).dot(offset)
}
fn tolerance(a: Vec3, p: Vec3) -> f64 {
    128.0 * f64::EPSILON * (p - a).length().max(1e-15)
}
pub fn angle(a: Vec3, b: Vec3) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    let la = a.length();
    let lb = b.length();
    let prod = la * lb;
    if prod.is_finite() && (1e-150..=1e150).contains(&prod) {
        2.0 * (b * la - a * lb).length().atan2((b * la + a * lb).length())
    } else {
        let (Ok(ua), Ok(ub)) = (inverse_project(a), inverse_project(b)) else {
            return 0.0;
        };
        2.0 * (ub - ua).length().atan2((ub + ua).length())
    }
}
pub fn on_arc(a: Vec3, b: Vec3, p: Vec3) -> bool {
    let (Ok(a), Ok(b), Ok(p)) = (inverse_project(a), inverse_project(b), inverse_project(p)) else {
        return false;
    };
    let tol = 128.0 * f64::EPSILON;
    side(a, b, p).abs() <= tol && angle(a, p) + angle(p, b) <= angle(a, b) + tol
}
pub fn interpolate(a: Vec3, b: Vec3, t: f64) -> Vec3 {
    let (Ok(a), Ok(b)) = (inverse_project(a), inverse_project(b)) else {
        return a.try_normalize().unwrap_or(a);
    };
    if !t.is_finite() {
        return a;
    }
    let theta = metric_angle(a, b);
    if theta < 1e-6 {
        return (a + (b - a) * t).try_normalize().unwrap_or(a);
    }
    if theta > PI - 1e-6 {
        let normal = inverse_project(edge_normal(a, b)).unwrap_or_else(|_| {
            let axis = if a.x.abs() <= a.y.abs() && a.x.abs() <= a.z.abs() {
                Vec3::X
            } else if a.y.abs() <= a.z.abs() {
                Vec3::Y
            } else {
                Vec3::Z
            };
            a.cross(axis).normalize()
        });
        let u = normal.cross(a).normalize();
        let (sin_wt, cos_wt) = (t * theta).sin_cos();
        return (a * cos_wt + u * sin_wt).normalize();
    }
    ((a * ((1.0 - t) * theta).sin() + b * (t * theta).sin()) / theta.sin())
        .try_normalize()
        .unwrap_or(a)
}
impl SphericalPolygon {
    pub fn new(points: Vec<Vec3>) -> Result<Self, PolygonError> {
        if points.len() < 3 || points.len() > 1_000_000 {
            return Err(PolygonError);
        }
        let vertices = points
            .into_iter()
            .map(|p| inverse_project(p).map_err(|_| PolygonError))
            .collect::<Result<Vec<_>, _>>()?;
        let center = inverse_project(vertices.iter().copied().sum()).map_err(|_| PolygonError)?;
        if vertices.iter().any(|p| p.dot(center) <= 0.0) {
            // The vertex mean can leave the hemisphere of a large convex polygon
            // with unevenly spaced vertices. The mean of the unit inward edge
            // normals lies inside any proper convex polygon, so retry with it.
            let center = edge_normal_center(&vertices).ok_or(PolygonError)?;
            return Self::with_center(vertices, center);
        }
        Self::with_center(vertices, center)
    }
    fn with_center(mut vertices: Vec<Vec3>, center: Vec3) -> Result<Self, PolygonError> {
        let area = raw_area(center, &vertices);
        if !area.is_finite() || area == 0.0 || area.abs() >= 2.0 * PI {
            return Err(PolygonError);
        }
        if area < 0.0 {
            vertices.reverse();
        }
        let n = vertices.len();
        if n <= 256 {
            for i in 0..n {
                if vertices[..i].contains(&vertices[i]) {
                    return Err(PolygonError);
                }
            }
        } else {
            let mut seen = HashSet::with_capacity(n);
            for &v in &vertices {
                let key = v
                    .to_array()
                    .map(|x| if x == 0.0 { 0.0_f64 } else { x }.to_bits());
                if !seen.insert(key) {
                    return Err(PolygonError);
                }
            }
        }
        let (e1, e2) = gnomonic_basis(center);
        let mut projected = Vec::with_capacity(n);
        for &p in &vertices {
            let d = p - center;
            let denom = p.dot(center);
            let u = [d.dot(e1) / denom, d.dot(e2) / denom];
            if !u[0].is_finite()
                || !u[1].is_finite()
                || u[0].abs().max(u[1].abs()) > 1e100
                || (u[0] == 0.0 && u[1] == 0.0)
            {
                return Err(PolygonError);
            }
            projected.push(u);
        }
        let mut sweep = 0.0;
        let mut sweep_c = 0.0;
        let mut turn = 0.0;
        let mut turn_c = 0.0;
        for i in 0..n {
            let prev = vertices[(i + n - 1) % n];
            let a = vertices[i];
            let b = vertices[(i + 1) % n];
            if angle(a, b) >= PI - 1e-12 || (a - b).length_squared() == 0.0 {
                return Err(PolygonError);
            }
            if side(prev, a, b) < -tolerance(a, b) {
                return Err(PolygonError);
            }
            let u_prev = projected[(i + n - 1) % n];
            let u = projected[i];
            let u_next = projected[(i + 1) % n];
            let ep = [u[0] - u_prev[0], u[1] - u_prev[1]];
            let ec = [u_next[0] - u[0], u_next[1] - u[1]];
            let ep_len = ep[0].hypot(ep[1]);
            let ec_len = ec[0].hypot(ec[1]);
            if !ep_len.is_finite() || ep_len == 0.0 || !ec_len.is_finite() || ec_len == 0.0 {
                return Err(PolygonError);
            }
            let cross = ep[0] * ec[1] - ep[1] * ec[0];
            let dot = ep[0] * ec[0] + ep[1] * ec[1];
            let alpha = cross.atan2(dot);
            if !alpha.is_finite() || alpha < -1e-9 || (cross <= 0.0 && dot < 0.0) {
                return Err(PolygonError);
            }
            let ty = alpha - turn_c;
            let tt = turn + ty;
            turn_c = (tt - turn) - ty;
            turn = tt;

            let radial_cross = u[0] * u_next[1] - u[1] * u_next[0];
            let radial_dot = u[0] * u_next[0] + u[1] * u_next[1];
            let dtheta = radial_cross.atan2(radial_dot);
            if !dtheta.is_finite()
                || radial_cross < 0.0
                || (radial_cross == 0.0 && radial_dot <= 0.0)
            {
                return Err(PolygonError);
            }
            let sy = dtheta - sweep_c;
            let st = sweep + sy;
            sweep_c = (st - sweep) - sy;
            sweep = st;
        }
        if (sweep - TAU).abs() > 1e-6 || (turn - TAU).abs() > 1e-6 {
            return Err(PolygonError);
        }
        Ok(Self { vertices, center })
    }
    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }
    pub fn center(&self) -> Vec3 {
        self.center
    }
    pub fn area(&self) -> f64 {
        raw_area(self.center, &self.vertices).abs()
    }
    /// Minor great-circle edge lengths in radians, in polygon order.
    pub fn edge_lengths(&self) -> Vec<f64> {
        self.vertices
            .iter()
            .enumerate()
            .map(|(i, &a)| metric_angle(a, self.vertices[(i + 1) % self.vertices.len()]))
            .collect()
    }
    pub fn perimeter(&self) -> f64 {
        self.edge_lengths().iter().sum()
    }
    /// Unit-sphere surface integral of position, M = integral_P x dA.
    /// Local offsets remove the telescoping O(edge-length) cancellation.
    /// Rejects unresolved slender polygons and moments whose direction is
    /// outside the polygon. This numerical guard is not an error bound.
    pub fn first_moment(&self) -> Result<Vec3, PolygonError> {
        let perimeter = self.perimeter();
        // A/L² is scale independent: regular tiny polygons remain supported,
        // while highly slender ones can lose their transverse moment to
        // cancellation in either edge-integral representation below.
        if !perimeter.is_finite()
            || perimeter <= 0.0
            || self.area() / perimeter / perimeter <= f64::EPSILON.sqrt()
        {
            return Err(PolygonError);
        }
        if self
            .vertices
            .iter()
            .any(|&p| (p - self.center).length_squared() > 0.0625)
        {
            // On large polygons, use bounded edge-normal terms. Splitting
            // theta/sin(theta) about c would be ill-conditioned near pi.
            let mut sum = Vec3::ZERO;
            let mut correction = Vec3::ZERO;
            for (i, &a) in self.vertices.iter().enumerate() {
                let b = self.vertices[(i + 1) % self.vertices.len()];
                let cross = edge_normal(a, b);
                let normal = inverse_project(cross).map_err(|_| PolygonError)?;
                let term = normal * (0.5 * metric_angle(a, b));
                let y = term - correction;
                let next = sum + y;
                correction = (next - sum) - y;
                sum = next;
            }
            return self.checked_moment(sum);
        }
        let mut edge_correction = Vec3::ZERO;
        let mut local_cross = Vec3::ZERO;
        for (i, &a) in self.vertices.iter().enumerate() {
            let b = self.vertices[(i + 1) % self.vertices.len()];
            let theta = metric_angle(a, b);
            let square = theta * theta;
            let g_minus_one = if theta < 0.25 {
                // sin(theta)/theta-1, avoiding a subtraction of two values
                // near one. The first omitted term is theta^14/15!.
                let sinc_minus_one = square
                    * (-1.0 / 6.0
                        + square
                            * (1.0 / 120.0
                                + square
                                    * (-1.0 / 5040.0
                                        + square
                                            * (1.0 / 362880.0
                                                + square
                                                    * (-1.0 / 39916800.0
                                                        + square / 6227020800.0)))));
                -sinc_minus_one / (1.0 + sinc_minus_one)
            } else {
                theta / theta.sin() - 1.0
            };
            // For unit directions c·(a-c)=-|a-c|²/2. Reconstruct that
            // radial component instead of amplifying its O(eps) roundoff
            // by dividing a tiny O(edge²) first moment.
            let offset = |p: Vec3| {
                let d = p - self.center;
                let tangent = d - self.center * self.center.dot(d);
                tangent - self.center * (0.5 * d.length_squared())
            };
            let u = offset(a);
            let v = offset(b);
            edge_correction += (v - u) * g_minus_one;
            local_cross += u.cross(v) * (1.0 + g_minus_one);
        }
        self.checked_moment((self.center.cross(edge_correction) + local_cross) * 0.5)
    }
    fn checked_moment(&self, moment: Vec3) -> Result<Vec3, PolygonError> {
        let direction = inverse_project(moment).map_err(|_| PolygonError)?;
        if !self.contains(direction) {
            return Err(PolygonError);
        }
        Ok(moment)
    }
    /// Direction of the surface first moment; differs from vertex mean.
    pub fn area_centroid(&self) -> Result<Vec3, PolygonError> {
        inverse_project(self.first_moment()?).map_err(|_| PolygonError)
    }
    pub fn contains(&self, p: Vec3) -> bool {
        let Ok(p) = inverse_project(p) else {
            return false;
        };
        self.vertices.iter().enumerate().all(|(i, &a)| {
            let b = self.vertices[(i + 1) % self.vertices.len()];
            let d = (p - a).length().min((p - b).length());
            side(a, b, p) >= -(16.0 * f64::EPSILON + 128.0 * f64::EPSILON * d)
        })
    }
    pub fn contains_polygon(&self, other: &Self) -> bool {
        other.vertices.iter().all(|&p| self.contains(p))
    }
    pub fn intersection_area(&self, other: &Self) -> f64 {
        // Exact strict-interior containment fast paths (zero negative slack)
        // avoid re-clipping a small polygon against itself at deep levels.
        if self.strictly_contains_polygon(other) {
            return other.area();
        }
        if other.strictly_contains_polygon(self) {
            return self.area();
        }
        // When both polygons lie well inside the open hemisphere around the
        // smaller polygon's center, gnomonic projection maps minor great
        // circles to exact straight lines without O(eps/h) unit-vector
        // cancellation and keeps coarse/fine clipping symmetric.
        let (origin, subject, clip) = if self.area() < other.area() {
            (self.center, &self.vertices, &other.vertices)
        } else {
            (other.center, &other.vertices, &self.vertices)
        };
        if self.vertices.iter().all(|p| p.dot(origin) > 0.5)
            && other.vertices.iter().all(|p| p.dot(origin) > 0.5)
        {
            return tangent_intersection_area(origin, subject, clip);
        }
        let mut output = self.vertices.clone();
        for i in 0..other.vertices.len() {
            if output.len() < 3 {
                return 0.0;
            }
            let (a, b) = (
                other.vertices[i],
                other.vertices[(i + 1) % other.vertices.len()],
            );
            let input = std::mem::take(&mut output);
            let mut p = *input.last().unwrap();
            let mut dp = side(a, b, p);
            for q in input {
                let dq = side(a, b, q);
                if (dp > 0.0 && dq < 0.0) || (dp < 0.0 && dq > 0.0) {
                    let t = (dp / (dp - dq)).clamp(0.0, 1.0);
                    output.push((p + (q - p) * t).normalize());
                }
                if dq >= 0.0 {
                    output.push(q);
                }
                p = q;
                dp = dq;
            }
        }
        if output.len() < 3 {
            return 0.0;
        }
        let Ok(c) = inverse_project(output.iter().copied().sum()) else {
            return 0.0;
        };
        raw_area(c, &output).abs()
    }
    fn strictly_contains_polygon(&self, other: &Self) -> bool {
        other.vertices.iter().all(|&p| {
            self.vertices
                .iter()
                .enumerate()
                .all(|(i, &a)| side(a, self.vertices[(i + 1) % self.vertices.len()], p) >= 0.0)
        })
    }
    pub fn overlaps(&self, other: &Self) -> bool {
        self.intersection_area(other) > 2048.0 * f64::EPSILON * self.area().min(other.area())
    }
    /// Exactly `segments` samples on each edge, excluding duplicate endpoints.
    pub fn refined(&self, segments: usize) -> Result<Vec<Vec3>, PolygonError> {
        if segments == 0
            || self
                .vertices
                .len()
                .checked_mul(segments)
                .is_none_or(|n| n > 1_000_000)
        {
            return Err(PolygonError);
        }
        Ok((0..self.vertices.len())
            .flat_map(|i| {
                (0..segments).map(move |k| {
                    interpolate(
                        self.vertices[i],
                        self.vertices[(i + 1) % self.vertices.len()],
                        k as f64 / segments as f64,
                    )
                })
            })
            .collect())
    }
}
fn raw_area(center: Vec3, vertices: &[Vec3]) -> f64 {
    (0..vertices.len())
        .map(|i| signed_triangle_area([center, vertices[i], vertices[(i + 1) % vertices.len()]]))
        .sum()
}

pub fn metric_angle(a: Vec3, b: Vec3) -> f64 {
    2.0 * (b - a).length().atan2((b + a).length())
}

fn gnomonic_basis(origin: Vec3) -> (Vec3, Vec3) {
    let basis = if origin.x.abs() <= origin.y.abs() && origin.x.abs() <= origin.z.abs() {
        Vec3::X
    } else if origin.y.abs() <= origin.z.abs() {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let e1 = (basis - origin * origin.dot(basis)).normalize();
    let e2 = origin.cross(e1);
    (e1, e2)
}

/// Exact spherical intersection area in the gnomonic tangent plane at `origin`.
/// Gnomonic projection maps minor great circles to exact straight lines and
/// avoids adding O(h) offsets to O(1) unit vectors during fine-level clipping.
fn tangent_intersection_area(origin: Vec3, subject: &[Vec3], clip: &[Vec3]) -> f64 {
    let (e1, e2) = gnomonic_basis(origin);
    let project = |p: Vec3| -> [f64; 2] {
        let d = p - origin;
        let denom = p.dot(origin);
        [d.dot(e1) / denom, d.dot(e2) / denom]
    };
    let mut output: Vec<[f64; 2]> = subject.iter().map(|&p| project(p)).collect();
    let clip_2d: Vec<[f64; 2]> = clip.iter().map(|&p| project(p)).collect();
    for i in 0..clip_2d.len() {
        if output.len() < 3 {
            return 0.0;
        }
        let a = clip_2d[i];
        let b = clip_2d[(i + 1) % clip_2d.len()];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let side2 = |p: [f64; 2]| ex * (p[1] - a[1]) - ey * (p[0] - a[0]);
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
    if output.len() < 3 {
        return 0.0;
    }
    // Exact spherical Oosterom-Strackee fan anchored at the 2D mean of
    // `output` to eliminate O(eps * R^2) cancellation on displaced overlaps.
    let inv_n = 1.0 / output.len() as f64;
    let c = [
        output.iter().map(|v| v[0]).sum::<f64>() * inv_n,
        output.iter().map(|v| v[1]).sum::<f64>() * inv_n,
    ];
    let sc = (1.0 + c[0] * c[0] + c[1] * c[1]).sqrt();
    let mut sum = 0.0;
    for i in 0..output.len() {
        let u = output[i];
        let v = output[(i + 1) % output.len()];
        let s1 = (1.0 + u[0] * u[0] + u[1] * u[1]).sqrt();
        let s2 = (1.0 + v[0] * v[0] + v[1] * v[1]).sqrt();
        let du = [u[0] - c[0], u[1] - c[1]];
        let dv = [v[0] - c[0], v[1] - c[1]];
        let cross = du[0] * dv[1] - du[1] * dv[0];
        let cu = c[0] * u[0] + c[1] * u[1];
        let cv = c[0] * v[0] + c[1] * v[1];
        let uv = u[0] * v[0] + u[1] * v[1];
        let denom = sc * s1 * s2 + s2 * (1.0 + cu) + sc * (1.0 + uv) + s1 * (1.0 + cv);
        sum += 2.0 * cross.atan2(denom);
    }
    sum.abs()
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::native::{Family, NativeGrid};

    fn circle_vertices(n: usize, laps: usize, radius: f64, jitter: f64) -> Vec<Vec3> {
        (0..n)
            .map(|i| {
                let theta = TAU * (i * laps) as f64 / n as f64 + jitter * (i as f64);
                let r = radius * (1.0 + jitter * ((i % 7) as f64));
                Vec3::new(r.sin() * theta.cos(), r.sin() * theta.sin(), r.cos()).normalize()
            })
            .collect()
    }

    #[test]
    fn rejects_multi_wound_star_and_self_intersecting_polygons() {
        // Pentagram {5/2}: distinct vertices, all consecutive turns CCW, winding number 2.
        let pentagram = circle_vertices(5, 2, 0.4, 0.0);
        assert!(SphericalPolygon::new(pentagram).is_err());

        // Heptagram {7/3}: distinct vertices, winding number 3.
        let heptagram = circle_vertices(7, 3, 0.4, 0.0);
        assert!(SphericalPolygon::new(heptagram).is_err());

        // Perturbed 2-lap triangle: all vertices distinct, area < 2*pi, winding number 2.
        let a = Vec3::new(1.0, 0.0, 1.0).normalize();
        let b = Vec3::new(0.0, 1.0, 1.0).normalize();
        let c = Vec3::Z;
        let a2 = (a + Vec3::Y * 1e-12).normalize();
        let b2 = (b + Vec3::Z * 1e-12).normalize();
        let c2 = (c + Vec3::X * 1e-12).normalize();
        assert!(SphericalPolygon::new(vec![a, b, c, a2, b2, c2]).is_err());

        // Multi-wound large cap with total raw area > 2*pi.
        let multi_large = circle_vertices(9, 3, 1.25, 1e-9);
        assert!(SphericalPolygon::new(multi_large).is_err());

        // Self-intersecting bowtie.
        let bowtie = vec![
            Vec3::new(-0.3, -0.3, 1.0),
            Vec3::new(0.3, 0.3, 1.0),
            Vec3::new(0.3, -0.3, 1.0),
            Vec3::new(-0.3, 0.3, 1.0),
        ];
        assert!(SphericalPolygon::new(bowtie).is_err());

        // Concave dart.
        let dart = vec![
            Vec3::new(0.4, 0.0, 1.0),
            Vec3::new(0.0, 0.4, 1.0),
            Vec3::new(0.05, 0.05, 1.0),
            Vec3::new(-0.4, 0.0, 1.0),
            Vec3::new(0.0, -0.4, 1.0),
        ];
        assert!(SphericalPolygon::new(dart).is_err());

        // 180-degree foldback spike.
        let spike = vec![
            Vec3::new(0.4, 0.0, 1.0),
            Vec3::new(0.0, 0.4, 1.0),
            Vec3::new(0.2, 0.2, 1.0),
            Vec3::new(-0.4, -0.4, 1.0),
        ];
        assert!(SphericalPolygon::new(spike).is_err());

        // Large N (> 256) valid convex polygon runs in O(N) and succeeds.
        let large_valid = circle_vertices(5000, 1, 0.5, 0.0);
        let poly = SphericalPolygon::new(large_valid).unwrap();
        let expected_cap_area = TAU * (1.0 - 0.5_f64.cos());
        assert!((poly.area() - expected_cap_area).abs() < 1e-5);

        // Large N (> 256) 2-wound polygon with distinct vertices is rejected in O(N).
        let large_double = circle_vertices(5001, 2, 0.5, 0.0);
        assert!(SphericalPolygon::new(large_double).is_err());
    }

    #[test]
    fn interpolate_handles_antipodal_near_antipodal_and_invalid_inputs() {
        // Strictly antipodal pair.
        for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let p = interpolate(Vec3::X, -Vec3::X, t);
            assert!(p.is_finite());
            assert!((p.length() - 1.0).abs() < 1e-15, "t={t} len={}", p.length());
        }
        assert!((interpolate(Vec3::X, -Vec3::X, 0.0) - Vec3::X).length() < 1e-15);
        assert!((interpolate(Vec3::X, -Vec3::X, 1.0) + Vec3::X).length() < 1e-15);
        assert!(interpolate(Vec3::X, -Vec3::X, 0.5).dot(Vec3::X).abs() < 1e-15);

        // Near-antipodal pairs down to machine epsilon.
        for eps in [1e-7, 1e-9, 1e-12, 1e-15] {
            let a = Vec3::X;
            let b = (-Vec3::X + Vec3::Y * eps).normalize();
            let theta = angle(a, b);
            for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let p = interpolate(a, b, t);
                assert!(p.is_finite());
                assert!((p.length() - 1.0).abs() < 1e-15, "eps={eps} t={t}");
                assert!(
                    (angle(a, p) - t * theta).abs() < 1e-13,
                    "eps={eps} t={t} got={} want={}",
                    angle(a, p),
                    t * theta
                );
            }
            assert!(interpolate(a, b, 0.5).y > 0.999);
        }

        // Zero and non-finite inputs do not panic.
        assert_eq!(interpolate(Vec3::ZERO, Vec3::X, 0.5), Vec3::ZERO);
        assert_eq!(interpolate(Vec3::X, Vec3::ZERO, 0.5), Vec3::X);
        assert_eq!(interpolate(Vec3::X, Vec3::Y, f64::NAN), Vec3::X);
        assert_eq!(interpolate(Vec3::X, Vec3::Y, f64::INFINITY), Vec3::X);
        let _ = interpolate(Vec3::NAN, Vec3::Y, 0.5);
    }

    #[test]
    fn angle_on_arc_and_spherical_clipping_are_accurate() {
        assert_eq!(angle(Vec3::ZERO, Vec3::X), 0.0);
        assert_eq!(angle(Vec3::X, Vec3::ZERO), 0.0);
        assert!((angle(Vec3::X, -Vec3::X) - PI).abs() < 1e-15);
        let tiny = (Vec3::X + Vec3::Y * 1e-12).normalize();
        assert!((angle(Vec3::X, tiny) - 1e-12).abs() < 1e-26);
        let near_anti = (-Vec3::X + Vec3::Y * 1e-12).normalize();
        assert!((angle(Vec3::X, near_anti) - (PI - 1e-12)).abs() < 1e-15);
        assert!(
            (angle(Vec3::X * 1e200, Vec3::Y * 1e200) - std::f64::consts::FRAC_PI_2).abs() < 1e-15
        );

        // on_arc rejects zero, NaN, and 1e-8 perpendicular offset (previously masked by O(delta^2)).
        assert!(!on_arc(Vec3::X, Vec3::Y, Vec3::ZERO));
        assert!(!on_arc(Vec3::X, Vec3::Y, Vec3::NAN));
        let mid = (Vec3::X + Vec3::Y).normalize();
        assert!(on_arc(Vec3::X, Vec3::Y, mid));
        let off_arc = (mid + Vec3::Z * 1e-8).normalize();
        assert!(!on_arc(Vec3::X, Vec3::Y, off_arc));

        // Large-polygon spherical clipping (outside dot > 0.5 gnomonic fast path)
        // with shared vertices does not duplicate vertices or corrupt area.
        let p1 = SphericalPolygon::new(vec![
            Vec3::new(1.0, 0.0, 0.1),
            Vec3::new(0.0, 1.0, 0.1),
            Vec3::new(-1.0, 0.0, 0.1),
            Vec3::new(0.0, -1.0, 0.1),
        ])
        .unwrap();
        let p2 = SphericalPolygon::new(vec![
            Vec3::new(1.0, 0.0, 0.1),
            Vec3::new(0.0, 1.0, 0.1),
            Vec3::Z,
        ])
        .unwrap();
        assert!((p1.intersection_area(&p2) - p2.area()).abs() < 1e-13);
    }

    #[test]
    fn contains_holds_for_point_to_zone_across_deep_levels() {
        let samples = [
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::new(0.31, -0.77, 0.55).normalize(),
            Vec3::new(-0.91, 0.12, -0.39).normalize(),
        ];
        let tri = NativeGrid::icosahedral(Family::Triangle).unwrap();
        let mut tri_q = tri.query();
        for level in [0u8, 5, 12, 20, 25, 29] {
            for p in samples {
                let z = tri_q.point_to_zone(p, level).unwrap();
                assert!(
                    tri_q.polygon(z).unwrap().contains(p),
                    "triangle L{level} polygon did not contain point {p:?}"
                );
            }
        }
        let hex = NativeGrid::icosahedral(Family::Hexagon).unwrap();
        let mut hex_q = hex.query();
        for level in [0u8, 5, 12, 18, 20, 25, 29] {
            if level > hex.max_level() {
                continue;
            }
            for p in samples {
                let z = hex_q.point_to_zone(p, level).unwrap();
                assert!(
                    hex_q.polygon(z).unwrap().contains(p),
                    "hexagon L{level} polygon did not contain point {p:?}"
                );
            }
        }
    }
}
