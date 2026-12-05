//! Explicit spherical or WGS84 authalic mapping. Geographic angles are degrees.
use crate::{
    Vec3,
    projection::inverse_project,
    spherical::{SphericalPolygon, edge_normal, on_arc},
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Surface {
    Sphere { radius: f64 },
    Wgs84Authalic,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Crs {
    Epsg4326,
    Crs84,
}
#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("invalid geographic coordinate, extent, radius, or direction")]
pub struct GeographicError;
const E2: f64 = 0.0066943799901413165;
fn q(s: f64) -> f64 {
    (1.0 - E2) * (s / (1.0 - E2 * s * s) + (E2.sqrt() * s).atanh() / E2.sqrt())
}
fn authalic(phi: f64) -> f64 {
    #[cfg(test)]
    AUTHALIC_EVALUATIONS.with(|count| count.set(count.get() + 1));
    let s = phi.sin().abs();
    let qp = q(1.0);
    if phi.abs() <= std::f64::consts::FRAC_PI_4 {
        let qs = q(s);
        return qs.atan2(((qp - qs) * (qp + qs)).sqrt()).copysign(phi);
    }
    let d = phi.cos().powi(2) / (1.0 + s);
    let difference = d * (1.0 + E2 * s) / (1.0 - E2 * s * s)
        + (1.0 - E2) * (E2.sqrt() * d / (1.0 - E2 * s)).atanh() / E2.sqrt();
    (qp - difference)
        .atan2((difference * (2.0 * qp - difference)).sqrt())
        .copysign(phi)
}

fn inverse_authalic(beta: f64) -> f64 {
    let (mut lo, mut hi) = (-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
    let mut phi = beta;
    let qp = q(1.0);
    // WGS84's authalic and geodetic latitudes differ by less than 0.003
    // radians. Newton normally reaches floating-point resolution in 3--4
    // evaluations. The bracket retains the historical bisection guarantee.
    for iteration in 0..68 {
        let value = authalic(phi);
        let residual = value - beta;
        // The forward angle is itself rounded to f64. Avoid bouncing between
        // adjacent inverse candidates after reaching its angular resolution.
        if residual.abs() <= f64::EPSILON * beta.abs().max(1e-300) {
            return phi;
        }
        if residual < 0.0 {
            lo = phi;
        } else {
            hi = phi;
        }
        let s = phi.sin();
        let derivative =
            2.0 * (1.0 - E2) * phi.cos() / ((1.0 - E2 * s * s).powi(2) * qp * value.cos());
        let candidate = phi - residual / derivative;
        if candidate == phi {
            return phi;
        }
        let next = if iteration < 8 && candidate.is_finite() && candidate > lo && candidate < hi {
            candidate
        } else {
            (lo + hi) / 2.0
        };
        if next == phi || next == lo || next == hi {
            return phi;
        }
        phi = next;
    }
    (lo + hi) / 2.0
}

#[cfg(test)]
thread_local! {
    static AUTHALIC_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Surface {
    pub fn radius(self) -> f64 {
        match self {
            Self::Sphere { radius } => radius,
            Self::Wgs84Authalic => 6371007.180918474,
        }
    }
    pub fn validate(self) -> Result<(), GeographicError> {
        let r = self.radius();
        if r.is_finite()
            && r > 0.0
            && r * r > 0.0
            && (4.0 * std::f64::consts::PI * r * r).is_finite()
        {
            Ok(())
        } else {
            Err(GeographicError)
        }
    }
    pub fn direction(self, latitude: f64, longitude: f64) -> Result<Vec3, GeographicError> {
        self.validate()?;
        if !latitude.is_finite()
            || !longitude.is_finite()
            || !(-90.0..=90.0).contains(&latitude)
            || !(-180.0..=180.0).contains(&longitude)
        {
            return Err(GeographicError);
        }
        let phi = latitude.to_radians();
        let beta = match self {
            Self::Sphere { .. } => phi,
            Self::Wgs84Authalic => authalic(phi),
        };
        let lambda = longitude.to_radians();
        Ok(Vec3::new(
            beta.cos() * lambda.cos(),
            beta.cos() * lambda.sin(),
            beta.sin(),
        ))
    }
    pub fn geographic(self, p: Vec3) -> Result<[f64; 2], GeographicError> {
        self.validate()?;
        let p = inverse_project(p).map_err(|_| GeographicError)?;
        let beta = p.z.atan2(p.x.hypot(p.y));
        let phi = match self {
            Self::Sphere { .. } => beta,
            Self::Wgs84Authalic => inverse_authalic(beta),
        };
        Ok([phi.to_degrees(), p.y.atan2(p.x).to_degrees()])
    }
    pub fn from_crs(self, crs: Crs, coordinates: [f64; 2]) -> Result<Vec3, GeographicError> {
        let [a, b] = coordinates;
        match crs {
            Crs::Epsg4326 => self.direction(a, b),
            Crs::Crs84 => self.direction(b, a),
        }
    }
    pub fn to_crs(self, crs: Crs, p: Vec3) -> Result<[f64; 2], GeographicError> {
        let [lat, lon] = self.geographic(p)?;
        Ok(match crs {
            Crs::Epsg4326 => [lat, lon],
            Crs::Crs84 => [lon, lat],
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeoExtent {
    pub south: f64,
    pub west: f64,
    pub north: f64,
    pub east: f64,
}
impl GeoExtent {
    pub fn new(south: f64, west: f64, north: f64, east: f64) -> Result<Self, GeographicError> {
        if [south, west, north, east].iter().any(|x| !x.is_finite())
            || !(-90.0..=90.0).contains(&south)
            || !(-90.0..=90.0).contains(&north)
            || south > north
            || !(-180.0..=180.0).contains(&west)
            || !(-180.0..=180.0).contains(&east)
        {
            return Err(GeographicError);
        }
        Ok(Self {
            south,
            west,
            north,
            east,
        })
    }
    pub fn contains(&self, [lat, lon]: [f64; 2]) -> bool {
        let t = 1e-11;
        let longitude_inside = |x: f64| {
            if self.west <= self.east {
                x >= self.west - t && x <= self.east + t
            } else {
                (x >= self.west - t && x <= 180.0 + t) || (x >= -180.0 - t && x <= self.east + t)
            }
        };
        lat.is_finite()
            && lon.is_finite()
            && lat.abs() <= 90.0 + t
            && lon.abs() <= 180.0 + t
            && lat >= self.south - t
            && lat <= self.north + t
            && (lat.abs() >= 90.0 - t
                || longitude_inside(lon)
                || longitude_inside(lon - 360.0)
                || longitude_inside(lon + 360.0))
    }
    pub fn midpoint(&self) -> [f64; 2] {
        let east = if self.east < self.west {
            self.east + 360.0
        } else {
            self.east
        };
        let lon = (self.west + east) / 2.0;
        [
            (self.south + self.north) / 2.0,
            if lon > 180.0 { lon - 360.0 } else { lon },
        ]
    }
    pub fn longitude_span(&self) -> f64 {
        if self.east >= self.west {
            self.east - self.west
        } else {
            self.east + 360.0 - self.west
        }
    }
    pub fn from_polygon(
        polygon: &SphericalPolygon,
        surface: Surface,
    ) -> Result<Self, GeographicError> {
        let mut points = polygon.vertices().to_vec();
        let v = polygon.vertices();
        for i in 0..v.len() {
            let (a, b) = (v[i], v[(i + 1) % v.len()]);
            let Ok(n) = inverse_project(edge_normal(a, b)) else {
                continue;
            };
            let t = Vec3::Z - n * n.z;
            if t.length_squared() > 1e-28 {
                let p = t.normalize();
                for x in [p, -p] {
                    if on_arc(a, b, x) {
                        points.push(x)
                    }
                }
            }
        }
        let coordinates = points
            .into_iter()
            .map(|p| surface.geographic(p))
            .collect::<Result<Vec<_>, _>>()?;
        let mut south = coordinates.iter().map(|p| p[0]).fold(90.0, f64::min);
        let mut north = coordinates.iter().map(|p| p[0]).fold(-90.0, f64::max);
        let north_pole = polygon.contains(Vec3::Z);
        let south_pole = polygon.contains(-Vec3::Z);
        if north_pole {
            north = 90.0
        }
        if south_pole {
            south = -90.0
        }
        if north_pole || south_pole {
            return Self::new(south, -180.0, north, 180.0);
        }
        let mut longitudes: Vec<_> = coordinates.iter().map(|p| p[1]).collect();
        longitudes.sort_by(f64::total_cmp);
        let n = longitudes.len();
        let gap = (0..n)
            .max_by(|&i, &j| {
                let d = |k: usize| {
                    if k + 1 == n {
                        longitudes[0] + 360.0 - longitudes[k]
                    } else {
                        longitudes[k + 1] - longitudes[k]
                    }
                };
                d(i).total_cmp(&d(j))
            })
            .unwrap();
        Self::new(south, longitudes[(gap + 1) % n], north, longitudes[gap])
    }
    pub fn intersects_polygon(
        &self,
        polygon: &SphericalPolygon,
        surface: Surface,
    ) -> Result<bool, GeographicError> {
        Self::new(self.south, self.west, self.north, self.east)?;
        let v = polygon.vertices();
        for &p in v {
            if self.contains(surface.geographic(p)?) {
                return Ok(true);
            }
        }
        for lat in [self.south, self.north] {
            for lon in [self.west, self.east] {
                if polygon.contains(surface.direction(lat, lon)?) {
                    return Ok(true);
                }
            }
        }
        for i in 0..v.len() {
            let (a, b) = (v[i], v[(i + 1) % v.len()]);
            let Ok(n) = inverse_project(edge_normal(a, b)) else {
                continue;
            };
            for lon in [self.west, self.east] {
                let l = lon.to_radians();
                let cross = n.cross(Vec3::new(-l.sin(), l.cos(), 0.0));
                if cross.length_squared() > 1e-28 {
                    let p = cross.normalize();
                    for x in [p, -p] {
                        if on_arc(a, b, x) && self.contains(surface.geographic(x)?) {
                            return Ok(true);
                        }
                    }
                }
            }
            for lat in [self.south, self.north] {
                let dir = surface.direction(lat, 0.0)?;
                let (r, z) = (dir.x, dir.z);
                let h = n.x * n.x + n.y * n.y;
                if h > 1e-28 {
                    let foot = Vec3::new(n.x, n.y, 0.0) * (-n.z * z / h);
                    let d = r * r - foot.length_squared();
                    if d >= -128.0 * f64::EPSILON {
                        let offset = Vec3::new(-n.y, n.x, 0.0) * (d.max(0.0) / h).sqrt();
                        for p in [foot + offset + Vec3::Z * z, foot - offset + Vec3::Z * z] {
                            if on_arc(a, b, p) && self.contains(surface.geographic(p)?) {
                                return Ok(true);
                            }
                        }
                    }
                }
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod inverse_performance_tests {
    use super::*;

    #[test]
    fn inverse_authalic_avoids_full_bisection_for_representative_latitudes() {
        let latitudes =
            (-1800..=1800)
                .map(|i| f64::from(i) / 20.0)
                .chain([-89.9999999, -0.001, 89.9999999]);
        for latitude in latitudes {
            let direction = Surface::Wgs84Authalic.direction(latitude, 179.99).unwrap();
            AUTHALIC_EVALUATIONS.with(|count| count.set(0));
            let result = Surface::Wgs84Authalic.geographic(direction).unwrap();
            let evaluations = AUTHALIC_EVALUATIONS.with(std::cell::Cell::get);
            assert!(
                (result[0] - latitude).abs() < 2e-12,
                "{latitude} -> {result:?}"
            );
            assert!(
                evaluations <= 8,
                "inverse at {latitude} evaluated authalic {evaluations} times"
            );
        }
    }

    #[test]
    fn surface_validate_rejects_underflowing_and_overflowing_radii() {
        for bad in [
            0.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            1e-200, // r * r underflows to 0.0
            1e154,  // 4 * pi * r * r overflows to inf
        ] {
            assert!(
                Surface::Sphere { radius: bad }.validate().is_err(),
                "expected radius {bad:e} to be rejected"
            );
        }
        assert!(Surface::Sphere { radius: 1.0 }.validate().is_ok());
        assert!(Surface::Wgs84Authalic.validate().is_ok());
    }

    #[test]
    fn extent_contains_rejects_out_of_range_and_uses_periodic_dateline_shift() {
        let anti = GeoExtent::new(-10.0, 170.0, 10.0, -170.0).unwrap();
        assert!(!anti.contains([0.0, 500.0]));
        assert!(!anti.contains([0.0, -500.0]));
        assert!(!anti.contains([0.0, 0.0]));
        assert!(!anti.contains([95.0, 175.0]));
        assert!(!anti.contains([90.0, 500.0]));
        assert!(anti.contains([0.0, 175.0]));
        assert!(anti.contains([0.0, -175.0]));
        assert!(anti.contains([0.0, 180.0]));
        assert!(anti.contains([0.0, -180.0]));

        // Reflection (-lon) previously falsely matched points > t away across the dateline.
        let near_dateline = GeoExtent::new(-10.0, -179.999999999995, 10.0, -170.0).unwrap();
        assert!(!near_dateline.contains([0.0, 179.999999999992]));
        assert!(near_dateline.contains([0.0, -180.0]));
        assert!(near_dateline.contains([0.0, 180.0]));
    }

    #[test]
    fn polar_extent_intersects_polygon_without_cancellation() {
        let s = Surface::Sphere { radius: 1.0 };
        // Great-circle arc between (89.9999°, -60°) and (89.9999°, 60°) reaches
        // north of 89.99995°, crossing the 89.99992° parallel near lon = ±36.9°.
        // Wait: even closer to the pole where 1.0 - z*z == 0.0 in f64!
        let lat_v = 90.0 - 2e-7; // colatitude ~ 3.49e-9 rad: sin(lat)^2 rounds to 1.0!
        let poly = SphericalPolygon::new(vec![
            s.direction(lat_v, -60.0).unwrap(),
            s.direction(lat_v, 60.0).unwrap(),
            s.direction(lat_v - 1e-7, 0.0).unwrap(),
        ])
        .unwrap();
        // Midpoint of the top edge has colatitude ~ 2e-7 * cos(60°) = 1e-7 deg
        // (lat = 90 - 1e-7), so the parallel at 90 - 1.2e-7 intersects the edge
        // strictly between lon = -45° and +45°!
        let hit = GeoExtent::new(90.0 - 1.2e-7, -45.0, 90.0 - 0.5e-7, 45.0).unwrap();
        assert!(hit.intersects_polygon(&poly, s).unwrap());
        let miss = GeoExtent::new(90.0 - 1.2e-7, 100.0, 90.0 - 0.5e-7, 140.0).unwrap();
        assert!(!miss.intersects_polygon(&poly, s).unwrap());
    }

    #[test]
    fn equatorial_authalic_and_inverse_retain_relative_accuracy() {
        let slope = 2.0 * (1.0 - E2) / q(1.0);
        for exp in [10, 14, 20, 50, 100] {
            for sign in [-1.0, 1.0] {
                let phi = sign * 10.0_f64.powi(-exp);
                let beta = authalic(phi);
                let expected = slope * phi;
                assert!(
                    ((beta - expected) / expected).abs() < 1e-13,
                    "equatorial authalic cancellation at phi={phi:e}: got {beta:e}, want {expected:e}"
                );
                AUTHALIC_EVALUATIONS.with(|count| count.set(0));
                let recovered = inverse_authalic(beta);
                let evals = AUTHALIC_EVALUATIONS.with(std::cell::Cell::get);
                assert!(
                    ((recovered - phi) / phi).abs() < 1e-14,
                    "inverse_authalic lost accuracy at phi={phi:e}: got {recovered:e}"
                );
                assert!(evals <= 8, "too many evaluations ({evals}) at phi={phi:e}");
            }
        }
    }
}
