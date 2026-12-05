//! Explicit spherical or WGS84 authalic mapping. Geographic angles are degrees.
use crate::{
    Vec3,
    projection::inverse_project,
    spherical::{SphericalPolygon, on_arc},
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
    let s = phi.sin().abs();
    let d = phi.cos().powi(2) / (1.0 + s);
    let difference = d * (1.0 + E2 * s) / (1.0 - E2 * s * s)
        + (1.0 - E2) * (E2.sqrt() * d / (1.0 - E2 * s)).atanh() / E2.sqrt();
    let qp = q(1.0);
    (qp - difference)
        .atan2((difference * (2.0 * qp - difference)).sqrt())
        .copysign(phi)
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
        if r.is_finite() && r > 0.0 && (r * r).is_finite() {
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
            Self::Wgs84Authalic => {
                let (mut lo, mut hi) = (-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
                for _ in 0..60 {
                    let mid = (lo + hi) / 2.0;
                    if authalic(mid) < beta {
                        lo = mid
                    } else {
                        hi = mid
                    }
                }
                (lo + hi) / 2.0
            }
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
                x >= self.west - t || x <= self.east + t
            }
        };
        lat.is_finite()
            && lon.is_finite()
            && lat >= self.south - t
            && lat <= self.north + t
            && (lat.abs() >= 90.0 - t
                || longitude_inside(lon)
                || ((lon.abs() - 180.0).abs() <= t && longitude_inside(-lon)))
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
            let n = a.cross(b - a).normalize();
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
            let n = a.cross(b - a).normalize();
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
                let z = surface.direction(lat, 0.0)?.z;
                let h = n.x * n.x + n.y * n.y;
                if h > 1e-28 {
                    let foot = Vec3::new(n.x, n.y, 0.0) * (-n.z * z / h);
                    let d = 1.0 - z * z - foot.length_squared();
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
