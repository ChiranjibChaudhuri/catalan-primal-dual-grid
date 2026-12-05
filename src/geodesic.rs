//! Geodesics on the WGS84 ellipsoid (Karney 2013): `Ellipsoid::inverse`,
//! `Ellipsoid::direct` and `NativeGrid::geodesic_between`.
//!
//! The method follows C. F. F. Karney, "Algorithms for geodesics", Journal of
//! Geodesy 87 (2013) 43--55. A geodesic is mapped to a great circle on an
//! auxiliary sphere (reduced latitude `beta`, arc length `sigma`, spherical
//! longitude `omega`); distance and longitude follow from the integrals `I1`
//! and `I3`, evaluated as Fourier series whose coefficients are expanded in the
//! third flattening `n` and in `eps` to order 6. The grid itself maps WGS84
//! coordinates through the authalic sphere, which preserves area but distorts
//! distance by up to about 0.34 percent; these functions give true ellipsoidal
//! distance and azimuths.
//!
//! Acknowledgement: the code was written from the paper, but several numerical
//! safeguards follow Karney's reference implementation, GeographicLib (MIT
//! licence, <https://geographiclib.sourceforge.io>): the tiny floor on the
//! cosine of the reduced latitude at a pole, the starting azimuth for a due-east
//! equatorial line, the choice between two formulas for the cosine of the second
//! azimuth, the bisection bracket with one extra Newton step after convergence,
//! and the scale of the astroid starting guess.
//!
//! Conventions shared by every function here:
//! - angles are degrees; latitudes are geodetic and must lie in [-90, 90];
//!   longitudes may be any finite value and are reduced modulo 360;
//! - azimuths are clockwise from north and returned in (-180, 180];
//!   returned longitudes are in (-180, 180];
//! - a pole is treated as the limit of points approaching it along the given
//!   longitude, so an azimuth at a pole is measured from the direction of
//!   that meridian (north is away from the pole along the meridian at
//!   longitude + 180 for the north pole, along the given meridian for the
//!   south pole).

use crate::{
    geographic::{Crs, Surface},
    native::{NativeError, NativeGrid, Zone},
};

/// Invalid input to a geodesic calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GeodesicError {
    #[error("latitude must be finite and within [-90, 90] degrees")]
    Latitude,
    #[error("longitude must be finite")]
    Longitude,
    #[error("azimuth must be finite")]
    Azimuth,
    #[error("distance must be finite")]
    Distance,
    #[error("semi-major axis must be finite and positive and flattening within [0, 0.02]")]
    Ellipsoid,
}

/// Solution of the inverse problem: the shortest geodesic between two points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inverse {
    /// Geodesic distance in metres.
    pub distance_m: f64,
    /// Forward azimuth at point 1, degrees clockwise from north.
    pub azimuth1_deg: f64,
    /// Forward azimuth at point 2 (direction of travel), degrees.
    pub azimuth2_deg: f64,
}

/// Solution of the direct problem: where a geodesic ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Direct {
    /// Geodetic latitude of the end point in degrees.
    pub latitude_deg: f64,
    /// Longitude of the end point in degrees, in (-180, 180].
    pub longitude_deg: f64,
    /// Forward azimuth at the end point (direction of travel), degrees.
    pub azimuth2_deg: f64,
}

/// An oblate ellipsoid of revolution with the series coefficients that
/// depend only on its flattening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ellipsoid {
    a: f64,
    f: f64,
    b: f64,
    e2: f64,
    ep2: f64,
    /// `A3 = sum_j a3[j] eps^j`.
    a3: [f64; 6],
    /// `C3l = sum_j c3[l - 1][j] eps^j` for `l = 1..5`.
    c3: [[f64; 6]; 5],
}

/// Number of terms kept in the Fourier series (order 6).
const ORDER: usize = 6;
/// A cosine of a latitude never falls below this value, so that a pole is
/// the limit approached along the given meridian (see the module notes).
fn tiny() -> f64 {
    f64::MIN_POSITIVE.sqrt()
}

impl Ellipsoid {
    /// WGS84: semi-major axis 6,378,137 m and flattening 1/298.257223563, the
    /// ellipsoid whose authalic sphere `geographic::Surface::Wgs84Authalic` uses.
    pub const WGS84: Ellipsoid = Ellipsoid::from_parts(6378137.0, 1.0 / 298.257223563);

    /// An ellipsoid with the given semi-major axis (metres, finite and
    /// positive) and flattening in [0, 0.02]. Prolate ellipsoids are not
    /// supported.
    pub fn new(semi_major_m: f64, flattening: f64) -> Result<Self, GeodesicError> {
        if !(semi_major_m.is_finite() && semi_major_m > 0.0 && (8.0 * semi_major_m).is_finite())
            || !(0.0..=0.02).contains(&flattening)
        {
            return Err(GeodesicError::Ellipsoid);
        }
        Ok(Self::from_parts(semi_major_m, flattening))
    }

    pub fn semi_major_m(&self) -> f64 {
        self.a
    }

    pub fn flattening(&self) -> f64 {
        self.f
    }

    const fn from_parts(a: f64, f: f64) -> Self {
        let n = f / (2.0 - f);
        let n2 = n * n;
        let e2 = f * (2.0 - f);
        // The longitude series A3 and C3l of Karney (2013), to order 6 overall (it is
        // multiplied by f in the longitude equation).
        let a3 = [
            1.0,
            -(1.0 / 2.0 - n / 2.0),
            -(1.0 / 4.0 + n / 8.0 - 3.0 * n2 / 8.0),
            -(1.0 / 16.0 + 3.0 * n / 16.0 + n2 / 16.0),
            -(3.0 / 64.0 + n / 32.0),
            -3.0 / 128.0,
        ];
        let c3 = [
            [
                0.0,
                1.0 / 4.0 - n / 4.0,
                1.0 / 8.0 - n2 / 8.0,
                3.0 / 64.0 + 3.0 * n / 64.0 - n2 / 64.0,
                5.0 / 128.0 + n / 64.0,
                3.0 / 128.0,
            ],
            [
                0.0,
                0.0,
                1.0 / 16.0 - 3.0 * n / 32.0 + n2 / 32.0,
                3.0 / 64.0 - n / 32.0 - 3.0 * n2 / 64.0,
                3.0 / 128.0 + n / 128.0,
                5.0 / 256.0,
            ],
            [
                0.0,
                0.0,
                0.0,
                5.0 / 192.0 - 3.0 * n / 64.0 + 5.0 * n2 / 192.0,
                3.0 / 128.0 - 5.0 * n / 192.0,
                7.0 / 512.0,
            ],
            [
                0.0,
                0.0,
                0.0,
                0.0,
                7.0 / 512.0 - 7.0 * n / 256.0,
                7.0 / 512.0,
            ],
            [0.0, 0.0, 0.0, 0.0, 0.0, 21.0 / 2560.0],
        ];
        Self {
            a,
            f,
            b: a * (1.0 - f),
            e2,
            ep2: e2 / (1.0 - e2),
            a3,
            c3,
        }
    }

    /// The direct problem: the end point and final azimuth of the geodesic
    /// that starts at (`lat1`, `lon1`) with azimuth `azimuth1` and runs
    /// `distance_m` metres. A negative distance travels backwards; a distance
    /// of zero returns the start point and azimuth unchanged.
    pub fn direct(
        &self,
        lat1: f64,
        lon1: f64,
        azimuth1: f64,
        distance_m: f64,
    ) -> Result<Direct, GeodesicError> {
        check_latitude(lat1)?;
        check_longitude(lon1)?;
        if !azimuth1.is_finite() {
            return Err(GeodesicError::Azimuth);
        }
        if !distance_m.is_finite() {
            return Err(GeodesicError::Distance);
        }
        if distance_m == 0.0 {
            return Ok(Direct {
                latitude_deg: lat1,
                longitude_deg: normalize_angle(lon1),
                azimuth2_deg: normalize_angle(azimuth1),
            });
        }
        let (salp1, calp1) = sincosd(azimuth1);
        let (sbet1, cbet1) = self.reduced_latitude(lat1);
        // Clairaut: sin(alpha0) = sin(alpha1) cos(beta1).
        let salp0 = salp1 * cbet1;
        let calp0 = calp1.hypot(salp1 * sbet1);
        // sigma1 and omega1 are measured from the equator crossing (node).
        let (ssig1, csig1) = unit(sbet1, calp1 * cbet1);
        let (somg1, comg1) = (salp0 * ssig1, csig1);
        let k2 = self.ep2 * calp0 * calp0;
        let eps = eps_of(k2);
        let tau1 = ssig1.atan2(csig1) + sin_series(&c1(eps), ssig1, csig1);
        let tau2 = tau1 + distance_m / (self.b * a1(eps));
        let (stau2, ctau2) = tau2.sin_cos();
        let sig2 = tau2 + sin_series(&c1p(eps), stau2, ctau2);
        let sig12 = sig2 - ssig1.atan2(csig1);
        let (ssig2, csig2) = sig2.sin_cos();
        let sbet2 = calp0 * ssig2;
        let cbet2 = salp0.hypot(calp0 * csig2);
        let (somg2, comg2) = (salp0 * ssig2, csig2);
        let omg12 = (somg2 * comg1 - comg2 * somg1).atan2(comg2 * comg1 + somg2 * somg1);
        let c3 = self.c3(eps);
        let i3 =
            self.a3(eps) * (sig12 + sin_series(&c3, ssig2, csig2) - sin_series(&c3, ssig1, csig1));
        let lam12 = omg12 - self.f * salp0 * i3;
        Ok(Direct {
            latitude_deg: atan2d(sbet2, (1.0 - self.f) * cbet2),
            longitude_deg: normalize_angle(normalize_angle(lon1) + lam12.to_degrees()),
            azimuth2_deg: atan2d(salp0, calp0 * csig2),
        })
    }

    /// Upper bound on the evaluations of the longitude equation in
    /// [`Ellipsoid::inverse`]. Newton's method takes at most
    /// `NEWTON_STEPS` of them; bisection then exhausts double precision well
    /// within the bound, so the iteration always terminates.
    pub const INVERSE_ITERATION_CAP: u32 = 100;

    /// The inverse problem: the distance and the azimuths at both ends of the
    /// shortest geodesic from (`lat1`, `lon1`) to (`lat2`, `lon2`).
    ///
    /// Conventions where the answer is not unique:
    /// - identical points (equal latitudes, longitudes equal modulo 360) give
    ///   distance 0 and both azimuths along the meridian towards the equator
    ///   from the south, i.e. 0 when the latitude is negative and 180 when it
    ///   is zero or positive;
    /// - exactly antipodal points on the equator (two shortest paths, over
    ///   either pole) give the path over the north pole;
    /// - near antipodal points with several shortest paths give one of them.
    pub fn inverse(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: f64,
        lon2: f64,
    ) -> Result<Inverse, GeodesicError> {
        self.inverse_with_iterations(lat1, lon1, lat2, lon2)
            .map(|(r, _)| r)
    }

    /// [`Ellipsoid::inverse`] together with the number of evaluations of the
    /// longitude equation it needed (0 for the closed-form meridional and
    /// equatorial cases). The count is below [`Self::INVERSE_ITERATION_CAP`]
    /// unless the iteration was cut off by the cap.
    pub fn inverse_with_iterations(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: f64,
        lon2: f64,
    ) -> Result<(Inverse, u32), GeodesicError> {
        check_latitude(lat1)?;
        check_latitude(lat2)?;
        check_longitude(lon1)?;
        check_longitude(lon2)?;
        // Canonical configuration (Karney 2013, section 4): lat1 <= 0,
        // |lat2| <= |lat1| and 0 <= lon12 <= 180, undone at the end.
        let mut lon12 = ang_diff(lon1, lon2);
        let (mut la1, mut la2) = (lat1, lat2);
        let swapped = la1.abs() < la2.abs();
        if swapped {
            std::mem::swap(&mut la1, &mut la2);
            lon12 = -lon12;
        }
        let lonsign = if lon12 < 0.0 { -1.0 } else { 1.0 };
        lon12 = lon12.abs();
        let latsign = if la1 >= 0.0 { -1.0 } else { 1.0 };
        la1 *= latsign;
        la2 *= latsign;
        let (slam12, clam12) = sincosd(lon12);
        let (sbet1, cbet1) = self.reduced_latitude(la1);
        let (sbet2, cbet2) = self.reduced_latitude(la2);
        let p = Pair {
            sbet1,
            cbet1,
            sbet2,
            cbet2,
            slam12,
            clam12,
        };

        let meridian = if la1 == -90.0 || slam12 == 0.0 {
            self.meridian(&p)
        } else {
            None
        };
        let (s12, [salp1, calp1, salp2, calp2], iterations) = if let Some(m) = meridian {
            (m.0, m.1, 0)
        } else if sbet1 == 0.0 && lon12 <= (1.0 - self.f) * 180.0 {
            // Along the equator, which is the shortest path up to (1 - f) 180.
            (self.a * lon12.to_radians(), [1.0, 0.0, 1.0, 0.0], 0)
        } else {
            let (t, salp1, calp1, iterations) = self.solve(&p, lon12);
            (
                self.b * t.s12b,
                [salp1, calp1, t.salp2, t.calp2],
                iterations,
            )
        };

        // Undo the reflections, then the exchange of the end points (which
        // reverses the direction of travel).
        let (mut s1, mut c1, mut s2, mut c2) = (
            salp1 * lonsign,
            calp1 * latsign,
            salp2 * lonsign,
            calp2 * latsign,
        );
        if swapped {
            (s1, c1, s2, c2) = (-s2, -c2, -s1, -c1);
        }
        Ok((
            Inverse {
                distance_m: s12,
                azimuth1_deg: atan2d(s1, c1),
                azimuth2_deg: atan2d(s2, c2),
            },
            iterations,
        ))
    }

    /// The meridian through the canonical point 1 (when lon12 is 0 or 180,
    /// or point 1 is the south pole), if it is a shortest path: returns the
    /// distance and `[sin, cos]` of both azimuths.
    fn meridian(&self, p: &Pair) -> Option<(f64, [f64; 4])> {
        let (salp1, calp1) = (p.slam12, p.clam12);
        let (ssig1, csig1) = unit(p.sbet1, calp1 * p.cbet1);
        let (ssig2, csig2) = unit(p.sbet2, p.cbet2);
        let sig12 = (csig1 * ssig2 - ssig1 * csig2)
            .max(0.0)
            .atan2(csig1 * csig2 + ssig1 * ssig2);
        let calp0 = calp1.hypot(salp1 * p.sbet1);
        let k2 = self.ep2 * calp0 * calp0;
        let (s12b, m12b) = lengths(k2, sig12, (ssig1, csig1), (ssig2, csig2));
        // Past the conjugate point (reduced length negative) a meridian is no
        // longer shortest; short arcs never reach it.
        (sig12 < 1.0 || m12b >= 0.0).then_some((self.b * s12b, [salp1, calp1, 0.0, 1.0]))
    }

    /// Newton's method on the longitude equation for the azimuth at point 1,
    /// safeguarded by a bisection bracket on (0, 180) degrees.
    fn solve(&self, p: &Pair, lon12: f64) -> (Trial, f64, f64, u32) {
        let (mut salp1, mut calp1) = self.initial_azimuth(p, lon12);
        if !(salp1 > 0.0 && salp1.is_finite() && calp1.is_finite()) {
            (salp1, calp1) = (1.0, 0.0);
        }
        // lambda12 increases with alpha1: v < 0 at `lo`, v > 0 at `hi`.
        let (mut lo, mut hi) = ((tiny(), 1.0), (tiny(), -1.0));
        let mut polished = false;
        let mut iterations = 0;
        let trial = loop {
            let t = self.trial(p, salp1, calp1);
            iterations += 1;
            if polished || t.v == 0.0 || iterations >= Self::INVERSE_ITERATION_CAP {
                break t;
            }
            let converged = t.v.abs() <= NEWTON_TOLERANCE;
            if t.v > 0.0 {
                hi = (salp1, calp1);
            } else {
                lo = (salp1, calp1);
            }
            if iterations <= NEWTON_STEPS && t.dv > 0.0 {
                let dalp = -t.v / t.dv;
                if dalp.abs() < std::f64::consts::FRAC_PI_2 {
                    let (sd, cd) = dalp.sin_cos();
                    let next = unit(salp1 * cd + calp1 * sd, calp1 * cd - salp1 * sd);
                    if next.0 > 0.0 && precedes(lo, next) && precedes(next, hi) {
                        (salp1, calp1) = next;
                        // One more Newton step after convergence.
                        polished = converged;
                        continue;
                    }
                }
            }
            if converged {
                break t;
            }
            let mid = unit(lo.0 + hi.0, lo.1 + hi.1);
            if mid == (salp1, calp1) || mid == lo || mid == hi {
                break t;
            }
            (salp1, calp1) = mid;
        };
        (trial, salp1, calp1, iterations)
    }

    /// Starting azimuth for Newton's method (Karney 2013, section 5): the
    /// solution of the astroid equation for nearly antipodal points, else the
    /// great-circle azimuth on a sphere with a mean longitude scale.
    fn initial_azimuth(&self, p: &Pair, lon12: f64) -> (f64, f64) {
        let sbet12 = p.sbet2 * p.cbet1 - p.cbet2 * p.sbet1;
        let sbet12a = p.sbet2 * p.cbet1 + p.cbet2 * p.sbet1;
        if self.f > 0.0 {
            // Scaled offsets of point 2 from the antipode of point 1: every
            // geodesic from point 1 returns to latitude -beta1 at longitude
            // pi - f pi A3 cos(beta1) sin(alpha1).
            let lamscale = self.f
                * p.cbet1
                * self.a3(eps_of(self.ep2 * p.sbet1 * p.sbet1))
                * std::f64::consts::PI;
            let x = (lon12 - 180.0).to_radians() / lamscale;
            let y = sbet12a / (lamscale * p.cbet1);
            if x > -ASTROID_RANGE && y.abs() < ASTROID_RANGE {
                return astroid_azimuth(x, y);
            }
        }
        let cbet_mean = 0.5 * (p.cbet1 + p.cbet2);
        let wbar = (1.0 - self.e2 * cbet_mean * cbet_mean).sqrt();
        let (somg12, comg12) = (lon12.to_radians() / wbar).sin_cos();
        let salp1 = p.cbet2 * somg12;
        // cos(beta1) sin(beta2) - sin(beta1) cos(beta2) cos(omega12), written
        // to avoid cancellation on either side of omega12 = 90 degrees.
        let calp1 = if comg12 >= 0.0 {
            sbet12 + p.cbet2 * p.sbet1 * somg12 * somg12 / (1.0 + comg12)
        } else {
            sbet12a - p.cbet2 * p.sbet1 * somg12 * somg12 / (1.0 - comg12)
        };
        unit(salp1, calp1)
    }

    /// One evaluation of the longitude equation for a trial azimuth at point 1.
    fn trial(&self, p: &Pair, salp1: f64, calp1: f64) -> Trial {
        // Heading due east from the equator: take the branch that dips south.
        let calp1 = if p.sbet1 == 0.0 && calp1 == 0.0 {
            -tiny()
        } else {
            calp1
        };
        let (sbet1, cbet1, sbet2, cbet2) = (p.sbet1, p.cbet1, p.sbet2, p.cbet2);
        let salp0 = salp1 * cbet1;
        let calp0 = calp1.hypot(salp1 * sbet1);
        let (ssig1, csig1) = unit(sbet1, calp1 * cbet1);
        let (somg1, comg1) = (salp0 * sbet1, calp1 * cbet1);
        let salp2 = if cbet2 != cbet1 { salp0 / cbet2 } else { salp1 };
        // cos(alpha2) cos(beta2) from Clairaut's relation; it is non-negative in
        // the canonical configuration. The difference cos^2(beta2) -
        // cos^2(beta1) is formed from whichever of sine or cosine is the more
        // accurate.
        let calp2 = if cbet2 != cbet1 || sbet2.abs() != -sbet1 {
            let d = if cbet1 < -sbet1 {
                (cbet2 - cbet1) * (cbet1 + cbet2)
            } else {
                (sbet1 - sbet2) * (sbet1 + sbet2)
            };
            ((calp1 * cbet1).powi(2) + d).max(0.0).sqrt() / cbet2
        } else {
            calp1.abs()
        };
        let (ssig2, csig2) = unit(sbet2, calp2 * cbet2);
        let (somg2, comg2) = (salp0 * sbet2, calp2 * cbet2);
        let sig12 = (csig1 * ssig2 - ssig1 * csig2)
            .max(0.0)
            .atan2(csig1 * csig2 + ssig1 * ssig2);
        let somg12 = (comg1 * somg2 - somg1 * comg2).max(0.0);
        let comg12 = comg1 * comg2 + somg1 * somg2;
        // omega12 - lambda12, then the ellipsoidal correction.
        let eta =
            (somg12 * p.clam12 - comg12 * p.slam12).atan2(comg12 * p.clam12 + somg12 * p.slam12);
        let k2 = self.ep2 * calp0 * calp0;
        let eps = eps_of(k2);
        let c3 = self.c3(eps);
        let b3 = sin_series(&c3, ssig2, csig2) - sin_series(&c3, ssig1, csig1);
        let v = eta - self.f * salp0 * self.a3(eps) * (sig12 + b3);
        let (s12b, m12b) = lengths(k2, sig12, (ssig1, csig1), (ssig2, csig2));
        // d(lambda12)/d(alpha1) = m12 / (a cos(alpha2) cos(beta2)).
        let dv = if calp2 == 0.0 {
            f64::NAN
        } else {
            (1.0 - self.f) * m12b / (calp2 * cbet2)
        };
        Trial {
            v,
            dv,
            salp2,
            calp2,
            s12b,
        }
    }

    /// Sine and cosine of the reduced latitude, `tan(beta) = (1 - f) tan(phi)`,
    /// with the cosine kept away from zero (see [`tiny`]).
    fn reduced_latitude(&self, lat: f64) -> (f64, f64) {
        let (s, c) = sincosd(lat);
        let (s, c) = unit((1.0 - self.f) * s, c);
        (s, c.max(tiny()))
    }

    fn a3(&self, eps: f64) -> f64 {
        horner(&self.a3, eps)
    }

    fn c3(&self, eps: f64) -> [f64; ORDER - 1] {
        let mut c = [0.0; ORDER - 1];
        for (out, row) in c.iter_mut().zip(&self.c3) {
            *out = horner(row, eps);
        }
        c
    }
}

impl NativeGrid {
    /// The WGS84 geodesic between the centres of two zones, from the
    /// geodetic coordinates of the centres. The grid must use the WGS84
    /// authalic surface; on a plain sphere this returns
    /// `NativeError::Parameter`, so spherical and ellipsoidal distances are
    /// never mixed.
    pub fn geodesic_between(&self, a: Zone, b: Zone) -> Result<Inverse, NativeError> {
        if self.surface() != Surface::Wgs84Authalic {
            return Err(NativeError::Parameter(
                "geodesic_between requires the WGS84 authalic surface",
            ));
        }
        let [lat1, lon1] = self.zone_center_crs(a, Crs::Epsg4326)?;
        let [lat2, lon2] = self.zone_center_crs(b, Crs::Epsg4326)?;
        Ellipsoid::WGS84
            .inverse(lat1, lon1, lat2, lon2)
            .map_err(|_| NativeError::Parameter("zone centre is not a valid geodetic position"))
    }
}

/// Reduced latitudes of the canonical end points and the longitude difference.
struct Pair {
    sbet1: f64,
    cbet1: f64,
    sbet2: f64,
    cbet2: f64,
    slam12: f64,
    clam12: f64,
}

/// One evaluation of the longitude equation: residual `v`, its derivative
/// with respect to alpha1, the azimuth at point 2 and the distance over `b`.
struct Trial {
    v: f64,
    dv: f64,
    salp2: f64,
    calp2: f64,
    s12b: f64,
}

/// Newton steps allowed before falling back to bisection.
const NEWTON_STEPS: u32 = 20;
/// Residual of the longitude equation (radians) treated as converged.
const NEWTON_TOLERANCE: f64 = 8.0 * f64::EPSILON;
/// Scaled distance from the antipode within which the astroid guess is used.
const ASTROID_RANGE: f64 = 6.0;

/// Whether angle `a` precedes angle `b`, both given as (sin, cos) in [0, 180].
fn precedes(a: (f64, f64), b: (f64, f64)) -> bool {
    b.0 * a.1 - b.1 * a.0 > 0.0
}

/// Starting azimuth near the antipode. In units scaled so that the
/// geodesics from point 1 return to latitude -beta1 at `x = -sin(alpha1)`,
/// a line through that point with direction `(sin alpha1, -cos alpha1)` passes
/// through point 2 at `(x, y)` when `x / sin(alpha1) + y / cos(alpha1) = -1`.
/// With `sin(alpha1) = -x / (1 + mu)` and `cos(alpha1) = y / mu` this is the
/// quartic `mu^4 + 2 mu^3 + (1 - x^2 - y^2) mu^2 - 2 y^2 mu - y^2 = 0`
/// (Karney 2013, section 5), whose positive root gives the azimuth.
fn astroid_azimuth(x: f64, y: f64) -> (f64, f64) {
    if y == 0.0 {
        return if x > -1.0 {
            unit(-x, -(1.0 - x * x).max(0.0).sqrt())
        } else {
            (1.0, 0.0)
        };
    }
    let mu = astroid_root(x, y);
    unit(-x / (1.0 + mu), y / mu)
}

/// The unique positive root of the astroid quartic, by Newton's method
/// inside a bisection bracket. `g(mu) = mu^2 (mu + 1)^2 - x^2 mu^2 -
/// y^2 (mu + 1)^2` is negative at 0 and positive at `1 + |x| + |y|`.
fn astroid_root(x: f64, y: f64) -> f64 {
    let p = 1.0 - x * x - y * y;
    let q = y * y;
    let g = |m: f64| (((m + 2.0) * m + p) * m - 2.0 * q) * m - q;
    let dg = |m: f64| ((4.0 * m + 6.0) * m + 2.0 * p) * m - 2.0 * q;
    let (mut lo, mut hi) = (0.0, 1.0 + x.abs() + y.abs());
    let mut m = hi;
    for _ in 0..200 {
        let gm = g(m);
        if gm > 0.0 {
            hi = m;
        } else {
            lo = m;
        }
        let newton = m - gm / dg(m);
        let next = if newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
        if (next - m).abs() <= 4.0 * f64::EPSILON * m {
            return next;
        }
        m = next;
    }
    m
}

/// Distance over `b` and reduced length over `b` between sigma1 and sigma2
/// (`sig12` apart), from the integrals I1 and I2.
fn lengths(
    k2: f64,
    sig12: f64,
    (ssig1, csig1): (f64, f64),
    (ssig2, csig2): (f64, f64),
) -> (f64, f64) {
    let eps = eps_of(k2);
    let (a1, a2) = (a1(eps), a2(eps));
    let (c1, c2) = (c1(eps), c2(eps));
    let b1 = sin_series(&c1, ssig2, csig2) - sin_series(&c1, ssig1, csig1);
    let b2 = sin_series(&c2, ssig2, csig2) - sin_series(&c2, ssig1, csig1);
    let s12b = a1 * (sig12 + b1);
    let j12 = (a1 - a2) * sig12 + (a1 * b1 - a2 * b2);
    let w1 = (1.0 + k2 * ssig1 * ssig1).sqrt();
    let w2 = (1.0 + k2 * ssig2 * ssig2).sqrt();
    let m12b = w2 * csig1 * ssig2 - w1 * ssig1 * csig2 - csig1 * csig2 * j12;
    (s12b, m12b)
}

fn check_latitude(lat: f64) -> Result<(), GeodesicError> {
    if lat.is_finite() && (-90.0..=90.0).contains(&lat) {
        Ok(())
    } else {
        Err(GeodesicError::Latitude)
    }
}

fn check_longitude(lon: f64) -> Result<(), GeodesicError> {
    if lon.is_finite() {
        Ok(())
    } else {
        Err(GeodesicError::Longitude)
    }
}

/// `sum_j p[j] x^j`.
fn horner(p: &[f64], x: f64) -> f64 {
    p.iter().rev().fold(0.0, |acc, &c| acc * x + c)
}

/// `eps = (sqrt(1 + k^2) - 1) / (sqrt(1 + k^2) + 1)`, written without
/// cancellation.
fn eps_of(k2: f64) -> f64 {
    k2 / (2.0 * (1.0 + (1.0 + k2).sqrt()) + k2)
}

/// `A1`, the secular coefficient of the distance integral I1.
fn a1(eps: f64) -> f64 {
    let e2 = eps * eps;
    (1.0 + e2 * (1.0 / 4.0 + e2 * (1.0 / 64.0 + e2 / 256.0))) / (1.0 - eps)
}

/// `C1l`, the Fourier coefficients of I1.
fn c1(eps: f64) -> [f64; ORDER] {
    let e = eps;
    let e2 = e * e;
    [
        e * (-1.0 / 2.0 + e2 * (3.0 / 16.0 - e2 / 32.0)),
        e2 * (-1.0 / 16.0 + e2 * (1.0 / 32.0 - 9.0 * e2 / 2048.0)),
        e * e2 * (-1.0 / 48.0 + 3.0 * e2 / 256.0),
        e2 * e2 * (-5.0 / 512.0 + 3.0 * e2 / 512.0),
        e * e2 * e2 * (-7.0 / 1280.0),
        e2 * e2 * e2 * (-7.0 / 2048.0),
    ]
}

/// `C'1l`, the Fourier coefficients of the reverted distance series.
fn c1p(eps: f64) -> [f64; ORDER] {
    let e = eps;
    let e2 = e * e;
    [
        e * (1.0 / 2.0 + e2 * (-9.0 / 32.0 + 205.0 * e2 / 1536.0)),
        e2 * (5.0 / 16.0 + e2 * (-37.0 / 96.0 + 1335.0 * e2 / 4096.0)),
        e * e2 * (29.0 / 96.0 - 75.0 * e2 / 128.0),
        e2 * e2 * (539.0 / 1536.0 - 2391.0 * e2 / 2560.0),
        e * e2 * e2 * (3467.0 / 7680.0),
        e2 * e2 * e2 * (38081.0 / 61440.0),
    ]
}

/// `A2`, the secular coefficient of the integral I2 used for the reduced
/// length.
fn a2(eps: f64) -> f64 {
    let e2 = eps * eps;
    (1.0 - e2 * (3.0 / 4.0 + e2 * (7.0 / 64.0 + 11.0 * e2 / 256.0))) / (1.0 + eps)
}

/// `C2l`, the Fourier coefficients of I2.
fn c2(eps: f64) -> [f64; ORDER] {
    let e = eps;
    let e2 = e * e;
    [
        e * (1.0 / 2.0 + e2 * (1.0 / 16.0 + e2 / 32.0)),
        e2 * (3.0 / 16.0 + e2 * (1.0 / 32.0 + 35.0 * e2 / 2048.0)),
        e * e2 * (5.0 / 48.0 + 5.0 * e2 / 256.0),
        e2 * e2 * (35.0 / 512.0 + 7.0 * e2 / 512.0),
        e * e2 * e2 * (63.0 / 1280.0),
        e2 * e2 * e2 * (77.0 / 2048.0),
    ]
}

/// `y - x` for longitudes in degrees, reduced to [-180, 180] with a single
/// rounding: the difference is formed exactly (two-sum) before reduction.
fn ang_diff(x: f64, y: f64) -> f64 {
    let (a, b) = (-(x % 360.0), y % 360.0);
    let s = a + b;
    let bb = s - a;
    let t = (a - (s - bb)) + (b - bb);
    let mut d = s % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    let mut r = d + t;
    if r > 180.0 {
        r -= 360.0;
    } else if r < -180.0 {
        r += 360.0;
    }
    r
}

/// `sum_{l=1}^{N} c[l - 1] sin(2 l sigma)` by Clenshaw summation, given the
/// sine and cosine of `sigma` (of unit norm).
fn sin_series(coef: &[f64], s: f64, c: f64) -> f64 {
    let x = 2.0 * (c - s) * (c + s);
    let (mut b1, mut b2) = (0.0, 0.0);
    for &ck in coef.iter().rev() {
        let b0 = ck + x * b1 - b2;
        b2 = b1;
        b1 = b0;
    }
    2.0 * s * c * b1
}

/// `(y, x)` scaled to unit length; `(0, 1)` when both are zero.
fn unit(y: f64, x: f64) -> (f64, f64) {
    let r = y.hypot(x);
    if r == 0.0 { (0.0, 1.0) } else { (y / r, x / r) }
}

/// Sine and cosine of an angle in degrees, reduced exactly to [-45, 45]
/// first so that multiples of 90 degrees give exact zeros and ones.
fn sincosd(x: f64) -> (f64, f64) {
    let r = x % 360.0;
    let q = (r / 90.0).round();
    let (s, c) = (r - 90.0 * q).to_radians().sin_cos();
    match (q as i32).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// `atan2(y, x)` in degrees, in (-180, 180], exact on the axes.
fn atan2d(y: f64, x: f64) -> f64 {
    let d = if y == 0.0 {
        if x < 0.0 { 180.0 } else { 0.0 }
    } else if x == 0.0 {
        90.0_f64.copysign(y)
    } else {
        y.atan2(x).to_degrees()
    };
    normalize_angle(d)
}

/// An angle in degrees reduced to (-180, 180], with -0 written as +0.
fn normalize_angle(x: f64) -> f64 {
    let mut r = x % 360.0;
    if r > 180.0 {
        r -= 360.0;
    } else if r <= -180.0 {
        r += 360.0;
    }
    r + 0.0
}
