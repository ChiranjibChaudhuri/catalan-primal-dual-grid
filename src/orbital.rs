//! Analytical 4D LEO satellite swath and UAV corridor indexing on `SpacetimeKey(u128)`.
//!
//! Combines a pure-`f64` Keplerian + $J_2$ secular orbital propagator and 3D+1D
//! thin-shell UAV corridor model with exact 128-bit `SpacetimeKey` range algebra
//! (`KeyInterval`) for microsecond-scale constellation revisit queries, minimum-handover
//! scheduling, and 4D UAV swarm conflict detection.

use crate::Vec3;
use crate::analytic_base::BaseError;
use crate::geographic::Surface;
use crate::hex_a3::{Aperture, HexA3, HexCell, HexError};
use crate::hex_metric::HexQuery;
use crate::spatiotemporal::{
    MAX_PAYLOAD_BITS, SpacetimeConfig, SpacetimeError, SpacetimeKey, SpacetimeRegime,
    hex_cell_to_lattice,
};
use std::collections::{HashSet, VecDeque};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Earth standard gravitational parameter $\mu = GM_\oplus$ ($\text{m}^3/\text{s}^2$, WGS84/EGM96).
pub const EARTH_MU_M3_S2: f64 = 3.986_004_418e14;

/// WGS84 authalic mean spherical Earth radius $R_E$ (m), matching `Surface::Wgs84Authalic`.
pub const EARTH_RADIUS_M: f64 = 6_371_007.180_918_474;

/// WGS84 equatorial semi-major Earth radius $R_{\text{eq}}$ (m).
pub const EARTH_EQ_RADIUS_M: f64 = 6_378_137.0;

/// Earth zonal oblateness harmonic coefficient $J_2$ (dimensionless).
pub const EARTH_J2: f64 = 1.082_626_68e-3;

/// Earth sidereal rotation rate $\omega_E$ (rad/s, WGS84).
pub const EARTH_OMEGA_RAD_S: f64 = 7.292_115_0e-5;

/// Exact sun-synchronous nodal precession rate $\dot{\Omega}_{\text{SS}} = 2\pi / T_{\text{tropical}}$ (rad/s),
/// corresponding to $+0.985647^\circ/\text{day}$.
pub const SUN_SYNC_RAAN_RATE_RAD_S: f64 = TAU / (365.242_189_7 * 86_400.0);

/// Maximum number of discrete time steps allowed in a single covering call.
const MAX_COVER_STEPS: u64 = 500_000;

/// Maximum number of coarse refinement samples allowed per merged candidate visibility window.
const MAX_REFINE_SAMPLES: usize = 2_000_000;

/// Maximum number of AMR blocks decoded by `decompose_interval_time_blocks`.
const MAX_DECOMPOSED_BLOCKS: usize = 262_144;

/// Maximum semi-major axis to keep `a^3` and `a^(7/2)` finite in `f64` (~100 AU).
const MAX_SEMI_MAJOR_AXIS_M: f64 = 1.5e13;

/// Typed errors for orbital propagation, 4D swath/corridor covering, and scheduling.
#[derive(Debug, thiserror::Error)]
pub enum OrbitalError {
    #[error("invalid orbital parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("invalid orbit: {0}")]
    InvalidOrbit(&'static str),
    #[error("resource limit exceeded")]
    ResourceLimit,
    #[error(transparent)]
    Spacetime(#[from] SpacetimeError),
    #[error(transparent)]
    Hex(#[from] HexError),
    #[error(transparent)]
    Base(#[from] BaseError),
}

// =============================================================================
// Analytical Keplerian + J2 Secular Perturbation Propagator
// =============================================================================

/// Analytical Keplerian orbit with first-order $J_2$ secular nodal, apsidal, and
/// mean-motion perturbations and nadir conical sensor swath geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeplerianOrbit {
    /// Semi-major axis $a$ (m).
    pub semi_major_axis_m: f64,
    /// Orbital eccentricity $e \in [0, 0.99)$.
    pub eccentricity: f64,
    /// Orbital inclination $i \in [0, \pi]$ (rad).
    pub inclination_rad: f64,
    /// Right ascension of the ascending node $\Omega_0$ at epoch (rad), measured in the
    /// inertial frame that coincides with the Earth-fixed frame at time `t = 0`
    /// (not at `epoch_s`).
    pub raan_rad: f64,
    /// Argument of perigee $\omega_0$ at epoch (rad).
    pub arg_perigee_rad: f64,
    /// Mean anomaly $M_0$ at epoch (rad).
    pub mean_anomaly_rad: f64,
    /// Reference epoch $t_0$ (s) at which the elements above hold, on the common time
    /// axis whose origin `t = 0` is where the inertial and Earth-fixed frames coincide.
    /// The epoch only sets where element propagation starts; Earth rotation is always
    /// $\omega_E t$.
    pub epoch_s: f64,
    /// Sensor nadir half-swath angle $\eta \in [0, \pi/2)$ (rad).
    pub half_swath_angle_rad: f64,
}

/// Propagated satellite state in Earth-Centered Earth-Fixed (ECEF) coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitalState {
    /// ECEF position vector (m).
    pub position_m: Vec3,
    /// Unit subsatellite direction vector on the Earth sphere.
    pub subsatellite_unit: Vec3,
    /// Radial altitude above the WGS84 equatorial reference sphere `||position_m|| - EARTH_EQ_RADIUS_M` (m).
    pub altitude_m: f64,
    /// Exact Earth-central half-swath angle $\lambda = \arcsin((r/R_E)\sin\eta) - \eta$ (rad),
    /// clamped to the Earth limb horizon $\arccos(R_E/r)$ when the cone clears the horizon.
    pub earth_central_swath_rad: f64,
}

impl OrbitalState {
    /// Exact sensor off-nadir angle $\eta_{\text{off}} \in [0, \pi]$ (rad) from this satellite
    /// to a ground unit direction `ground_unit`.
    pub fn off_nadir_angle_rad(&self, ground_unit: Vec3) -> f64 {
        let g = ground_unit.normalize_or_zero();
        let theta = angular_distance(self.subsatellite_unit, g);
        off_nadir_from_central_angle(self.position_m.length(), theta)
    }

    /// Exact ground-station elevation angle $\varepsilon \in [-\pi/2, \pi/2]$ (rad) above the
    /// local spherical horizon at `ground_unit` (positive when above horizon).
    pub fn elevation_angle_rad(&self, ground_unit: Vec3) -> f64 {
        let g = ground_unit.normalize_or_zero();
        let theta = angular_distance(self.subsatellite_unit, g);
        elevation_from_central_angle(self.position_m.length(), theta)
    }

    /// Returns `true` iff `ground_unit` lies within this state's Earth-central swath footprint.
    pub fn sees_point(&self, ground_unit: Vec3) -> bool {
        let g = ground_unit.normalize_or_zero();
        if !g.is_finite() || g.length_squared() == 0.0 {
            return false;
        }
        angular_distance(self.subsatellite_unit, g) <= self.earth_central_swath_rad
    }
}

/// Solve Kepler's equation $E - e \sin E = M$ for eccentric anomaly $E \in [-\pi, \pi]$
/// to residual $< 10^{-14}$ using bracket-safeguarded Newton-Raphson.
pub fn solve_kepler(mean_anomaly_rad: f64, eccentricity: f64) -> Result<f64, OrbitalError> {
    if !mean_anomaly_rad.is_finite() {
        return Err(OrbitalError::InvalidParameter(
            "mean_anomaly_rad must be finite",
        ));
    }
    if !eccentricity.is_finite() || !(0.0..0.99).contains(&eccentricity) {
        return Err(OrbitalError::InvalidOrbit(
            "eccentricity must be finite and in [0, 0.99)",
        ));
    }
    // Reduce M into [-pi, pi] for optimal conditioning near periapsis and apoapsis.
    let m = (mean_anomaly_rad + PI).rem_euclid(TAU) - PI;
    if eccentricity == 0.0 || m == 0.0 {
        return Ok(m);
    }

    let mut lo = -PI;
    let mut hi = PI;
    let mut e_anom = if eccentricity < 0.8 {
        (m + eccentricity * m.sin() + 0.5 * eccentricity * eccentricity * (2.0 * m).sin())
            .clamp(lo, hi)
    } else if m > 0.0 {
        PI
    } else {
        -PI
    };

    for _ in 0..64 {
        let (sin_e, cos_e) = e_anom.sin_cos();
        let f = e_anom - eccentricity * sin_e - m;
        if f.abs() <= 1e-15 {
            return Ok(e_anom);
        }
        if f < 0.0 {
            lo = lo.max(e_anom);
        } else {
            hi = hi.min(e_anom);
        }
        let fp = 1.0 - eccentricity * cos_e;
        let cand = if fp.is_finite() && fp > 0.0 {
            e_anom - f / fp
        } else {
            0.5 * (lo + hi)
        };
        let next = if cand.is_finite() && cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (next - e_anom).abs() <= 1e-15 * (1.0 + e_anom.abs()) {
            return Ok(next);
        }
        e_anom = next;
    }
    Ok(e_anom)
}

impl KeplerianOrbit {
    /// Construct and validate a general Keplerian orbit with $J_2$ secular perturbations.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        semi_major_axis_m: f64,
        eccentricity: f64,
        inclination_rad: f64,
        raan_rad: f64,
        arg_perigee_rad: f64,
        mean_anomaly_rad: f64,
        epoch_s: f64,
        half_swath_angle_rad: f64,
    ) -> Result<Self, OrbitalError> {
        let orbit = Self {
            semi_major_axis_m,
            eccentricity,
            inclination_rad,
            raan_rad,
            arg_perigee_rad,
            mean_anomaly_rad,
            epoch_s,
            half_swath_angle_rad,
        };
        orbit.validate()?;
        Ok(orbit)
    }

    /// Validate all orbital elements and physical surface-clearance constraints.
    pub fn validate(&self) -> Result<(), OrbitalError> {
        if ![
            self.semi_major_axis_m,
            self.eccentricity,
            self.inclination_rad,
            self.raan_rad,
            self.arg_perigee_rad,
            self.mean_anomaly_rad,
            self.epoch_s,
            self.half_swath_angle_rad,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(OrbitalError::InvalidOrbit(
                "all orbital elements must be finite",
            ));
        }
        if !(0.0..0.99).contains(&self.eccentricity) {
            return Err(OrbitalError::InvalidOrbit(
                "eccentricity must lie in [0, 0.99)",
            ));
        }
        if self.semi_major_axis_m <= EARTH_EQ_RADIUS_M
            || self.semi_major_axis_m > MAX_SEMI_MAJOR_AXIS_M
        {
            return Err(OrbitalError::InvalidOrbit(
                "semi_major_axis_m must exceed Earth equatorial radius and remain bounded",
            ));
        }
        let perigee_m = self.semi_major_axis_m * (1.0 - self.eccentricity);
        if perigee_m <= EARTH_EQ_RADIUS_M {
            return Err(OrbitalError::InvalidOrbit(
                "orbital perigee must stay strictly above Earth surface",
            ));
        }
        if !(0.0..=PI).contains(&self.inclination_rad) {
            return Err(OrbitalError::InvalidOrbit(
                "inclination_rad must lie in [0, pi]",
            ));
        }
        if !(0.0..FRAC_PI_2).contains(&self.half_swath_angle_rad) {
            return Err(OrbitalError::InvalidOrbit(
                "half_swath_angle_rad must lie in [0, pi/2)",
            ));
        }
        Ok(())
    }

    /// Construct a circular LEO orbit (`e = 0`, `epoch_s = 0`) at equatorial altitude `altitude_m`.
    pub fn circular_leo(
        altitude_m: f64,
        inclination_deg: f64,
        raan_deg: f64,
        phase_deg: f64,
        half_swath_deg: f64,
    ) -> Result<Self, OrbitalError> {
        if ![
            altitude_m,
            inclination_deg,
            raan_deg,
            phase_deg,
            half_swath_deg,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(OrbitalError::InvalidOrbit(
                "circular_leo parameters must be finite",
            ));
        }
        if altitude_m <= 0.0 {
            return Err(OrbitalError::InvalidOrbit(
                "altitude_m must be strictly positive",
            ));
        }
        Self::new(
            EARTH_EQ_RADIUS_M + altitude_m,
            0.0,
            inclination_deg.to_radians(),
            raan_deg.to_radians(),
            0.0,
            phase_deg.to_radians(),
            0.0,
            half_swath_deg.to_radians(),
        )
    }

    /// Construct a circular sun-synchronous orbit by analytically solving the exact
    /// $J_2$ sun-synchronous inclination:
    ///
    /// $$\cos i = -\frac{2 \dot{\Omega}_{\text{SS}} a^{7/2} (1 - e^2)^2}{3 \sqrt{\mu} J_2 R_{\text{eq}}^2}$$
    ///
    /// `ltdn_hours` is the Local Time of Descending Node in `[0, 24]`.
    pub fn sun_synchronous(
        altitude_m: f64,
        ltdn_hours: f64,
        phase_deg: f64,
        half_swath_deg: f64,
    ) -> Result<Self, OrbitalError> {
        if ![altitude_m, ltdn_hours, phase_deg, half_swath_deg]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(OrbitalError::InvalidOrbit(
                "sun_synchronous parameters must be finite",
            ));
        }
        if altitude_m <= 0.0 {
            return Err(OrbitalError::InvalidOrbit(
                "altitude_m must be strictly positive",
            ));
        }
        if !(0.0..=24.0).contains(&ltdn_hours) {
            return Err(OrbitalError::InvalidParameter(
                "ltdn_hours must lie in [0, 24]",
            ));
        }
        let a = EARTH_EQ_RADIUS_M + altitude_m;
        if a > MAX_SEMI_MAJOR_AXIS_M {
            return Err(OrbitalError::InvalidOrbit(
                "altitude too large for sun-synchronous orbit",
            ));
        }
        let cos_i = -(2.0 * SUN_SYNC_RAAN_RATE_RAD_S * a.powf(3.5))
            / (3.0 * EARTH_MU_M3_S2.sqrt() * EARTH_J2 * EARTH_EQ_RADIUS_M * EARTH_EQ_RADIUS_M);
        if !cos_i.is_finite() || !(-1.0..=1.0).contains(&cos_i) {
            return Err(OrbitalError::InvalidOrbit(
                "altitude exceeds maximum feasible sun-synchronous orbit",
            ));
        }
        let inclination_rad = cos_i.acos();
        let raan_rad = ((ltdn_hours / 24.0) * TAU).rem_euclid(TAU);
        Self::new(
            a,
            0.0,
            inclination_rad,
            raan_rad,
            0.0,
            phase_deg.to_radians(),
            0.0,
            half_swath_deg.to_radians(),
        )
    }

    /// Keplerian mean motion $n = \sqrt{\mu / a^3}$ (rad/s).
    pub fn mean_motion_rad_s(&self) -> f64 {
        (EARTH_MU_M3_S2 / self.semi_major_axis_m.powi(3)).sqrt()
    }

    /// Keplerian orbital period $T = 2\pi \sqrt{a^3 / \mu}$ (seconds).
    pub fn orbital_period_s(&self) -> f64 {
        TAU / self.mean_motion_rad_s()
    }

    /// First-order Brouwer-Lyddane $J_2$ secular perturbation rates
    /// $(\dot{\Omega}_{J_2}, \dot{\omega}_{J_2}, \dot{M}_{J_2})$ in rad/s.
    pub fn j2_rates(&self) -> (f64, f64, f64) {
        let n = self.mean_motion_rad_s();
        let one_minus_e2 = 1.0 - self.eccentricity * self.eccentricity;
        let p = self.semi_major_axis_m * one_minus_e2;
        let req_over_p = EARTH_EQ_RADIUS_M / p;
        let factor = 1.5 * n * EARTH_J2 * req_over_p * req_over_p;
        let cos_i = self.inclination_rad.cos();
        let cos2_i = cos_i * cos_i;
        let raan_dot = -factor * cos_i;
        let argp_dot = 0.5 * factor * (5.0 * cos2_i - 1.0);
        let mean_anom_dot = 0.5 * factor * one_minus_e2.sqrt() * (3.0 * cos2_i - 1.0);
        (raan_dot, argp_dot, mean_anom_dot)
    }

    /// Conservative upper bound on ECEF subsatellite angular speed (rad/s),
    /// combining peak perigee true-anomaly rate, $J_2$ secular drift, and Earth rotation.
    fn max_ecef_angular_rate_rad_s(&self) -> f64 {
        let n = self.mean_motion_rad_s();
        let e = self.eccentricity;
        let (raan_dot, argp_dot, m_dot_j2) = self.j2_rates();
        let n_eff = (n + m_dot_j2).abs().max(n);
        let perigee_rate = n_eff * ((1.0 + e) / (1.0 - e).powi(3)).sqrt();
        perigee_rate + raan_dot.abs() + argp_dot.abs() + EARTH_OMEGA_RAD_S
    }

    /// Analytically propagate the orbit to time `t_s` (s) in the ECEF frame.
    ///
    /// `t_s` is on the same common time axis as `epoch_s`. The orbital elements are
    /// advanced from `epoch_s` to `t_s`, while the Earth rotation angle is
    /// $\omega_E t_s$: the inertial and Earth-fixed frames coincide at `t_s = 0` for
    /// every orbit, so element sets of one physical orbit given at different epochs
    /// yield the same Earth-fixed track.
    pub fn propagate_ecef(&self, t_s: f64) -> Result<OrbitalState, OrbitalError> {
        self.validate()?;
        if !t_s.is_finite() {
            return Err(OrbitalError::InvalidParameter("t_s must be finite"));
        }
        let dt = t_s - self.epoch_s;
        let n = self.mean_motion_rad_s();
        let (raan_dot, argp_dot, m_dot_j2) = self.j2_rates();

        let raan_t = self.raan_rad + raan_dot * dt;
        let argp_t = (self.arg_perigee_rad + argp_dot * dt).rem_euclid(TAU);
        let mean_anom_t = self.mean_anomaly_rad + (n + m_dot_j2) * dt;

        let e_anom = solve_kepler(mean_anom_t, self.eccentricity)?;
        let (sin_e, cos_e) = e_anom.sin_cos();
        let a = self.semi_major_axis_m;
        let xp = a * (cos_e - self.eccentricity);
        let yp = a * (1.0 - self.eccentricity * self.eccentricity).sqrt() * sin_e;

        let (sin_w, cos_w) = argp_t.sin_cos();
        let (sin_i, cos_i) = self.inclination_rad.sin_cos();
        // Combine ECI node rotation R_z(raan) with ECI->ECEF Earth rotation R_z(-omega_E * t_s).
        // Earth rotation is measured from the common origin `t_s = 0`, not from `epoch_s`.
        let gmst = EARTH_OMEGA_RAD_S * t_s;
        let (sin_o, cos_o) = (raan_t - gmst).rem_euclid(TAU).sin_cos();

        let x_orb = xp * cos_w - yp * sin_w;
        let y_orb = xp * sin_w + yp * cos_w;

        let x_ecef = x_orb * cos_o - y_orb * cos_i * sin_o;
        let y_ecef = x_orb * sin_o + y_orb * cos_i * cos_o;
        let z_ecef = y_orb * sin_i;

        let position_m = Vec3::new(x_ecef, y_ecef, z_ecef);
        let r = position_m.length();
        if !r.is_finite() || r <= EARTH_RADIUS_M {
            return Err(OrbitalError::InvalidOrbit(
                "propagated radius must exceed spherical Earth radius",
            ));
        }
        let subsatellite_unit = position_m / r;
        let altitude_m = r - EARTH_EQ_RADIUS_M;

        let sin_gamma = (r / EARTH_RADIUS_M) * self.half_swath_angle_rad.sin();
        let earth_central_swath_rad = if sin_gamma >= 1.0 {
            (EARTH_RADIUS_M / r).clamp(-1.0, 1.0).acos()
        } else {
            (sin_gamma.asin() - self.half_swath_angle_rad).max(0.0)
        };

        Ok(OrbitalState {
            position_m,
            subsatellite_unit,
            altitude_m,
            earth_central_swath_rad,
        })
    }
}

/// Symmetric Walker-Delta satellite constellation ($T/P/F$).
#[derive(Clone, Debug, PartialEq)]
pub struct WalkerConstellation {
    pub orbits: Vec<KeplerianOrbit>,
    pub total_sats: usize,
    pub num_planes: usize,
    pub phasing_f: usize,
}

impl WalkerConstellation {
    /// Construct a symmetric Walker-Delta $T/P/F$ circular LEO constellation.
    pub fn walker_delta(
        total_sats: usize,
        num_planes: usize,
        phasing_f: usize,
        altitude_m: f64,
        inclination_deg: f64,
        half_swath_deg: f64,
    ) -> Result<Self, OrbitalError> {
        if total_sats == 0 || num_planes == 0 {
            return Err(OrbitalError::InvalidParameter(
                "total_sats and num_planes must be positive",
            ));
        }
        if total_sats % num_planes != 0 {
            return Err(OrbitalError::InvalidParameter(
                "total_sats must be divisible by num_planes",
            ));
        }
        if phasing_f >= num_planes {
            return Err(OrbitalError::InvalidParameter(
                "phasing_f must be strictly less than num_planes",
            ));
        }
        if total_sats > 100_000 {
            return Err(OrbitalError::ResourceLimit);
        }
        let sats_per_plane = total_sats / num_planes;
        let mut orbits = Vec::with_capacity(total_sats);
        for p in 0..num_planes {
            let raan_deg = 360.0 * (p as f64) / (num_planes as f64);
            let plane_phase_deg = 360.0 * ((p * phasing_f) as f64) / (total_sats as f64);
            for s in 0..sats_per_plane {
                let in_plane_deg = 360.0 * (s as f64) / (sats_per_plane as f64);
                let phase_deg = (in_plane_deg + plane_phase_deg).rem_euclid(360.0);
                orbits.push(KeplerianOrbit::circular_leo(
                    altitude_m,
                    inclination_deg,
                    raan_deg,
                    phase_deg,
                    half_swath_deg,
                )?);
            }
        }
        Ok(Self {
            orbits,
            total_sats,
            num_planes,
            phasing_f,
        })
    }

    pub fn orbits(&self) -> &[KeplerianOrbit] {
        &self.orbits
    }

    pub fn len(&self) -> usize {
        self.orbits.len()
    }

    pub fn is_empty(&self) -> bool {
        self.orbits.is_empty()
    }
}

// =============================================================================
// 4D SpacetimeKey(u128) Interval Algebra
// =============================================================================

/// Closed inclusive `u128` range `[start, end]` of 128-bit `SpacetimeKey` values.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct KeyInterval {
    pub start: SpacetimeKey,
    pub end: SpacetimeKey,
}

impl KeyInterval {
    /// Construct and validate an inclusive interval with `start <= end`.
    pub fn new(start: SpacetimeKey, end: SpacetimeKey) -> Result<Self, OrbitalError> {
        if start > end {
            return Err(OrbitalError::InvalidParameter(
                "KeyInterval start must be <= end",
            ));
        }
        Ok(Self { start, end })
    }

    /// Degenerate single-key interval `[key, key]`.
    pub const fn point(key: SpacetimeKey) -> Self {
        Self {
            start: key,
            end: key,
        }
    }

    /// Exact AMR prefix interval `[lo, hi]` covering all descendants of `key`.
    pub fn from_amr_key(key: SpacetimeKey) -> Result<Self, OrbitalError> {
        let (start, end) = key.amr_key_range()?;
        Ok(Self { start, end })
    }

    /// Returns `true` iff `key` lies within `[self.start, self.end]`.
    pub const fn contains(&self, key: SpacetimeKey) -> bool {
        self.start.0 <= key.0 && key.0 <= self.end.0
    }

    /// Returns `true` iff `self` and `other` share at least one `u128` key.
    pub const fn intersects(&self, other: &Self) -> bool {
        self.start.0 <= other.end.0 && other.start.0 <= self.end.0
    }

    /// Raw span `end - start` (`0` for a point interval).
    pub const fn width(&self) -> u128 {
        self.end.0.saturating_sub(self.start.0)
    }
}

/// Raw `u128` stride separating two consecutive space-time SFC payload buckets at `(cfg, level)`.
pub fn payload_stride(cfg: SpacetimeConfig, level: u8) -> Result<u128, OrbitalError> {
    cfg.validate()?;
    let max_level = cfg.max_level();
    if level > max_level {
        return Err(SpacetimeError::LevelOutOfRange { level, max_level }.into());
    }
    let shift = 8 + (MAX_PAYLOAD_BITS - cfg.payload_bits(level));
    Ok(1u128 << shift)
}

/// Sort and merge overlapping, adjacent, and within-`max_gap` intervals in $O(n \log n)$
/// with guaranteed zero `u128` overflow (including endpoints at `0` and `u128::MAX`).
///
/// Any malformed inverted interval (`start > end`) is ignored.
pub fn normalize_intervals(mut intervals: Vec<KeyInterval>, max_gap: u128) -> Vec<KeyInterval> {
    intervals.retain(|iv| iv.start <= iv.end);
    if intervals.len() <= 1 {
        return intervals;
    }
    intervals.sort_unstable();
    let mut out = Vec::with_capacity(intervals.len());
    let mut cur = intervals[0];
    for next in intervals.into_iter().skip(1) {
        // Overflow-free gap check: when next.start > cur.end, the number of strictly
        // missing keys between cur.end and next.start is (next.start - cur.end) - 1 >= 0.
        let can_merge = next.start.0 <= cur.end.0 || (next.start.0 - cur.end.0 - 1) <= max_gap;
        if can_merge {
            if next.end > cur.end {
                cur.end = next.end;
            }
        } else {
            out.push(cur);
            cur = next;
        }
    }
    out.push(cur);
    out
}

fn is_strictly_normalized(ivs: &[KeyInterval]) -> bool {
    if ivs.iter().any(|iv| iv.start > iv.end) {
        return false;
    }
    ivs.windows(2)
        .all(|w| w[0].end.0 < w[1].start.0 && w[1].start.0 - w[0].end.0 > 1)
}

/// Exact two-pointer sorted `u128` interval intersection in $O(|a| + |b|)$ time
/// (automatically normalizing local copies only if an input slice is unsorted or overlapping).
pub fn intersect_intervals(a: &[KeyInterval], b: &[KeyInterval]) -> Vec<KeyInterval> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let a_owned;
    let a_norm: &[KeyInterval] = if is_strictly_normalized(a) {
        a
    } else {
        a_owned = normalize_intervals(a.to_vec(), 0);
        &a_owned
    };
    let b_owned;
    let b_norm: &[KeyInterval] = if is_strictly_normalized(b) {
        b
    } else {
        b_owned = normalize_intervals(b.to_vec(), 0);
        &b_owned
    };

    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a_norm.len() && j < b_norm.len() {
        let ia = a_norm[i];
        let ib = b_norm[j];
        let lo = ia.start.max(ib.start);
        let hi = ia.end.min(ib.end);
        if lo <= hi {
            out.push(KeyInterval { start: lo, end: hi });
        }
        if ia.end <= ib.end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// Exact sorted, coalesced union of two interval sets.
pub fn union_intervals(a: &[KeyInterval], b: &[KeyInterval]) -> Vec<KeyInterval> {
    if a.is_empty() {
        return normalize_intervals(b.to_vec(), 0);
    }
    if b.is_empty() {
        return normalize_intervals(a.to_vec(), 0);
    }
    if is_strictly_normalized(a) && is_strictly_normalized(b) {
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0usize, 0usize);
        let push_merged = |out: &mut Vec<KeyInterval>, next: KeyInterval| {
            if let Some(last) = out.last_mut() {
                if next.start.0 <= last.end.0 || (next.start.0 - last.end.0 - 1) == 0 {
                    if next.end > last.end {
                        last.end = next.end;
                    }
                    return;
                }
            }
            out.push(next);
        };
        while i < a.len() && j < b.len() {
            if a[i] <= b[j] {
                push_merged(&mut out, a[i]);
                i += 1;
            } else {
                push_merged(&mut out, b[j]);
                j += 1;
            }
        }
        while i < a.len() {
            push_merged(&mut out, a[i]);
            i += 1;
        }
        while j < b.len() {
            push_merged(&mut out, b[j]);
            j += 1;
        }
        return out;
    }
    let mut combined = Vec::with_capacity(a.len() + b.len());
    combined.extend_from_slice(a);
    combined.extend_from_slice(b);
    normalize_intervals(combined, 0)
}

/// Zero-allocation $O(|a| + |b|)$ early-exit predicate testing whether two sorted
/// `KeyInterval` slices share at least one `u128` key.
///
/// Precondition: `a` and `b` are sorted by non-decreasing `start` (e.g. produced by
/// `normalize_intervals`, `cover_swath_4d`, `cover_target_cap_4d`, or `cover_uav_corridor_4d`).
pub fn interval_set_intersects(a: &[KeyInterval], b: &[KeyInterval]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let ia = a[i];
        if ia.start > ia.end {
            i += 1;
            continue;
        }
        let ib = b[j];
        if ib.start > ib.end {
            j += 1;
            continue;
        }
        if ia.start <= ib.end && ib.start <= ia.end {
            return true;
        }
        if ia.end <= ib.end {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

// =============================================================================
// Analytical 4D Swath & Ground Target Covering
// =============================================================================

/// Covering and resource-budget options for 4D swath and UAV corridor indexing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SwathCoverOptions {
    /// Aperture-4 spatial refinement level $L \in [0, \text{cfg.max\_level()}]$.
    pub level: u8,
    /// Hard budget on flooded cells (or `(cell, z)` voxels) per discrete time step.
    pub max_cells_per_step: usize,
    /// Hard budget on final coalesced `KeyInterval` count.
    pub max_intervals: usize,
    /// Optional raw `u128` coalescing gap passed to `normalize_intervals` (`0` merges
    /// strictly contiguous SFC buckets with zero false positives).
    pub coalesce_gap: u128,
}

impl Default for SwathCoverOptions {
    fn default() -> Self {
        Self {
            level: 5,
            max_cells_per_step: 4_096,
            max_intervals: 65_536,
            coalesce_gap: 0,
        }
    }
}

/// Cover an analytical LEO satellite swath over `[t_start_s, t_end_s]` into compact,
/// sorted 4D `SpacetimeKey(u128)` AMR intervals.
///
/// Each CFL-coupled time step `k` floods all dual Catalan Aperture-4 `HexCell`s
/// intersecting the swath capsule swept by the subsatellite ground track across
/// `[k * dt, (k + 1) * dt]`, guaranteeing zero missed visibility passes.
pub fn cover_swath_4d(
    grid: &HexA3,
    cfg: SpacetimeConfig,
    orbit: &KeplerianOrbit,
    t_start_s: f64,
    t_end_s: f64,
    opts: SwathCoverOptions,
) -> Result<Vec<KeyInterval>, OrbitalError> {
    validate_grid_and_config(grid, cfg, opts.level)?;
    orbit.validate()?;
    if opts.max_cells_per_step == 0 || opts.max_intervals == 0 {
        return Err(OrbitalError::ResourceLimit);
    }
    let (k_start, k_end, dt) = time_step_bounds(cfg, opts.level, t_start_s, t_end_s)?;
    let cell_pad = cell_pad_rad(cfg, opts.level);
    let max_ang_rate = orbit.max_ecef_angular_rate_rad_s();
    let max_sub_arc_rad = 15.0_f64.to_radians();
    let max_sub_arcs = opts.max_cells_per_step.saturating_mul(4).clamp(64, 4_096);
    let site_budget = query_site_budget(opts.max_cells_per_step);
    let mut query = HexQuery::new(grid, site_budget);

    let mut intervals: Vec<KeyInterval> = Vec::new();
    let mut visited: HashSet<u64> = HashSet::new();
    let mut queue: VecDeque<HexCell> = VecDeque::new();
    let mut accepted: Vec<HexCell> = Vec::new();
    let mut sub_pts: Vec<Vec3> = Vec::new();
    let mut arcs: Vec<(Vec3, Vec3)> = Vec::new();

    for k in k_start..=k_end {
        if query.evaluated_sites() > site_budget / 2 {
            query = HexQuery::new(grid, site_budget);
        }
        let ta = (k as f64 * dt).max(t_start_s);
        let tb = ((k + 1) as f64 * dt).min(t_end_s);
        let step_span = (tb - ta).max(0.0);
        let n_sub_f = (step_span * max_ang_rate / max_sub_arc_rad).ceil().max(2.0);
        if !n_sub_f.is_finite() || n_sub_f > (max_sub_arcs as f64) {
            return Err(OrbitalError::ResourceLimit);
        }
        let n_sub = n_sub_f as usize;

        sub_pts.clear();
        arcs.clear();
        let mut swath_rad = 0.0_f64;
        for s in 0..=n_sub {
            let ts = if s == n_sub {
                tb
            } else {
                ta + step_span * (s as f64) / (n_sub as f64)
            };
            let st = orbit.propagate_ecef(ts)?;
            swath_rad = swath_rad.max(st.earth_central_swath_rad);
            sub_pts.push(st.subsatellite_unit);
        }

        // Bound ground-track curvature across consecutive sub-arc triples.
        let mut sagitta = 0.0_f64;
        for w in sub_pts.windows(3) {
            let d = distance_to_geodesic_arc(w[1], w[0], w[2]);
            if d > sagitta {
                sagitta = d;
            }
        }
        for w in sub_pts.windows(2) {
            arcs.push((w[0], w[1]));
        }
        let radius = (swath_rad + sagitta + cell_pad).min(PI);

        flood_cells_near_arcs(
            grid,
            &mut query,
            opts.level,
            &arcs,
            radius,
            opts.max_cells_per_step,
            &mut visited,
            &mut queue,
            &mut accepted,
        )?;

        for &cell in &accepted {
            let key = SpacetimeKey::encode_hex_cell(grid, cfg, cell, k, 0)?;
            intervals.push(KeyInterval::from_amr_key(key)?);
        }

        // Periodically compact to prevent unbounded intermediate vector growth.
        if intervals.len() > opts.max_intervals.saturating_mul(8).max(65_536) {
            intervals = normalize_intervals(intervals, opts.coalesce_gap);
            if intervals.len() > opts.max_intervals.saturating_mul(4).max(32_768) {
                return Err(OrbitalError::ResourceLimit);
            }
        }
    }

    let coalesced = normalize_intervals(intervals, opts.coalesce_gap);
    if coalesced.len() > opts.max_intervals {
        return Err(OrbitalError::ResourceLimit);
    }
    Ok(coalesced)
}

/// Cover a stationary spherical ground cap `(center, radius_rad)` over `[t_start_s, t_end_s]`
/// into compact, sorted 4D `SpacetimeKey(u128)` AMR intervals.
#[allow(clippy::too_many_arguments)]
pub fn cover_target_cap_4d(
    grid: &HexA3,
    cfg: SpacetimeConfig,
    center: Vec3,
    radius_rad: f64,
    t_start_s: f64,
    t_end_s: f64,
    level: u8,
    max_cells: usize,
) -> Result<Vec<KeyInterval>, OrbitalError> {
    validate_grid_and_config(grid, cfg, level)?;
    let center = normalize_unit(center)?;
    if !radius_rad.is_finite() || !(0.0..=PI).contains(&radius_rad) {
        return Err(OrbitalError::InvalidParameter(
            "radius_rad must be finite and in [0, pi]",
        ));
    }
    if max_cells == 0 {
        return Err(OrbitalError::ResourceLimit);
    }
    let (k_start, k_end, _dt) = time_step_bounds(cfg, level, t_start_s, t_end_s)?;

    let site_budget = query_site_budget(max_cells);
    let mut query = HexQuery::new(grid, site_budget);
    let seed = query.point_to_cell(center, level)?;

    let spatial_cells = if radius_rad == 0.0 {
        vec![seed]
    } else {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        let mut accepted = Vec::new();
        let pad_radius = (radius_rad + cell_pad_rad(cfg, level)).min(PI);
        let arcs = [(center, center)];
        flood_cells_near_arcs(
            grid,
            &mut query,
            level,
            &arcs,
            pad_radius,
            max_cells,
            &mut visited,
            &mut queue,
            &mut accepted,
        )?;
        accepted
    };

    // Pre-resolve canonical lattice coordinates once per spatial cell for fast time encoding.
    let mut lattice_cells = Vec::with_capacity(spatial_cells.len());
    for cell in spatial_cells {
        lattice_cells.push(hex_cell_to_lattice(grid, cell)?);
    }

    let step_count = (k_end - k_start + 1) as usize;
    let total_raw = lattice_cells
        .len()
        .checked_mul(step_count)
        .ok_or(OrbitalError::ResourceLimit)?;
    if total_raw > 4_000_000 {
        return Err(OrbitalError::ResourceLimit);
    }

    let tb = cfg.time_bits(level);
    let t_mask = if tb == 0 { 0 } else { (1u64 << tb) - 1 };
    let mut intervals = Vec::with_capacity(total_raw);
    for &(base_face, i, j, kind) in &lattice_cells {
        for k in k_start..=k_end {
            let epoch = (k >> tb) as u32;
            let t_local = if tb == 0 { 0 } else { k & t_mask };
            let key = SpacetimeKey::encode_lattice(
                cfg,
                epoch,
                base_face,
                u64::from(i),
                j,
                0,
                t_local,
                level,
                kind,
            )?;
            intervals.push(KeyInterval::from_amr_key(key)?);
        }
    }
    Ok(normalize_intervals(intervals, 0))
}

// =============================================================================
// Microsecond Constellation Revisit & Minimum-Switchover Handover Scheduling
// =============================================================================

/// A continuous satellite revisit pass over a ground target extracted from 4D `SpacetimeKey`
/// interval intersection and refined analytically.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RevisitHit {
    /// Index of the satellite in the constellation slice.
    pub sat_id: usize,
    /// Exact pass entry time (s).
    pub t_start_s: f64,
    /// Exact pass exit time (s).
    pub t_end_s: f64,
    /// Minimum sensor off-nadir angle achieved during the pass (rad).
    pub min_off_nadir_rad: f64,
    /// Number of matched 4D `SpacetimeKey` cells supporting this candidate pass.
    pub matched_keys: usize,
}

/// A single active satellite link assignment in an optimal minimum-handover LEO schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandoverSegment {
    /// Assigned satellite index.
    pub sat_id: usize,
    /// Link activation time (s).
    pub t_start_s: f64,
    /// Link handoff/termination time (s).
    pub t_end_s: f64,
    /// Peak ground-station elevation angle above local horizon during `[t_start_s, t_end_s]` (rad).
    pub max_elevation_rad: f64,
}

/// Compute all satellite revisit passes over a ground target cap by first intersecting each
/// satellite's 4D `KeyInterval` cover with `target_cover` purely via `u128` interval sweep,
/// then refining continuous pass windows and exact minimum off-nadir angles analytically.
pub fn revisit_windows(
    orbits: &[KeplerianOrbit],
    sat_covers: &[Vec<KeyInterval>],
    target_cover: &[KeyInterval],
    target_center: Vec3,
    target_radius_rad: f64,
) -> Result<Vec<RevisitHit>, OrbitalError> {
    if orbits.len() != sat_covers.len() {
        return Err(OrbitalError::InvalidParameter(
            "orbits and sat_covers must have identical lengths",
        ));
    }
    let center = normalize_unit(target_center)?;
    if !target_radius_rad.is_finite() || !(0.0..=PI).contains(&target_radius_rad) {
        return Err(OrbitalError::InvalidParameter(
            "target_radius_rad must be finite and in [0, pi]",
        ));
    }
    for orbit in orbits {
        orbit.validate()?;
    }
    if target_cover.is_empty() {
        return Ok(Vec::new());
    }

    let mut hits = Vec::new();
    let target_sorted = is_strictly_normalized(target_cover);

    for (sat_id, (orbit, sat_cover)) in orbits.iter().zip(sat_covers.iter()).enumerate() {
        if sat_cover.is_empty() {
            continue;
        }
        // Fast zero-allocation early exit when both covers are already normalized.
        if target_sorted
            && is_strictly_normalized(sat_cover)
            && !interval_set_intersects(sat_cover, target_cover)
        {
            continue;
        }
        let overlap = intersect_intervals(sat_cover, target_cover);
        if overlap.is_empty() {
            continue;
        }

        let candidate_windows = extract_merged_time_windows(&overlap)?;
        for (win_start, win_end, matched_keys, min_dt) in candidate_windows {
            refine_visibility_passes(
                sat_id,
                orbit,
                center,
                target_radius_rad,
                win_start,
                win_end,
                matched_keys,
                min_dt,
                &mut hits,
            )?;
        }
    }

    hits.sort_by(|a, b| {
        a.t_start_s
            .total_cmp(&b.t_start_s)
            .then_with(|| a.t_end_s.total_cmp(&b.t_end_s))
            .then_with(|| a.sat_id.cmp(&b.sat_id))
    });
    Ok(hits)
}

/// Compute an optimal minimum-switchover LEO handover schedule covering the entire union of
/// `hits` via the greedy-longest-pass interval-covering algorithm.
pub fn handover_schedule(
    hits: &[RevisitHit],
    orbits: &[KeplerianOrbit],
    target_center: Vec3,
    target_radius_rad: f64,
) -> Result<Vec<HandoverSegment>, OrbitalError> {
    let center = normalize_unit(target_center)?;
    if !target_radius_rad.is_finite() || !(0.0..=PI).contains(&target_radius_rad) {
        return Err(OrbitalError::InvalidParameter(
            "target_radius_rad must be finite and in [0, pi]",
        ));
    }
    for orbit in orbits {
        orbit.validate()?;
    }
    if hits.is_empty() {
        return Ok(Vec::new());
    }

    let mut sorted = Vec::with_capacity(hits.len());
    for &hit in hits {
        if hit.sat_id >= orbits.len() {
            return Err(OrbitalError::InvalidParameter(
                "RevisitHit sat_id out of bounds",
            ));
        }
        if !hit.t_start_s.is_finite()
            || !hit.t_end_s.is_finite()
            || !hit.min_off_nadir_rad.is_finite()
            || hit.t_end_s < hit.t_start_s
        {
            return Err(OrbitalError::InvalidParameter(
                "RevisitHit contains invalid timestamps or off-nadir angle",
            ));
        }
        sorted.push(hit);
    }

    sorted.sort_by(|a, b| {
        a.t_start_s
            .total_cmp(&b.t_start_s)
            .then_with(|| b.t_end_s.total_cmp(&a.t_end_s))
            .then_with(|| a.min_off_nadir_rad.total_cmp(&b.min_off_nadir_rad))
            .then_with(|| a.sat_id.cmp(&b.sat_id))
    });

    let mut schedule = Vec::new();
    let mut idx = 0usize;
    let eps = 1e-9;

    while idx < sorted.len() {
        // Start of a new connected coverage component.
        let mut cursor = sorted[idx].t_start_s;
        let mut component_start = true;
        loop {
            let mut best: Option<(usize, RevisitHit)> = None;
            let mut scan = idx;
            while scan < sorted.len() && sorted[scan].t_start_s <= cursor + eps {
                let cand = sorted[scan];
                let allow_start_grazing = component_start && best.is_none() && scan == idx;
                if allow_start_grazing
                    || cand.t_end_s > cursor + eps
                    || (cand.t_start_s == cand.t_end_s && (cand.t_start_s - cursor).abs() <= eps)
                {
                    let better = match best {
                        None => true,
                        Some((_, cur_best)) => {
                            if (cand.t_end_s - cur_best.t_end_s).abs() > eps {
                                cand.t_end_s > cur_best.t_end_s
                            } else if (cand.min_off_nadir_rad - cur_best.min_off_nadir_rad).abs()
                                > 1e-12
                            {
                                cand.min_off_nadir_rad < cur_best.min_off_nadir_rad
                            } else {
                                cand.sat_id < cur_best.sat_id
                            }
                        }
                    };
                    if better {
                        best = Some((scan, cand));
                    }
                }
                scan += 1;
            }

            let Some((chosen_idx, chosen)) = best else {
                idx += 1;
                break;
            };
            component_start = false;
            let seg_end = chosen.t_end_s.max(cursor);
            let max_el = peak_elevation_over_interval(
                &orbits[chosen.sat_id],
                center,
                target_radius_rad,
                cursor,
                seg_end,
            )?;
            schedule.push(HandoverSegment {
                sat_id: chosen.sat_id,
                t_start_s: cursor,
                t_end_s: seg_end,
                max_elevation_rad: max_el,
            });

            // Advance past the chosen pass and all passes completely covered by `seg_end`.
            let next_cursor = seg_end;
            let min_next_idx = idx.max(chosen_idx) + 1;
            while idx < sorted.len()
                && (idx < min_next_idx || sorted[idx].t_end_s <= next_cursor + eps)
            {
                idx += 1;
            }
            if idx >= sorted.len() || sorted[idx].t_start_s > next_cursor + eps {
                break;
            }
            cursor = next_cursor;
        }
    }

    Ok(schedule)
}

// =============================================================================
// 3D+1D UAV Corridor Indexing & Swarm Conflict Detection
// =============================================================================

/// Thin-shell vertical discretization mapping physical altitude `alt_m` to vertical index
/// `z = ((alt_m - alt_min_m) / dz_m).floor()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AltitudeShell {
    /// Minimum physical altitude represented by layer `z = 0` (m).
    pub alt_min_m: f64,
    /// Vertical thickness of each discrete altitude layer (m, strictly positive).
    pub dz_m: f64,
}

impl AltitudeShell {
    /// Construct and validate an `AltitudeShell`.
    pub fn new(alt_min_m: f64, dz_m: f64) -> Result<Self, OrbitalError> {
        if !alt_min_m.is_finite() || !dz_m.is_finite() || dz_m <= 0.0 {
            return Err(OrbitalError::InvalidParameter(
                "AltitudeShell requires finite alt_min_m and positive dz_m",
            ));
        }
        Ok(Self { alt_min_m, dz_m })
    }

    /// Map a single physical altitude `alt_m` to a validated `z` layer in `0..2^z_bits`.
    pub fn altitude_to_layer(&self, alt_m: f64, z_bits: u8) -> Result<u32, OrbitalError> {
        if !alt_m.is_finite() || z_bits == 0 || z_bits > 31 {
            return Err(OrbitalError::InvalidParameter(
                "altitude_to_layer requires finite altitude and 1 <= z_bits <= 31",
            ));
        }
        if alt_m < self.alt_min_m {
            return Err(OrbitalError::InvalidParameter(
                "altitude is below AltitudeShell alt_min_m",
            ));
        }
        let raw = ((alt_m - self.alt_min_m) / self.dz_m).floor();
        let max_z = (1u64 << z_bits) - 1;
        if !raw.is_finite() || raw < 0.0 || raw > max_z as f64 {
            return Err(OrbitalError::InvalidParameter(
                "altitude exceeds AltitudeShell vertical bit capacity",
            ));
        }
        Ok(raw as u32)
    }

    /// Map a closed altitude interval `[alt_lo_m, alt_hi_m]` to inclusive vertical shell layers
    /// `(z_lo, z_hi)` in `0..2^z_bits`, preserving strict inclusion monotonicity
    /// (`[a, b] ⊆ [c, d] => layers(a, b) ⊆ layers(c, d)`).
    pub fn altitude_range_to_layers(
        &self,
        alt_lo_m: f64,
        alt_hi_m: f64,
        z_bits: u8,
    ) -> Result<(u32, u32), OrbitalError> {
        if !alt_lo_m.is_finite() || !alt_hi_m.is_finite() || alt_hi_m < alt_lo_m {
            return Err(OrbitalError::InvalidParameter(
                "altitude range must be finite with alt_lo_m <= alt_hi_m",
            ));
        }
        let z_lo = self.altitude_to_layer(alt_lo_m, z_bits)?;
        let z_hi = self.altitude_to_layer(alt_hi_m, z_bits)?;
        Ok((z_lo, z_hi))
    }
}

/// A 4D UAV flight-plan waypoint on the spherical Earth surface + altitude + time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UavWaypoint {
    /// Unit direction vector on the sphere.
    pub direction: Vec3,
    /// Physical altitude (m).
    pub altitude_m: f64,
    /// Waypoint arrival time (s, `>= 0`).
    pub time_s: f64,
}

impl UavWaypoint {
    /// Construct and validate a `UavWaypoint` from a 3D direction vector.
    pub fn new(direction: Vec3, altitude_m: f64, time_s: f64) -> Result<Self, OrbitalError> {
        let dir = normalize_unit(direction)?;
        if !altitude_m.is_finite() || !time_s.is_finite() || time_s < 0.0 {
            return Err(OrbitalError::InvalidParameter(
                "UavWaypoint requires finite altitude_m and finite non-negative time_s",
            ));
        }
        Ok(Self {
            direction: dir,
            altitude_m,
            time_s,
        })
    }

    /// Construct a `UavWaypoint` from WGS84 authalic latitude/longitude (degrees), altitude (m), and time (s).
    pub fn from_lat_lon(
        lat_deg: f64,
        lon_deg: f64,
        altitude_m: f64,
        time_s: f64,
    ) -> Result<Self, OrbitalError> {
        let dir = Surface::Wgs84Authalic
            .direction(lat_deg, lon_deg)
            .map_err(|_| OrbitalError::InvalidParameter("invalid geographic lat/lon"))?;
        Self::new(dir, altitude_m, time_s)
    }
}

/// Piecewise-linear great-circle 4D UAV flight corridor with cylindrical safety separation.
#[derive(Clone, Debug, PartialEq)]
pub struct UavCorridor {
    pub uav_id: usize,
    pub waypoints: Vec<UavWaypoint>,
    /// Horizontal safety tube radius around the UAV trajectory (m).
    pub horiz_sep_m: f64,
    /// Total vertical separation buffer (m); each UAV reserves `[alt - vert_sep_m/2, alt + vert_sep_m/2]`.
    pub vert_sep_m: f64,
}

/// Detected 4D spatiotemporal conflict between two UAV safety corridors.
#[derive(Clone, Debug, PartialEq)]
pub struct CorridorConflict {
    pub uav_a: usize,
    pub uav_b: usize,
    pub overlap_intervals: Vec<KeyInterval>,
    pub first_conflict_time_s: f64,
}

/// Cover a 3D+1D UAV flight corridor (`SpacetimeRegime::Hyperbolic3D1D`) into compact,
/// sorted 4D `SpacetimeKey(u128)` AMR intervals incorporating horizontal and vertical separation.
pub fn cover_uav_corridor_4d(
    grid: &HexA3,
    cfg: SpacetimeConfig,
    shell: AltitudeShell,
    corridor: &UavCorridor,
    opts: SwathCoverOptions,
) -> Result<Vec<KeyInterval>, OrbitalError> {
    validate_grid_and_config(grid, cfg, opts.level)?;
    if cfg.regime != SpacetimeRegime::Hyperbolic3D1D {
        return Err(OrbitalError::InvalidParameter(
            "UAV 3D+1D corridor indexing requires SpacetimeRegime::Hyperbolic3D1D",
        ));
    }
    let z_bits = cfg.vertical_bits(opts.level);
    if z_bits == 0 {
        return Err(OrbitalError::InvalidParameter(
            "UAV 3D+1D corridor indexing requires level > z_onset so vertical bits > 0",
        ));
    }
    if !shell.alt_min_m.is_finite() || !shell.dz_m.is_finite() || shell.dz_m <= 0.0 {
        return Err(OrbitalError::InvalidParameter(
            "AltitudeShell requires finite alt_min_m and positive dz_m",
        ));
    }
    if !corridor.horiz_sep_m.is_finite()
        || corridor.horiz_sep_m < 0.0
        || !corridor.vert_sep_m.is_finite()
        || corridor.vert_sep_m < 0.0
    {
        return Err(OrbitalError::InvalidParameter(
            "horiz_sep_m and vert_sep_m must be finite and non-negative",
        ));
    }
    if corridor.waypoints.is_empty() {
        return Err(OrbitalError::InvalidParameter(
            "UavCorridor must contain at least one waypoint",
        ));
    }
    if opts.max_cells_per_step == 0 || opts.max_intervals == 0 {
        return Err(OrbitalError::ResourceLimit);
    }

    // Validate and normalize waypoints.
    let mut wps: Vec<UavWaypoint> = Vec::with_capacity(corridor.waypoints.len());
    for (idx, wp) in corridor.waypoints.iter().enumerate() {
        let norm = UavWaypoint::new(wp.direction, wp.altitude_m, wp.time_s)?;
        if idx > 0 {
            let prev = wps[idx - 1];
            if norm.time_s <= prev.time_s {
                return Err(OrbitalError::InvalidParameter(
                    "UavCorridor waypoint times must be strictly increasing",
                ));
            }
            if angular_distance(prev.direction, norm.direction) >= PI - 1e-9 {
                return Err(OrbitalError::InvalidParameter(
                    "consecutive UAV waypoints cannot be antipodal",
                ));
            }
        }
        wps.push(norm);
    }

    let t_first = wps[0].time_s;
    let t_last = wps[wps.len() - 1].time_s;
    let (k_start, k_end, dt) = time_step_bounds(cfg, opts.level, t_first, t_last)?;
    let horiz_rad = (corridor.horiz_sep_m / EARTH_RADIUS_M).min(PI);
    let pad = cell_pad_rad(cfg, opts.level);
    let flood_rad = (horiz_rad + pad).min(PI);
    let half_vert = 0.5 * corridor.vert_sep_m;

    let site_budget = query_site_budget(opts.max_cells_per_step);
    let mut query = HexQuery::new(grid, site_budget);
    let mut intervals = Vec::new();
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    let mut accepted = Vec::new();
    let mut step_arcs: Vec<(Vec3, Vec3)> = Vec::new();

    for k in k_start..=k_end {
        if query.evaluated_sites() > site_budget / 2 {
            query = HexQuery::new(grid, site_budget);
        }
        let ta = (k as f64 * dt).max(t_first);
        let tb = ((k + 1) as f64 * dt).min(t_last);

        step_arcs.clear();
        let mut alt_min_step = f64::INFINITY;
        let mut alt_max_step = f64::NEG_INFINITY;

        if wps.len() == 1 {
            step_arcs.push((wps[0].direction, wps[0].direction));
            alt_min_step = wps[0].altitude_m;
            alt_max_step = wps[0].altitude_m;
        } else {
            for seg in wps.windows(2) {
                let (w0, w1) = (seg[0], seg[1]);
                if w1.time_s < ta || w0.time_s > tb {
                    continue;
                }
                let s_a = ta.max(w0.time_s);
                let s_b = tb.min(w1.time_s);
                let span = w1.time_s - w0.time_s;
                let u_a = ((s_a - w0.time_s) / span).clamp(0.0, 1.0);
                let u_b = ((s_b - w0.time_s) / span).clamp(0.0, 1.0);
                let p_a = slerp_unit(w0.direction, w1.direction, u_a);
                let p_b = slerp_unit(w0.direction, w1.direction, u_b);
                let alt_a = w0.altitude_m + u_a * (w1.altitude_m - w0.altitude_m);
                let alt_b = w0.altitude_m + u_b * (w1.altitude_m - w0.altitude_m);
                step_arcs.push((p_a, p_b));
                alt_min_step = alt_min_step.min(alt_a).min(alt_b);
                alt_max_step = alt_max_step.max(alt_a).max(alt_b);
            }
        }
        if step_arcs.is_empty() {
            continue;
        }

        let (z_lo, z_hi) = shell.altitude_range_to_layers(
            alt_min_step - half_vert,
            alt_max_step + half_vert,
            z_bits,
        )?;
        let z_layers = (z_hi - z_lo + 1) as usize;
        let max_spatial = opts.max_cells_per_step / z_layers;
        if max_spatial == 0 {
            return Err(OrbitalError::ResourceLimit);
        }

        flood_cells_near_arcs(
            grid,
            &mut query,
            opts.level,
            &step_arcs,
            flood_rad,
            max_spatial,
            &mut visited,
            &mut queue,
            &mut accepted,
        )?;

        let tb_bits = cfg.time_bits(opts.level);
        let t_mask = if tb_bits == 0 {
            0
        } else {
            (1u64 << tb_bits) - 1
        };
        let epoch = (k >> tb_bits) as u32;
        let t_local = if tb_bits == 0 { 0 } else { k & t_mask };

        for &cell in &accepted {
            let (base_face, i, j, kind) = hex_cell_to_lattice(grid, cell)?;
            for z in z_lo..=z_hi {
                let key = SpacetimeKey::encode_lattice(
                    cfg,
                    epoch,
                    base_face,
                    u64::from(i),
                    j,
                    z,
                    t_local,
                    opts.level,
                    kind,
                )?;
                intervals.push(KeyInterval::from_amr_key(key)?);
            }
        }

        if intervals.len() > opts.max_intervals.saturating_mul(8).max(65_536) {
            intervals = normalize_intervals(intervals, opts.coalesce_gap);
            if intervals.len() > opts.max_intervals.saturating_mul(4).max(32_768) {
                return Err(OrbitalError::ResourceLimit);
            }
        }
    }

    let coalesced = normalize_intervals(intervals, opts.coalesce_gap);
    if coalesced.len() > opts.max_intervals {
        return Err(OrbitalError::ResourceLimit);
    }
    Ok(coalesced)
}

/// Detect all pairwise 4D spatiotemporal conflicts across a swarm of indexed UAV corridors
/// purely via `u128` interval sweep, returning an explicit error if any overlapping interval
/// contains corrupt keys or exceeds `MAX_DECOMPOSED_BLOCKS`.
pub fn try_detect_corridor_conflicts(
    corridors: &[(usize, Vec<KeyInterval>)],
) -> Result<Vec<CorridorConflict>, OrbitalError> {
    let mut conflicts = Vec::new();
    let sorted_flags: Vec<bool> = corridors
        .iter()
        .map(|(_, ivs)| is_strictly_normalized(ivs))
        .collect();

    for i in 0..corridors.len() {
        let (uav_a, ref ivs_a) = corridors[i];
        if ivs_a.is_empty() {
            continue;
        }
        for j in (i + 1)..corridors.len() {
            let (uav_b, ref ivs_b) = corridors[j];
            if ivs_b.is_empty() {
                continue;
            }
            if sorted_flags[i] && sorted_flags[j] && !interval_set_intersects(ivs_a, ivs_b) {
                continue;
            }
            let overlap = intersect_intervals(ivs_a, ivs_b);
            if overlap.is_empty() {
                continue;
            }
            let first_conflict_time_s = earliest_time_in_intervals(&overlap)?;
            conflicts.push(CorridorConflict {
                uav_a,
                uav_b,
                overlap_intervals: overlap,
                first_conflict_time_s,
            });
        }
    }

    conflicts.sort_by(|a, b| {
        a.first_conflict_time_s
            .total_cmp(&b.first_conflict_time_s)
            .then_with(|| a.uav_a.cmp(&b.uav_a))
            .then_with(|| a.uav_b.cmp(&b.uav_b))
    });
    Ok(conflicts)
}

/// Detect all pairwise 4D spatiotemporal conflicts across a swarm of indexed UAV corridors
/// purely via `u128` interval sweep, decoding exact earliest conflict timestamps directly
/// from the self-describing `SpacetimeKey` overlap intervals.
///
/// For fallible error propagation on corrupt keys or unbounded cross-epoch overlaps,
/// prefer [`try_detect_corridor_conflicts`]. If an overlap exceeds `MAX_DECOMPOSED_BLOCKS`,
/// this non-breaking entry point falls back to the exact minimum valid start timestamp
/// across overlap intervals, or `f64::NAN` if no valid `SpacetimeKey` can be decoded.
pub fn detect_corridor_conflicts(corridors: &[(usize, Vec<KeyInterval>)]) -> Vec<CorridorConflict> {
    let mut conflicts = Vec::new();
    let sorted_flags: Vec<bool> = corridors
        .iter()
        .map(|(_, ivs)| is_strictly_normalized(ivs))
        .collect();

    for i in 0..corridors.len() {
        let (uav_a, ref ivs_a) = corridors[i];
        if ivs_a.is_empty() {
            continue;
        }
        for j in (i + 1)..corridors.len() {
            let (uav_b, ref ivs_b) = corridors[j];
            if ivs_b.is_empty() {
                continue;
            }
            if sorted_flags[i] && sorted_flags[j] && !interval_set_intersects(ivs_a, ivs_b) {
                continue;
            }
            let overlap = intersect_intervals(ivs_a, ivs_b);
            if overlap.is_empty() {
                continue;
            }
            let first_conflict_time_s = earliest_time_in_intervals(&overlap)
                .ok()
                .or_else(|| fallback_earliest_valid_time(&overlap))
                .unwrap_or(f64::NAN);
            conflicts.push(CorridorConflict {
                uav_a,
                uav_b,
                overlap_intervals: overlap,
                first_conflict_time_s,
            });
        }
    }

    conflicts.sort_by(|a, b| {
        a.first_conflict_time_s
            .total_cmp(&b.first_conflict_time_s)
            .then_with(|| a.uav_a.cmp(&b.uav_a))
            .then_with(|| a.uav_b.cmp(&b.uav_b))
    });
    conflicts
}

// =============================================================================
// Internal Geometry, Flooding, AMR Time Extraction, and Refinement Helpers
// =============================================================================

fn normalize_unit(v: Vec3) -> Result<Vec3, OrbitalError> {
    if !v.is_finite() {
        return Err(OrbitalError::InvalidParameter(
            "direction vector must be finite",
        ));
    }
    let len = v.length();
    if !len.is_finite() || len <= 1e-15 {
        return Err(OrbitalError::InvalidParameter(
            "direction vector must be non-zero",
        ));
    }
    Ok(v / len)
}

#[inline]
fn angular_distance(a: Vec3, b: Vec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b))
}

#[inline]
fn off_nadir_from_central_angle(r_m: f64, theta: f64) -> f64 {
    let (sin_t, cos_t) = theta.sin_cos();
    (EARTH_RADIUS_M * sin_t).atan2(r_m - EARTH_RADIUS_M * cos_t)
}

#[inline]
fn elevation_from_central_angle(r_m: f64, theta: f64) -> f64 {
    let (sin_t, cos_t) = theta.sin_cos();
    (r_m * cos_t - EARTH_RADIUS_M).atan2(r_m * sin_t)
}

fn slerp_unit(a: Vec3, b: Vec3, u: f64) -> Vec3 {
    if u <= 0.0 {
        return a;
    }
    if u >= 1.0 {
        return b;
    }
    let omega = angular_distance(a, b);
    if omega < 1e-12 {
        return a;
    }
    if omega >= PI - 1e-9 {
        let ref_axis = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let ortho = a.cross(ref_axis).normalize();
        let (sin_a, cos_a) = (u * PI).sin_cos();
        return (a * cos_a + ortho * sin_a).normalize();
    }
    let sin_o = omega.sin();
    let w0 = ((1.0 - u) * omega).sin() / sin_o;
    let w1 = (u * omega).sin() / sin_o;
    (a * w0 + b * w1).normalize()
}

/// Exact angular distance on the unit sphere from unit vector `p` to short geodesic arc `[a, b]`.
fn distance_to_geodesic_arc(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let cross = a.cross(b);
    let cross_len = cross.length();
    if cross_len <= 1e-12 {
        return angular_distance(p, a).min(angular_distance(p, b));
    }
    let n = cross / cross_len;
    let proj = p - n * p.dot(n);
    let proj_len = proj.length();
    if proj_len > 1e-12 {
        let q = proj / proj_len;
        if a.cross(q).dot(n) >= -1e-12 && q.cross(b).dot(n) >= -1e-12 {
            return p.dot(n).abs().clamp(0.0, 1.0).asin();
        }
    }
    angular_distance(p, a).min(angular_distance(p, b))
}

fn distance_to_arcs(p: Vec3, arcs: &[(Vec3, Vec3)]) -> f64 {
    let mut best = PI;
    for &(a, b) in arcs {
        let d = distance_to_geodesic_arc(p, a, b);
        if d < best {
            best = d;
        }
    }
    best
}

#[inline]
fn query_site_budget(max_cells: usize) -> usize {
    max_cells.saturating_mul(4).clamp(4_096, 8_388_608)
}

fn cell_pad_rad(cfg: SpacetimeConfig, level: u8) -> f64 {
    // 1.0 * dx_rad conservatively bounds the spherical Voronoi circumradius (~0.65 * dx_rad)
    // across all pentakis A4 cells so the triangle inequality guarantees zero missed cells.
    (cfg.dx_meters(level) / EARTH_RADIUS_M).min(PI)
}

fn validate_grid_and_config(
    grid: &HexA3,
    cfg: SpacetimeConfig,
    level: u8,
) -> Result<(), OrbitalError> {
    cfg.validate()?;
    if grid.aperture() != Aperture::Four {
        return Err(SpacetimeError::UnsupportedAperture(grid.aperture()).into());
    }
    let faces = grid.base().faces().len();
    let vertices = grid.base().vertices().len();
    if faces != 60 || vertices != 32 {
        return Err(SpacetimeError::UnsupportedBaseMesh { faces, vertices }.into());
    }
    let max_level = cfg.max_level();
    if level > max_level {
        return Err(SpacetimeError::LevelOutOfRange { level, max_level }.into());
    }
    Ok(())
}

fn time_step_bounds(
    cfg: SpacetimeConfig,
    level: u8,
    t_start_s: f64,
    t_end_s: f64,
) -> Result<(u64, u64, f64), OrbitalError> {
    if !t_start_s.is_finite() || !t_end_s.is_finite() || t_start_s < 0.0 || t_end_s < t_start_s {
        return Err(OrbitalError::InvalidParameter(
            "time bounds must be finite with 0 <= t_start_s <= t_end_s",
        ));
    }
    let dt = cfg.dt_seconds(level);
    if !dt.is_finite() || dt <= 0.0 {
        return Err(OrbitalError::InvalidParameter(
            "time quantum dt_seconds must be positive and finite",
        ));
    }
    let k_start_f = (t_start_s / dt).floor();
    let k_end_f = (t_end_s / dt).floor();
    if !k_start_f.is_finite() || !k_end_f.is_finite() || k_start_f < 0.0 || k_end_f < 0.0 {
        return Err(OrbitalError::InvalidParameter(
            "time steps overflow finite range",
        ));
    }
    let tb = cfg.time_bits(level);
    let max_time_step_u128 = ((1u128 << 20) << tb) - 1;
    let max_time_step = max_time_step_u128.min(u128::from(u64::MAX)) as u64;
    if k_end_f > max_time_step as f64 {
        let overflow_epoch = ((k_end_f as u64) >> tb).max(1u64 << 20);
        return Err(SpacetimeError::EpochOverflow(overflow_epoch).into());
    }
    let k_start = k_start_f as u64;
    let k_end = k_end_f as u64;
    // Check exact epoch overflow after integer cast as well.
    if (k_end >> tb) >= (1u64 << 20) {
        return Err(SpacetimeError::EpochOverflow(k_end >> tb).into());
    }
    if k_end - k_start + 1 > MAX_COVER_STEPS {
        return Err(OrbitalError::ResourceLimit);
    }
    Ok((k_start, k_end, dt))
}

#[allow(clippy::too_many_arguments)]
fn flood_cells_near_arcs(
    grid: &HexA3,
    query: &mut HexQuery<'_>,
    level: u8,
    arcs: &[(Vec3, Vec3)],
    radius_rad: f64,
    max_cells: usize,
    visited: &mut HashSet<u64>,
    queue: &mut VecDeque<HexCell>,
    accepted: &mut Vec<HexCell>,
) -> Result<(), OrbitalError> {
    visited.clear();
    queue.clear();
    accepted.clear();

    // Seed along every sub-arc endpoint and midpoint so disconnected or long narrow capsules stay connected.
    for &(a, b) in arcs {
        let arc_len = angular_distance(a, b);
        let samples = ((arc_len / (radius_rad.max(1e-4) * 0.5)).ceil() as usize).clamp(1, 64);
        for s in 0..=samples {
            let u = (s as f64) / (samples as f64);
            let pt = slerp_unit(a, b, u);
            let seed = query.point_to_cell(pt, level)?;
            if visited.insert(seed.vertex) {
                queue.push_back(seed);
                accepted.push(seed);
                if accepted.len() > max_cells {
                    return Err(OrbitalError::ResourceLimit);
                }
            }
        }
    }

    while let Some(cell) = queue.pop_front() {
        for nb in grid.neighbors(cell)? {
            if !visited.insert(nb.vertex) {
                continue;
            }
            let c_pos = query.center(nb)?;
            if distance_to_arcs(c_pos, arcs) <= radius_rad {
                accepted.push(nb);
                if accepted.len() > max_cells {
                    return Err(OrbitalError::ResourceLimit);
                }
                queue.push_back(nb);
            }
        }
    }
    Ok(())
}

/// Decompose a set of `KeyInterval`s into exact decoded `(t_start, t_end, level, cfg)` AMR blocks.
fn decompose_interval_time_blocks(
    intervals: &[KeyInterval],
) -> Result<Vec<(f64, f64, u8, SpacetimeConfig)>, OrbitalError> {
    let mut blocks = Vec::new();
    for &iv in intervals {
        if iv.start > iv.end {
            continue;
        }
        // Handle degenerate single-key intervals first.
        if iv.start == iv.end {
            if let Ok(dec) = iv.start.decode_lattice() {
                if blocks.len() >= MAX_DECOMPOSED_BLOCKS {
                    return Err(OrbitalError::ResourceLimit);
                }
                let dt = dec.config.dt_seconds(dec.level);
                let t0 = dec.time_step() as f64 * dt;
                blocks.push((t0, t0 + dt, dec.level, dec.config));
                continue;
            }
        }

        let cfg = iv.start.config()?;
        let max_level = cfg.max_level();
        let min_shift = 8 + (MAX_PAYLOAD_BITS - cfg.payload_bits(max_level));
        let min_mask = (1u128 << min_shift) - 1;

        let same_header = (iv.start.0 >> 112) == (iv.end.0 >> 112);
        let amr_aligned =
            same_header && (iv.start.0 & min_mask) == 0 && (iv.end.0 & min_mask) == min_mask;

        if !amr_aligned {
            // Fallback for non-AMR manually constructed key ranges.
            if let Ok(dec) = iv.start.decode_lattice() {
                if blocks.len() >= MAX_DECOMPOSED_BLOCKS {
                    return Err(OrbitalError::ResourceLimit);
                }
                let dt = dec.config.dt_seconds(dec.level);
                let t0 = dec.time_step() as f64 * dt;
                blocks.push((t0, t0 + dt, dec.level, dec.config));
            }
            if iv.end != iv.start {
                if let Ok(dec) = iv.end.decode_lattice() {
                    if blocks.len() >= MAX_DECOMPOSED_BLOCKS {
                        return Err(OrbitalError::ResourceLimit);
                    }
                    let dt = dec.config.dt_seconds(dec.level);
                    let t0 = dec.time_step() as f64 * dt;
                    blocks.push((t0, t0 + dt, dec.level, dec.config));
                }
            }
            continue;
        }

        let header_bits = iv.start.0 >> 112;
        let mut cur = iv.start.0;
        while cur <= iv.end.0 {
            if (cur >> 112) != header_bits {
                break;
            }
            let face_sfc = ((cur >> 86) & 0x3F) as u8;
            if face_sfc >= 60 {
                // Skip invalid 6-bit face slots 60..63 to the next epoch boundary.
                let next_epoch = (cur >> 92).checked_add(1);
                match next_epoch {
                    Some(ep) => {
                        let next_cur = ep << 92;
                        if (next_cur >> 112) != header_bits || next_cur > iv.end.0 {
                            break;
                        }
                        cur = next_cur;
                        continue;
                    }
                    None => break,
                }
            }

            if blocks.len() >= MAX_DECOMPOSED_BLOCKS {
                return Err(OrbitalError::ResourceLimit);
            }

            // Pick the coarsest valid AMR level `l` aligned to `cur` and fitting within `[cur, iv.end]`.
            let mut chosen_level = max_level;
            let mut chosen_shift = min_shift;
            let remaining = iv.end.0 - cur;
            for l in 0..=max_level {
                let sh = 8 + (MAX_PAYLOAD_BITS - cfg.payload_bits(l));
                let w_minus_1 = (1u128 << sh) - 1;
                if (cur & w_minus_1) == 0 && remaining >= w_minus_1 {
                    chosen_level = l;
                    chosen_shift = sh;
                    break;
                }
            }

            let key_l = SpacetimeKey(cur | u128::from(chosen_level));
            let dec = key_l.decode_lattice()?;
            let dt = cfg.dt_seconds(chosen_level);
            let t0 = dec.time_step() as f64 * dt;
            blocks.push((t0, t0 + dt, chosen_level, cfg));

            let w_minus_1 = (1u128 << chosen_shift) - 1;
            if remaining == w_minus_1 {
                break;
            }
            cur += 1u128 << chosen_shift;
        }
    }
    Ok(blocks)
}

fn earliest_time_in_intervals(intervals: &[KeyInterval]) -> Result<f64, OrbitalError> {
    let blocks = decompose_interval_time_blocks(intervals)?;
    blocks
        .iter()
        .map(|&(t0, _, _, _)| t0)
        .min_by(f64::total_cmp)
        .ok_or(OrbitalError::InvalidParameter(
            "cannot extract time from empty or unparseable interval set",
        ))
}

/// O(|intervals|) bounded fallback extracting the minimum valid start timestamp from
/// intervals when full block decomposition hits `MAX_DECOMPOSED_BLOCKS`. Returns `None`
/// if no valid `SpacetimeKey` can be decoded from any interval.
fn fallback_earliest_valid_time(intervals: &[KeyInterval]) -> Option<f64> {
    let mut best: Option<f64> = None;
    let mut consider = |t: f64| {
        if t.is_finite() {
            best = Some(match best {
                Some(cur) => cur.min(t),
                None => t,
            });
        }
    };
    for &iv in intervals {
        if iv.start > iv.end {
            continue;
        }
        if let Ok(dec) = iv.start.decode_lattice() {
            consider(dec.time_step() as f64 * dec.config.dt_seconds(dec.level));
            continue;
        }
        if let Ok(cfg) = iv.start.config() {
            let max_level = cfg.max_level();
            let min_shift = 8 + (MAX_PAYLOAD_BITS - cfg.payload_bits(max_level));
            let min_mask = (1u128 << min_shift) - 1;
            let header_bits = iv.start.0 >> 112;
            if header_bits == (iv.end.0 >> 112)
                && (iv.start.0 & min_mask) == 0
                && (iv.end.0 & min_mask) == min_mask
            {
                let mut cur = iv.start.0;
                if ((cur >> 86) & 0x3F) >= 60 {
                    if let Some(ep) = (cur >> 92).checked_add(1) {
                        let next_cur = ep << 92;
                        if (next_cur >> 112) == header_bits && next_cur <= iv.end.0 {
                            cur = next_cur;
                        }
                    }
                }
                if ((cur >> 86) & 0x3F) < 60 && cur <= iv.end.0 {
                    let remaining = iv.end.0 - cur;
                    let mut chosen_level = max_level;
                    for l in 0..=max_level {
                        let sh = 8 + (MAX_PAYLOAD_BITS - cfg.payload_bits(l));
                        let w_minus_1 = (1u128 << sh) - 1;
                        if (cur & w_minus_1) == 0 && remaining >= w_minus_1 {
                            chosen_level = l;
                            break;
                        }
                    }
                    if let Ok(dec) = SpacetimeKey(cur | u128::from(chosen_level)).decode_lattice() {
                        consider(dec.time_step() as f64 * cfg.dt_seconds(chosen_level));
                    }
                }
            }
        }
        if iv.end != iv.start {
            if let Ok(dec) = iv.end.decode_lattice() {
                consider(dec.time_step() as f64 * dec.config.dt_seconds(dec.level));
            }
        }
    }
    best
}

/// Extract merged contiguous candidate time windows `(t_start, t_end, matched_keys, min_dt)`
/// from a satellite/target overlap interval set.
fn extract_merged_time_windows(
    overlap: &[KeyInterval],
) -> Result<Vec<(f64, f64, usize, f64)>, OrbitalError> {
    let blocks = decompose_interval_time_blocks(overlap)?;
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    let ref_level = blocks.iter().map(|b| b.2).max().unwrap_or(0);
    let mut spans: Vec<(f64, f64, usize, f64)> = blocks
        .into_iter()
        .map(|(t0, t1, level, cfg)| {
            let diff = cfg
                .payload_bits(ref_level)
                .saturating_sub(cfg.payload_bits(level));
            let weight = if diff >= usize::BITS {
                usize::MAX
            } else {
                1usize << diff
            };
            (t0, t1, weight, cfg.dt_seconds(level))
        })
        .collect();

    spans.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut merged: Vec<(f64, f64, usize, f64)> = Vec::new();
    let mut cur = spans[0];
    for next in spans.into_iter().skip(1) {
        let tol = 1e-6 * cur.3.max(next.3).max(1.0);
        if next.0 <= cur.1 + tol {
            cur.1 = cur.1.max(next.1);
            cur.2 = cur.2.saturating_add(next.2);
            cur.3 = cur.3.min(next.3);
        } else {
            merged.push(cur);
            cur = next;
        }
    }
    merged.push(cur);
    Ok(merged)
}

#[allow(clippy::too_many_arguments)]
fn refine_visibility_passes(
    sat_id: usize,
    orbit: &KeplerianOrbit,
    target_center: Vec3,
    target_radius_rad: f64,
    win_start: f64,
    win_end: f64,
    matched_keys: usize,
    step_dt: f64,
    out: &mut Vec<RevisitHit>,
) -> Result<(), OrbitalError> {
    let margin_fn = |t: f64| -> Result<f64, OrbitalError> {
        let st = orbit.propagate_ecef(t)?;
        let theta = angular_distance(st.subsatellite_unit, target_center);
        Ok(theta - target_radius_rad - st.earth_central_swath_rad)
    };
    let off_nadir_fn = |t: f64| -> Result<f64, OrbitalError> {
        let st = orbit.propagate_ecef(t)?;
        let theta = angular_distance(st.subsatellite_unit, target_center);
        let theta_eff = (theta - target_radius_rad).max(0.0);
        Ok(off_nadir_from_central_angle(
            st.position_m.length(),
            theta_eff,
        ))
    };

    let span = (win_end - win_start).max(0.0);
    if span == 0.0 {
        if margin_fn(win_start)? <= 0.0 {
            out.push(RevisitHit {
                sat_id,
                t_start_s: win_start,
                t_end_s: win_start,
                min_off_nadir_rad: off_nadir_fn(win_start)?,
                matched_keys,
            });
        }
        return Ok(());
    }

    let max_ang_rate = orbit.max_ecef_angular_rate_rad_s();
    let target_sub_dt = (step_dt / 8.0).clamp(0.25, 2.0);
    // Bound sampling step dt on long merged windows so each sample advances at most ~10 deg
    // (preserving unimodality for golden-section grazing search) within a hard sample budget.
    let max_safe_dt = (10.0_f64.to_radians() / max_ang_rate).clamp(1.0, 60.0);
    let base_samples = (span / target_sub_dt).ceil().clamp(4.0, 16_384.0);
    let min_safe_samples = (span / max_safe_dt).ceil();
    let req_samples = base_samples.max(min_safe_samples);
    if !req_samples.is_finite() || req_samples > (MAX_REFINE_SAMPLES as f64) {
        return Err(OrbitalError::ResourceLimit);
    }
    let n_samples = req_samples as usize;
    let dt = span / (n_samples as f64);
    let grazing_tol = (0.5 * dt * max_ang_rate + 0.02).min(PI);

    let mut in_pass = false;
    let mut pass_start = win_start;
    let mut prev_t = win_start;
    let mut prev_m = margin_fn(win_start)?;

    if prev_m <= 0.0 {
        in_pass = true;
        pass_start = win_start;
    }

    let mut passes: Vec<(f64, f64)> = Vec::new();
    for s in 1..=n_samples {
        let cur_t = if s == n_samples {
            win_end
        } else {
            win_start + (s as f64) * dt
        };
        let cur_m = margin_fn(cur_t)?;

        if !in_pass && cur_m <= 0.0 {
            pass_start = bisect_root(prev_t, cur_t, prev_m, cur_m, &margin_fn)?;
            in_pass = true;
        } else if in_pass && cur_m > 0.0 {
            let pass_end = bisect_root(prev_t, cur_t, prev_m, cur_m, &margin_fn)?;
            passes.push((pass_start, pass_end));
            in_pass = false;
        } else if !in_pass && prev_m.min(cur_m) < grazing_tol {
            // Check for a brief sub-step grazing pass where margin dips below 0 between samples.
            let (t_min, m_min) = golden_section_min(prev_t, cur_t, &margin_fn)?;
            if m_min <= 0.0 {
                let enter = bisect_root(prev_t, t_min, prev_m, m_min, &margin_fn)?;
                let exit = bisect_root(t_min, cur_t, m_min, cur_m, &margin_fn)?;
                passes.push((enter, exit));
            }
        }

        prev_t = cur_t;
        prev_m = cur_m;
    }
    if in_pass {
        passes.push((pass_start, win_end));
    }

    for (t_a, t_b) in passes {
        // Coarse bracket for minimum off-nadir inside the pass, then golden-section refinement.
        let p_samples = (((t_b - t_a) / dt).ceil() as usize).clamp(4, 256);
        let p_dt = (t_b - t_a) / (p_samples as f64);
        let mut best_t = t_a;
        let mut best_val = off_nadir_fn(t_a)?;
        for i in 1..=p_samples {
            let ti = if i == p_samples {
                t_b
            } else {
                t_a + (i as f64) * p_dt
            };
            let v = off_nadir_fn(ti)?;
            if v < best_val {
                best_val = v;
                best_t = ti;
            }
        }
        let lo = (best_t - p_dt).max(t_a);
        let hi = (best_t + p_dt).min(t_b);
        let (_, refined_min) = if hi > lo {
            golden_section_min(lo, hi, &off_nadir_fn)?
        } else {
            (best_t, best_val)
        };
        out.push(RevisitHit {
            sat_id,
            t_start_s: t_a,
            t_end_s: t_b,
            min_off_nadir_rad: best_val.min(refined_min),
            matched_keys,
        });
    }

    Ok(())
}

fn peak_elevation_over_interval(
    orbit: &KeplerianOrbit,
    target_center: Vec3,
    target_radius_rad: f64,
    t_a: f64,
    t_b: f64,
) -> Result<f64, OrbitalError> {
    let neg_el_fn = |t: f64| -> Result<f64, OrbitalError> {
        let st = orbit.propagate_ecef(t)?;
        let theta = angular_distance(st.subsatellite_unit, target_center);
        let theta_eff = (theta - target_radius_rad).max(0.0);
        Ok(-elevation_from_central_angle(
            st.position_m.length(),
            theta_eff,
        ))
    };
    if t_b <= t_a {
        return Ok(-neg_el_fn(t_a)?);
    }
    let samples = (((t_b - t_a) / 2.0).ceil() as usize).clamp(8, 256);
    let dt = (t_b - t_a) / (samples as f64);
    let mut best_t = t_a;
    let mut best_neg = neg_el_fn(t_a)?;
    for i in 1..=samples {
        let ti = if i == samples {
            t_b
        } else {
            t_a + (i as f64) * dt
        };
        let v = neg_el_fn(ti)?;
        if v < best_neg {
            best_neg = v;
            best_t = ti;
        }
    }
    let lo = (best_t - dt).max(t_a);
    let hi = (best_t + dt).min(t_b);
    let (_, refined_neg) = if hi > lo {
        golden_section_min(lo, hi, &neg_el_fn)?
    } else {
        (best_t, best_neg)
    };
    Ok(-(best_neg.min(refined_neg)))
}

fn bisect_root<F>(mut a: f64, mut b: f64, mut fa: f64, fb: f64, f: &F) -> Result<f64, OrbitalError>
where
    F: Fn(f64) -> Result<f64, OrbitalError>,
{
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    for _ in 0..36 {
        let m = 0.5 * (a + b);
        if (b - a) <= 1e-6 {
            return Ok(m);
        }
        let fm = f(m)?;
        if fm == 0.0 {
            return Ok(m);
        }
        if (fa > 0.0) == (fm > 0.0) {
            a = m;
            fa = fm;
        } else {
            b = m;
        }
    }
    Ok(0.5 * (a + b))
}

fn golden_section_min<F>(mut a: f64, mut b: f64, f: &F) -> Result<(f64, f64), OrbitalError>
where
    F: Fn(f64) -> Result<f64, OrbitalError>,
{
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut c = b - INV_PHI * (b - a);
    let mut d = a + INV_PHI * (b - a);
    let mut fc = f(c)?;
    let mut fd = f(d)?;
    for _ in 0..42 {
        if (b - a) <= 1e-7 {
            break;
        }
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - INV_PHI * (b - a);
            fc = f(c)?;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + INV_PHI * (b - a);
            fd = f(d)?;
        }
    }
    let mid = 0.5 * (a + b);
    let fmid = f(mid)?;
    if fc <= fd && fc <= fmid {
        Ok((c, fc))
    } else if fd <= fmid {
        Ok((d, fd))
    } else {
        Ok((mid, fmid))
    }
}
