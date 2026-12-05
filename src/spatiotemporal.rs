//! Aspect-parameterized CFL-coupled 4D spatiotemporal 128-bit hexagonal indexing.
//!
//! Implements the `catalan-st-v1` 128-bit key specification over the Catalan
//! pentakis dodecahedral base mesh (60 faces, 32 vertices) and Aperture-4
//! primal/dual hierarchy (`HexA3` with `Aperture::Four`):
//!
//! ```text
//! Bit: 127..124 123..122 121 120..116 115..112 111..92  91..86  85..8            7..5  4..0
//!     +--------+--------+---+--------+--------+--------+-------+----------------+-----+-----+
//!     |  ver   | regime | c | gam+16 | z_on   | epoch  | f_sfc | st_payload(78) | knd | lvl |
//!     +--------+--------+---+--------+--------+--------+-------+----------------+-----+-----+
//! ```
//!
//! Key architectural invariants:
//! - **Aspect-parameterized CFL coupling**: 2-bit PDE regime (`Hyperbolic`
//!   $\Delta t \propto \Delta x$ vs `Diffusive` $\Delta t \propto \Delta x^2$,
//!   in 2D+1D or thin-shell 3D+1D) plus 5-bit binary speed/diffusivity exponent
//!   $\gamma \in [-16, +15]$, bounding CFL shear to $\le \sqrt{2}$.
//! - **Thin-shell vertical onset (`z_onset`)**: delays vertical bit-interleaving
//!   until horizontal resolution matches atmospheric/oceanic shell depth while
//!   preserving strict MSB prefix nesting for LTS-AMR subcycling.
//! - **Exact $O(L)$ integer bijection** between `catalan-dggs` Aperture-4 dual
//!   hex `HexCell` IDs (and primal A4 faces) and canonical barycentric lattice
//!   coordinates `(base_face in 0..60, i, j, CellKind)`.
//! - **Exact 2D/3D/4D/5D Morton & Skilling (2004) Hilbert** bijections with
//!   unit-step ($L_1 = 1$) continuity and exact MSB prefix preservation.

use crate::hex_a3::{Aperture, HexA3, HexCell, HexError};

/// Key format version for `catalan-st-v1` (upper nibble `0x1`; `0x0` is reserved
/// so static spatial `u128` ranks never collide with spatiotemporal keys).
pub const KEY_VERSION: u8 = 1;

/// Maximum number of interleaved space-time payload bits in a 128-bit key.
pub const MAX_PAYLOAD_BITS: u32 = 78;

/// Base-2 exponent of the hyperbolic dyadic SI reference time quantum:
/// $\tau_0 = 2^{22}\text{ s} = 4{,}194{,}304\text{ s} \approx 48.545\text{ days}$.
pub const HYPERBOLIC_BASE_TIME_EXP: i32 = 22;

/// Base-2 exponent of the diffusive dyadic SI reference time quantum:
/// $\tau_{0,\text{diff}} = 2^{44}\text{ s}$.
pub const DIFFUSIVE_BASE_TIME_EXP: i32 = 44;

/// Asymptotic level-0 Catalan Aperture-4 cell length scale on WGS84 authalic Earth:
/// $\Delta x_0 = \sqrt{4\pi R_{\text{WGS84}}^2 / 30} \approx 4{,}123{,}370.877\text{ m}$.
pub const DX0_METERS: f64 = 4_123_370.877_183_248_3;

/// Reference hyperbolic phase speed at $\gamma = 0$: $\Delta x_0 / 2^{22}\text{ s} \approx 0.983088\text{ m/s}$.
pub const C0_MPS: f64 = DX0_METERS / ((1u64 << 22) as f64);

/// Reference diffusivity at $\gamma = 0$: $\Delta x_0^2 / 2^{44}\text{ s} \approx 0.966462\text{ m}^2/\text{s}$.
pub const D0_M2PS: f64 = (DX0_METERS * DX0_METERS) / ((1u64 << 44) as f64);

/// Exact Hamiltonian cycle over the 60-face Catalan pentakis dodecahedron dual
/// graph (`pentakis_seed()`). Every consecutive pair `(SFC_TO_FACE[k], SFC_TO_FACE[(k+1)%60])`
/// shares a base-mesh edge.
pub const SFC_TO_FACE: [u8; 60] = [
    0, 12, 11, 13, 22, 52, 23, 48, 34, 32, 45, 20, 49, 19, 50, 21, 14, 1, 18, 47, 16, 46, 31, 44,
    30, 33, 36, 35, 37, 51, 26, 53, 24, 10, 25, 55, 40, 38, 39, 42, 41, 54, 29, 56, 27, 8, 9, 6, 5,
    7, 28, 58, 43, 57, 17, 59, 15, 4, 2, 3,
];

/// Inverse lookup table mapping physical pentakis `base_face` (`0..60`) to its
/// Hamiltonian SFC rank (`0..60`).
pub const FACE_TO_SFC: [u8; 60] = [
    0, 17, 58, 59, 57, 48, 47, 49, 45, 46, 33, 2, 1, 3, 16, 56, 20, 54, 18, 13, 11, 15, 4, 6, 32,
    34, 30, 44, 50, 42, 24, 22, 9, 25, 8, 27, 26, 28, 37, 38, 36, 40, 39, 52, 23, 10, 21, 19, 7,
    12, 14, 29, 5, 31, 41, 35, 43, 53, 51, 55,
];

/// Typed errors for spatiotemporal indexing, decoding, and validation.
#[derive(Debug, thiserror::Error)]
pub enum SpacetimeError {
    #[error("unsupported key version {0}; expected {KEY_VERSION}")]
    InvalidVersion(u8),
    #[error("invalid spatiotemporal regime code {0}")]
    InvalidRegime(u8),
    #[error("invalid space-filling curve code {0}")]
    InvalidCurve(u8),
    #[error("invalid cell kind code {0}")]
    InvalidCellKind(u8),
    #[error("incompatible cell kind {kind:?} for {expected}")]
    IncompatibleCellKind {
        kind: CellKind,
        expected: &'static str,
    },
    #[error("gamma exponent {0} out of range -16..=15")]
    InvalidGamma(i8),
    #[error("z_onset {z_onset} invalid for regime {regime:?}")]
    InvalidZOnset {
        regime: SpacetimeRegime,
        z_onset: u8,
    },
    #[error("level {level} exceeds maximum {max_level} for configured regime")]
    LevelOutOfRange { level: u8, max_level: u8 },
    #[error("epoch {0} exceeds 20-bit capacity")]
    EpochOverflow(u64),
    #[error("base face {0} out of range 0..60")]
    InvalidBaseFace(u8),
    #[error("coordinate {name}={value} exceeds {bits}-bit limit")]
    CoordinateOutOfRange {
        name: &'static str,
        value: u64,
        bits: u8,
    },
    #[error("invalid bit width {bits} for {dims}D transform")]
    InvalidBitWidth { dims: usize, bits: u8 },
    #[error("invalid physical parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("raw A4 digit cell kind requires Morton curve")]
    A4DigitsRequiresMorton,
    #[error("level 0 key has no coarser AMR parent")]
    NoParentAtLevelZero,
    #[error("spatiotemporal indexing requires Aperture::Four (found {0:?})")]
    UnsupportedAperture(Aperture),
    #[error(
        "spatiotemporal indexing requires 60-face/32-vertex Catalan pentakis base (found {faces} faces, {vertices} vertices)"
    )]
    UnsupportedBaseMesh { faces: usize, vertices: usize },
    #[error("primal face {face} out of range for level {level}")]
    InvalidPrimalFace { level: u8, face: u64 },
    #[error("integer domain overflow")]
    Overflow,
    #[error(transparent)]
    Hex(#[from] HexError),
}

/// PDE scaling law and dimensionality embedded in bits `123..122`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum SpacetimeRegime {
    /// Hyperbolic 2D+1D ($\Delta t \propto \Delta x$, 3 bits/level: `i, j, t`).
    Hyperbolic2D1D = 0,
    /// Diffusive/parabolic 2D+1D ($\Delta t \propto \Delta x^2$, 4 bits/level: `i, j, t_hi, t_lo`).
    Diffusive2D1D = 1,
    /// Hyperbolic 3D+1D ($\Delta t \propto \Delta x$, 3 bits/level for $k < z_{\text{onset}}$,
    /// 4 bits/level `i, j, z, t` for $k \ge z_{\text{onset}}$).
    Hyperbolic3D1D = 2,
    /// Diffusive/parabolic 3D+1D ($\Delta t \propto \Delta x^2$, 4 bits/level for $k < z_{\text{onset}}$,
    /// 5 bits/level `i, j, z, t_hi, t_lo` for $k \ge z_{\text{onset}}$).
    Diffusive3D1D = 3,
}

impl SpacetimeRegime {
    pub fn from_u8(v: u8) -> Result<Self, SpacetimeError> {
        match v {
            0 => Ok(Self::Hyperbolic2D1D),
            1 => Ok(Self::Diffusive2D1D),
            2 => Ok(Self::Hyperbolic3D1D),
            3 => Ok(Self::Diffusive3D1D),
            _ => Err(SpacetimeError::InvalidRegime(v)),
        }
    }

    pub const fn is_3d(self) -> bool {
        matches!(self, Self::Hyperbolic3D1D | Self::Diffusive3D1D)
    }

    pub const fn is_diffusive(self) -> bool {
        matches!(self, Self::Diffusive2D1D | Self::Diffusive3D1D)
    }
}

/// Space-filling curve selector embedded in bit `121`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum SpacetimeCurve {
    /// Space-Time Morton (Z-order) bit-interleaving.
    Morton = 0,
    /// Space-Time Skilling (2004) Hilbert curve.
    Hilbert = 1,
}

impl SpacetimeCurve {
    pub fn from_u8(v: u8) -> Result<Self, SpacetimeError> {
        match v {
            0 => Ok(Self::Morton),
            1 => Ok(Self::Hilbert),
            _ => Err(SpacetimeError::InvalidCurve(v)),
        }
    }
}

/// Cell geometry & boundary-anchor discriminator embedded in bits `7..5`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum CellKind {
    /// Dual hexagonal vertex at lattice `(i, j)` with $0 \le i, j < 2^L$.
    HexStandard = 0,
    /// Dual hexagonal base corner `A = (2^L, 0)`, keyed at `(2^L - 1, 0)` for locality.
    HexCornerA = 1,
    /// Dual hexagonal base corner `C = (0, 2^L)`, keyed at `(0, 2^L - 1)` for locality.
    HexCornerC = 2,
    /// Primal Aperture-4 triangle with same orientation as its base face ($i + j \le 2^L - 1$).
    PrimalTriUp = 4,
    /// Primal Aperture-4 triangle with inverted orientation ($i + j \le 2^L - 2$).
    PrimalTriDown = 5,
    /// Primal Aperture-4 triangle encoded directly from raw base-4 digits (Morton only).
    PrimalA4Digits = 6,
}

impl CellKind {
    pub fn from_u8(v: u8) -> Result<Self, SpacetimeError> {
        match v {
            0 => Ok(Self::HexStandard),
            1 => Ok(Self::HexCornerA),
            2 => Ok(Self::HexCornerC),
            4 => Ok(Self::PrimalTriUp),
            5 => Ok(Self::PrimalTriDown),
            6 => Ok(Self::PrimalA4Digits),
            _ => Err(SpacetimeError::InvalidCellKind(v)),
        }
    }

    pub const fn is_hex(self) -> bool {
        matches!(
            self,
            Self::HexStandard | Self::HexCornerA | Self::HexCornerC
        )
    }

    pub const fn is_primal(self) -> bool {
        matches!(
            self,
            Self::PrimalTriUp | Self::PrimalTriDown | Self::PrimalA4Digits
        )
    }
}

/// Aspect-parameterized CFL configuration embedded in the 16-bit key header.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SpacetimeConfig {
    pub regime: SpacetimeRegime,
    pub curve: SpacetimeCurve,
    /// Signed binary exponent $\gamma \in [-16, +15]$ scaling the reference speed
    /// ($c_{\text{ref}} = c_0 \cdot 2^\gamma$) or diffusivity ($D_{\text{ref}} = D_0 \cdot 2^\gamma$).
    pub gamma: i8,
    /// Level $z_{\text{onset}} \in [0, 15]$ at which vertical `z` bits begin
    /// interleaving for 3D+1D regimes; must be `0` for 2D+1D regimes.
    pub z_onset: u8,
}

impl SpacetimeConfig {
    /// Construct and validate a `SpacetimeConfig`.
    pub fn new(
        regime: SpacetimeRegime,
        curve: SpacetimeCurve,
        gamma: i8,
        z_onset: u8,
    ) -> Result<Self, SpacetimeError> {
        let cfg = Self {
            regime,
            curve,
            gamma,
            z_onset,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate header field bounds.
    pub fn validate(&self) -> Result<(), SpacetimeError> {
        if !(-16..=15).contains(&self.gamma) {
            return Err(SpacetimeError::InvalidGamma(self.gamma));
        }
        if self.regime.is_3d() {
            if self.z_onset > 15 {
                return Err(SpacetimeError::InvalidZOnset {
                    regime: self.regime,
                    z_onset: self.z_onset,
                });
            }
        } else if self.z_onset != 0 {
            return Err(SpacetimeError::InvalidZOnset {
                regime: self.regime,
                z_onset: self.z_onset,
            });
        }
        Ok(())
    }

    /// Auto-select a hyperbolic configuration for a characteristic wave/advection
    /// speed `speed_mps` (m/s), choosing $\gamma \in [-16, +15]$ so that the CFL
    /// mismatch ratio $\max(c/c_{\text{ref}}, c_{\text{ref}}/c) \le \sqrt{2}$
    /// within the representable speed range $[c_0 \cdot 2^{-16}, c_0 \cdot 2^{15}]$.
    ///
    /// Pass `z_onset = None` for 2D+1D or `Some(z_onset)` for thin-shell 3D+1D.
    pub fn for_wave_speed(
        speed_mps: f64,
        curve: SpacetimeCurve,
        z_onset: Option<u8>,
    ) -> Result<Self, SpacetimeError> {
        if !speed_mps.is_finite() || speed_mps <= 0.0 {
            return Err(SpacetimeError::InvalidParameter(
                "speed_mps must be finite and positive",
            ));
        }
        let gamma = (speed_mps.log2() - C0_MPS.log2())
            .round()
            .clamp(-16.0, 15.0) as i8;
        let (regime, z_on) = match z_onset {
            None => (SpacetimeRegime::Hyperbolic2D1D, 0),
            Some(z) => (SpacetimeRegime::Hyperbolic3D1D, z),
        };
        Self::new(regime, curve, gamma, z_on)
    }

    /// Auto-select a diffusive/parabolic configuration for a characteristic
    /// diffusivity `diffusivity_m2ps` ($\text{m}^2/\text{s}$), choosing
    /// $\gamma \in [-16, +15]$ with mismatch $\le \sqrt{2}$ in range.
    ///
    /// Pass `z_onset = None` for 2D+1D or `Some(z_onset)` for thin-shell 3D+1D.
    pub fn for_diffusivity(
        diffusivity_m2ps: f64,
        curve: SpacetimeCurve,
        z_onset: Option<u8>,
    ) -> Result<Self, SpacetimeError> {
        if !diffusivity_m2ps.is_finite() || diffusivity_m2ps <= 0.0 {
            return Err(SpacetimeError::InvalidParameter(
                "diffusivity_m2ps must be finite and positive",
            ));
        }
        let gamma = (diffusivity_m2ps.log2() - D0_M2PS.log2())
            .round()
            .clamp(-16.0, 15.0) as i8;
        let (regime, z_on) = match z_onset {
            None => (SpacetimeRegime::Diffusive2D1D, 0),
            Some(z) => (SpacetimeRegime::Diffusive3D1D, z),
        };
        Self::new(regime, curve, gamma, z_on)
    }

    /// Characteristic WGS84 authalic cell spacing $\Delta x(L) = \Delta x_0 \cdot 2^{-L}$ (m).
    pub fn dx_meters(&self, level: u8) -> f64 {
        DX0_METERS * 2.0_f64.powi(-i32::from(level))
    }

    /// Exact dyadic SI time quantum $\Delta t(L, \gamma)$ (seconds).
    pub fn dt_seconds(&self, level: u8) -> f64 {
        let exp = if self.regime.is_diffusive() {
            DIFFUSIVE_BASE_TIME_EXP - 2 * i32::from(level) - i32::from(self.gamma)
        } else {
            HYPERBOLIC_BASE_TIME_EXP - i32::from(level) - i32::from(self.gamma)
        };
        2.0_f64.powi(exp)
    }

    /// Reference characteristic wave speed $c_{\text{ref}}(\gamma) = c_0 \cdot 2^\gamma$ (m/s)
    /// for hyperbolic regimes, or `None` for diffusive regimes.
    pub fn reference_speed_mps(&self) -> Option<f64> {
        (!self.regime.is_diffusive()).then(|| C0_MPS * 2.0_f64.powi(i32::from(self.gamma)))
    }

    /// Reference diffusivity $D_{\text{ref}}(\gamma) = D_0 \cdot 2^\gamma$ ($\text{m}^2/\text{s}$)
    /// for diffusive regimes, or `None` for hyperbolic regimes.
    pub fn reference_diffusivity_m2ps(&self) -> Option<f64> {
        self.regime
            .is_diffusive()
            .then(|| D0_M2PS * 2.0_f64.powi(i32::from(self.gamma)))
    }

    /// Maximum spatial level $L$ whose interleaved payload fits in 78 bits.
    pub const fn max_level(&self) -> u8 {
        match self.regime {
            SpacetimeRegime::Hyperbolic2D1D => 26,
            SpacetimeRegime::Diffusive2D1D => 19,
            SpacetimeRegime::Hyperbolic3D1D => {
                let m = (MAX_PAYLOAD_BITS as u16 + self.z_onset as u16) / 4;
                if m > 26 { 26 } else { m as u8 }
            }
            SpacetimeRegime::Diffusive3D1D => {
                let m = (MAX_PAYLOAD_BITS as u16 + self.z_onset as u16) / 5;
                if m > 19 { 19 } else { m as u8 }
            }
        }
    }

    /// Number of vertical bits $B_z$ interleaved at `level`.
    pub const fn vertical_bits(&self, level: u8) -> u8 {
        if self.regime.is_3d() {
            level.saturating_sub(self.z_onset)
        } else {
            0
        }
    }

    /// Number of local temporal bits interleaved at `level`.
    pub const fn time_bits(&self, level: u8) -> u8 {
        if self.regime.is_diffusive() {
            level.saturating_mul(2)
        } else {
            level
        }
    }

    /// Total number of significant interleaved bits in `st_payload` at `level`.
    pub const fn payload_bits(&self, level: u8) -> u32 {
        let l = level as u32;
        let bz = self.vertical_bits(level) as u32;
        match self.regime {
            SpacetimeRegime::Hyperbolic2D1D => 3 * l,
            SpacetimeRegime::Diffusive2D1D => 4 * l,
            SpacetimeRegime::Hyperbolic3D1D => 3 * l + bz,
            SpacetimeRegime::Diffusive3D1D => 4 * l + bz,
        }
    }
}

/// Decoded contents of a 128-bit `SpacetimeKey`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DecodedSpacetime {
    pub version: u8,
    pub config: SpacetimeConfig,
    pub epoch: u32,
    pub base_face: u8,
    /// Lattice `i` in `0..2^L`, or packed `2L`-bit A4 digits if `kind == PrimalA4Digits`.
    pub i: u64,
    /// Lattice `j` in `0..2^L`, or `0` if `kind == PrimalA4Digits`.
    pub j: u32,
    /// Vertical level `z` in `0..2^B_z` (`0` for 2D+1D or when `level <= z_onset`).
    pub z: u32,
    /// Intra-epoch time step (`0..2^L` for hyperbolic, `0..2^(2L)` for diffusive).
    pub t_local: u64,
    pub kind: CellKind,
    pub level: u8,
}

impl DecodedSpacetime {
    /// Reconstruct the global integer time step `(epoch << t_bits) | t_local`.
    ///
    /// Never panics. The fields are public, so a hand-built value may carry a `level`
    /// above `config.max_level()`; for such a value this saturates and returns
    /// `u64::MAX`. Use [`Self::try_time_step`] to get an error instead.
    pub const fn time_step(&self) -> u64 {
        if self.level > self.config.max_level() {
            return u64::MAX;
        }
        let tb = self.config.time_bits(self.level);
        ((self.epoch as u64) << tb) | self.t_local
    }

    /// Reconstruct the global integer time step `(epoch << t_bits) | t_local`, returning
    /// [`SpacetimeError::LevelOutOfRange`] if `level` exceeds `config.max_level()`.
    pub fn try_time_step(&self) -> Result<u64, SpacetimeError> {
        let max_level = self.config.max_level();
        if self.level > max_level {
            return Err(SpacetimeError::LevelOutOfRange {
                level: self.level,
                max_level,
            });
        }
        Ok(self.time_step())
    }
}

// =============================================================================
// Exact n-D Morton (Z-order) and Skilling (2004) Hilbert Curves (D in 2..=5)
// =============================================================================

/// Exact `D`-dimensional MSB-first Morton (Z-order) encoding of `D` `bits`-wide coordinates.
pub fn morton_encode<const D: usize>(coords: [u32; D], bits: u8) -> Result<u128, SpacetimeError> {
    if !(2..=5).contains(&D) || (D as u32) * u32::from(bits) > 128 || bits > 32 {
        return Err(SpacetimeError::InvalidBitWidth { dims: D, bits });
    }
    if bits == 0 {
        if coords.iter().any(|&c| c != 0) {
            return Err(SpacetimeError::CoordinateOutOfRange {
                name: "coord",
                value: u64::from(*coords.iter().max().unwrap_or(&0)),
                bits: 0,
            });
        }
        return Ok(0);
    }
    let limit = 1u64 << bits;
    for &c in &coords {
        if u64::from(c) >= limit {
            return Err(SpacetimeError::CoordinateOutOfRange {
                name: "coord",
                value: u64::from(c),
                bits,
            });
        }
    }
    let mut out = 0u128;
    for k in (0..bits).rev() {
        for &c in &coords {
            out = (out << 1) | u128::from((c >> k) & 1);
        }
    }
    Ok(out)
}

/// Exact inverse of [`morton_encode`].
pub fn morton_decode<const D: usize>(code: u128, bits: u8) -> Result<[u32; D], SpacetimeError> {
    if !(2..=5).contains(&D) || (D as u32) * u32::from(bits) > 128 || bits > 32 {
        return Err(SpacetimeError::InvalidBitWidth { dims: D, bits });
    }
    let total_bits = (D as u32) * u32::from(bits);
    if total_bits < 128 && (code >> total_bits) != 0 {
        return Err(SpacetimeError::Overflow);
    }
    let mut coords = [0u32; D];
    if bits == 0 {
        return Ok(coords);
    }
    for k in (0..bits).rev() {
        let shift = u32::from(k) * (D as u32);
        for (d, slot) in coords.iter_mut().enumerate() {
            let bit = ((code >> (shift + (D - 1 - d) as u32)) & 1) as u32;
            *slot = (*slot << 1) | bit;
        }
    }
    Ok(coords)
}

/// Exact Skilling (2004) `D`-dimensional Hilbert curve encoding (`2 <= D <= 5`).
///
/// Guarantees:
/// - Exact bijection on $[0, 2^{\text{bits}})^D \leftrightarrow [0, 2^{D\cdot\text{bits}})$.
/// - Strict $L_1 = 1$ unit-step continuity between every consecutive $h, h+1$.
/// - Strict MSB prefix preservation: `hilbert_encode(coords, b) >> D == hilbert_encode(coords >> 1, b - 1)`.
pub fn hilbert_encode<const D: usize>(coords: [u32; D], bits: u8) -> Result<u128, SpacetimeError> {
    if !(2..=5).contains(&D) || (D as u32) * u32::from(bits) > 128 || bits > 32 {
        return Err(SpacetimeError::InvalidBitWidth { dims: D, bits });
    }
    if bits == 0 {
        if coords.iter().any(|&c| c != 0) {
            return Err(SpacetimeError::CoordinateOutOfRange {
                name: "coord",
                value: u64::from(*coords.iter().max().unwrap_or(&0)),
                bits: 0,
            });
        }
        return Ok(0);
    }
    let limit = 1u64 << bits;
    for &c in &coords {
        if u64::from(c) >= limit {
            return Err(SpacetimeError::CoordinateOutOfRange {
                name: "coord",
                value: u64::from(c),
                bits,
            });
        }
    }
    let mut x = coords;
    let m: u32 = 1u32 << (bits - 1);
    let mut q = m;
    while q > 1 {
        let p = q - 1;
        for i in 0..D {
            if (x[i] & q) != 0 {
                x[0] ^= p;
            } else {
                let t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
        q >>= 1;
    }
    for i in 1..D {
        x[i] ^= x[i - 1];
    }
    let mut t = 0u32;
    q = m;
    while q > 1 {
        if (x[D - 1] & q) != 0 {
            t ^= q - 1;
        }
        q >>= 1;
    }
    for slot in &mut x {
        *slot ^= t;
    }
    morton_encode(x, bits)
}

/// Exact inverse of [`hilbert_encode`].
pub fn hilbert_decode<const D: usize>(code: u128, bits: u8) -> Result<[u32; D], SpacetimeError> {
    if !(2..=5).contains(&D) || (D as u32) * u32::from(bits) > 128 || bits > 32 {
        return Err(SpacetimeError::InvalidBitWidth { dims: D, bits });
    }
    if bits == 0 {
        if code != 0 {
            return Err(SpacetimeError::Overflow);
        }
        return Ok([0u32; D]);
    }
    let mut x = morton_decode::<D>(code, bits)?;
    let t = x[D - 1] >> 1;
    for i in (1..D).rev() {
        x[i] ^= x[i - 1];
    }
    x[0] ^= t;
    let mut q = 2u64;
    let limit = 1u64 << bits;
    while q < limit {
        let p = (q - 1) as u32;
        let q32 = q as u32;
        for i in (0..D).rev() {
            if (x[i] & q32) != 0 {
                x[0] ^= p;
            } else {
                let swap = (x[0] ^ x[i]) & p;
                x[0] ^= swap;
                x[i] ^= swap;
            }
        }
        q <<= 1;
    }
    Ok(x)
}

fn split_diffusive_time(t_local: u64, level: u8) -> (u32, u32) {
    let mut t_hi = 0u32;
    let mut t_lo = 0u32;
    for k in (0..level).rev() {
        t_hi = (t_hi << 1) | (((t_local >> (2 * k + 1)) & 1) as u32);
        t_lo = (t_lo << 1) | (((t_local >> (2 * k)) & 1) as u32);
    }
    (t_hi, t_lo)
}

fn join_diffusive_time(t_hi: u32, t_lo: u32, level: u8) -> u64 {
    let mut t_local = 0u64;
    for k in (0..level).rev() {
        let hi_b = u64::from((t_hi >> k) & 1);
        let lo_b = u64::from((t_lo >> k) & 1);
        t_local = (t_local << 2) | (hi_b << 1) | lo_b;
    }
    t_local
}

fn interleave_hilbert_diffusive(base_h: u128, t_lo: u32, level: u8, base_dim: u32) -> u128 {
    let mut out = 0u128;
    let mut parity = 0u32;
    let mask = (1u128 << base_dim) - 1;
    for k in (0..level).rev() {
        let chunk = (base_h >> (u32::from(k) * base_dim)) & mask;
        let sub = ((t_lo >> k) & 1) ^ parity;
        out = (out << (base_dim + 1)) | (chunk << 1) | u128::from(sub);
        parity ^= chunk.count_ones() & 1;
    }
    out
}

fn deinterleave_hilbert_diffusive(code: u128, level: u8, base_dim: u32) -> (u128, u32) {
    let mut base_h = 0u128;
    let mut t_lo = 0u32;
    let mut parity = 0u32;
    let step = base_dim + 1;
    let word_mask = (1u128 << step) - 1;
    let chunk_mask = (1u128 << base_dim) - 1;
    for k in (0..level).rev() {
        let word = (code >> (u32::from(k) * step)) & word_mask;
        let chunk = (word >> 1) & chunk_mask;
        let sub = ((word & 1) as u32) ^ parity;
        base_h = (base_h << base_dim) | chunk;
        t_lo = (t_lo << 1) | sub;
        parity ^= chunk.count_ones() & 1;
    }
    (base_h, t_lo)
}

// =============================================================================
// Exact O(L) Integer Bijections: A4 Primal Faces & Dual HexCells <-> Lattice
// =============================================================================

/// Validate that `grid` uses `Aperture::Four` and the 60-face / 32-vertex Catalan
/// pentakis base mesh dimensions.
///
/// Note: The Hamiltonian edge-adjacency property of [`SFC_TO_FACE`] / [`FACE_TO_SFC`]
/// specifically applies to the canonical `pentakis_seed()` face ordering.
fn validate_a4_pentakis(grid: &HexA3) -> Result<(), SpacetimeError> {
    if grid.aperture() != Aperture::Four {
        return Err(SpacetimeError::UnsupportedAperture(grid.aperture()));
    }
    let faces = grid.base().faces().len();
    let vertices = grid.base().vertices().len();
    if faces != 60 || vertices != 32 {
        return Err(SpacetimeError::UnsupportedBaseMesh { faces, vertices });
    }
    Ok(())
}

/// Exact $O(L)$ integer descent returning `(base_face, [(i0, j0), (i1, j1), (i2, j2)])`
/// in the dyadic barycentric lattice $[0, 2^L]^2$ for an Aperture-4 primal face ID.
pub fn a4_face_to_lattice_vertices(
    level: u8,
    face_id: u64,
) -> Result<(u8, [(u32, u32); 3]), SpacetimeError> {
    if level > 29 {
        return Err(SpacetimeError::LevelOutOfRange {
            level,
            max_level: 29,
        });
    }
    let base_face_u64 = face_id >> (2 * u32::from(level));
    if base_face_u64 >= 60 {
        return Err(SpacetimeError::InvalidPrimalFace {
            level,
            face: face_id,
        });
    }
    let s = 1u32 << level;
    let mut v0 = (0u32, 0u32);
    let mut v1 = (s, 0u32);
    let mut v2 = (0u32, s);
    for k in (0..level).rev() {
        let d = ((face_id >> (2 * u32::from(k))) & 3) as u8;
        let ab = ((v0.0 + v1.0) >> 1, (v0.1 + v1.1) >> 1);
        let bc = ((v1.0 + v2.0) >> 1, (v1.1 + v2.1) >> 1);
        let ca = ((v2.0 + v0.0) >> 1, (v2.1 + v0.1) >> 1);
        match d {
            0 => (v0, v1, v2) = (v0, ab, ca),
            1 => (v0, v1, v2) = (ab, v1, bc),
            2 => (v0, v1, v2) = (ca, bc, v2),
            _ => (v0, v1, v2) = (ab, bc, ca),
        }
    }
    Ok((base_face_u64 as u8, [v0, v1, v2]))
}

/// Exact bijection: Aperture-4 primal face ID $\to$ `(base_face, i, j, is_down)`.
pub fn a4_face_to_tri_ij(level: u8, face_id: u64) -> Result<(u8, u32, u32, bool), SpacetimeError> {
    let (base_face, verts) = a4_face_to_lattice_vertices(level, face_id)?;
    let i = verts[0].0.min(verts[1].0).min(verts[2].0);
    let j = verts[0].1.min(verts[1].1).min(verts[2].1);
    let sum: u64 = verts
        .iter()
        .map(|&(x, y)| u64::from(x) + u64::from(y))
        .sum();
    let is_down = sum == 3 * (u64::from(i) + u64::from(j)) + 4;
    Ok((base_face, i, j, is_down))
}

/// Exact $O(L)$ pure-integer inverse bijection: `(base_face, i, j, is_down)` $\to$ primal A4 face ID.
pub fn tri_ij_to_a4_face(
    level: u8,
    base_face: u8,
    i: u32,
    j: u32,
    is_down: bool,
) -> Result<u64, SpacetimeError> {
    if level > 29 {
        return Err(SpacetimeError::LevelOutOfRange {
            level,
            max_level: 29,
        });
    }
    if base_face >= 60 {
        return Err(SpacetimeError::InvalidBaseFace(base_face));
    }
    let n = 1u64 << level;
    let sum = u64::from(i) + u64::from(j);
    let max_sum = if is_down {
        if n < 2 {
            return Err(SpacetimeError::CoordinateOutOfRange {
                name: "i+j (down)",
                value: sum,
                bits: level,
            });
        }
        n - 2
    } else {
        n - 1
    };
    if sum > max_sum {
        return Err(SpacetimeError::CoordinateOutOfRange {
            name: "i+j",
            value: sum,
            bits: level,
        });
    }
    let cx = 3i128 * i128::from(i) + if is_down { 2 } else { 1 };
    let cy = 3i128 * i128::from(j) + if is_down { 2 } else { 1 };
    let s = 3i128 << level;
    let mut v0 = (0i128, 0i128);
    let mut v1 = (s, 0i128);
    let mut v2 = (0i128, s);
    let mut face = u64::from(base_face);
    for _ in 0..level {
        let ab = ((v0.0 + v1.0) >> 1, (v0.1 + v1.1) >> 1);
        let bc = ((v1.0 + v2.0) >> 1, (v1.1 + v2.1) >> 1);
        let ca = ((v2.0 + v0.0) >> 1, (v2.1 + v0.1) >> 1);
        let children = [(v0, ab, ca), (ab, v1, bc), (ca, bc, v2), (ab, bc, ca)];
        let mut chosen = None;
        for (d, (p0, p1, p2)) in children.into_iter().enumerate() {
            let c0 = (p1.0 - p0.0) * (cy - p0.1) - (p1.1 - p0.1) * (cx - p0.0);
            let c1 = (p2.0 - p1.0) * (cy - p1.1) - (p2.1 - p1.1) * (cx - p1.0);
            let c2 = (p0.0 - p2.0) * (cy - p2.1) - (p0.1 - p2.1) * (cx - p2.0);
            if c0 >= 0 && c1 >= 0 && c2 >= 0 {
                chosen = Some((d as u64, p0, p1, p2));
                break;
            }
        }
        let (d, p0, p1, p2) = chosen.ok_or(SpacetimeError::Overflow)?;
        v0 = p0;
        v1 = p1;
        v2 = p2;
        face = (face << 2) | d;
    }
    Ok(face)
}

/// Exact $O(L)$ canonical bijection mapping an Aperture-4 dual [`HexCell`] to
/// `(base_face in 0..60, i_key, j_key, CellKind)` with `0 <= i_key, j_key < 2^L`.
pub fn hex_cell_to_lattice(
    grid: &HexA3,
    cell: HexCell,
) -> Result<(u8, u32, u32, CellKind), SpacetimeError> {
    validate_a4_pentakis(grid)?;
    let fan = grid.fan(cell)?;
    let (anchor_face, axis) = fan[0];
    let (base_face, verts) = a4_face_to_lattice_vertices(cell.resolution, anchor_face)?;
    let (i, j) = verts[axis];
    if cell.resolution == 0 {
        return Ok(match (i, j) {
            (1, 0) => (base_face, 0, 0, CellKind::HexCornerA),
            (0, 1) => (base_face, 0, 0, CellKind::HexCornerC),
            _ => (base_face, 0, 0, CellKind::HexStandard),
        });
    }
    let n = 1u32 << cell.resolution;
    if i == n {
        Ok((base_face, n - 1, 0, CellKind::HexCornerA))
    } else if j == n {
        Ok((base_face, 0, n - 1, CellKind::HexCornerC))
    } else {
        Ok((base_face, i, j, CellKind::HexStandard))
    }
}

/// Exact $O(L)$ integer inverse recovering [`HexCell`] from canonical lattice coordinates.
pub fn lattice_to_hex_cell(
    grid: &HexA3,
    level: u8,
    base_face: u8,
    i_key: u32,
    j_key: u32,
    kind: CellKind,
) -> Result<HexCell, SpacetimeError> {
    validate_a4_pentakis(grid)?;
    if !kind.is_hex() {
        return Err(SpacetimeError::IncompatibleCellKind {
            kind,
            expected: "dual hex cell",
        });
    }
    if base_face >= 60 {
        return Err(SpacetimeError::InvalidBaseFace(base_face));
    }
    if level > 29 {
        return Err(SpacetimeError::LevelOutOfRange {
            level,
            max_level: 29,
        });
    }
    let n = 1u32 << level;
    if level == 0 {
        if i_key != 0 {
            return Err(SpacetimeError::CoordinateOutOfRange {
                name: "i_key",
                value: u64::from(i_key),
                bits: 0,
            });
        }
        if j_key != 0 {
            return Err(SpacetimeError::CoordinateOutOfRange {
                name: "j_key",
                value: u64::from(j_key),
                bits: 0,
            });
        }
        let corner = match kind {
            CellKind::HexStandard => 0,
            CellKind::HexCornerA => 1,
            CellKind::HexCornerC => 2,
            _ => unreachable!(),
        };
        let vertex = grid.face_vertices(0, u64::from(base_face))?[corner];
        return Ok(HexCell {
            resolution: 0,
            vertex,
        });
    }
    let (i, j) = match kind {
        CellKind::HexCornerA => {
            if i_key != n - 1 || j_key != 0 {
                return Err(SpacetimeError::CoordinateOutOfRange {
                    name: "i_key/j_key (HexCornerA)",
                    value: u64::from(if i_key != n - 1 { i_key } else { j_key }),
                    bits: level,
                });
            }
            (n, 0)
        }
        CellKind::HexCornerC => {
            if i_key != 0 || j_key != n - 1 {
                return Err(SpacetimeError::CoordinateOutOfRange {
                    name: "i_key/j_key (HexCornerC)",
                    value: u64::from(if i_key != 0 { i_key } else { j_key }),
                    bits: level,
                });
            }
            (0, n)
        }
        CellKind::HexStandard => {
            if i_key >= n {
                return Err(SpacetimeError::CoordinateOutOfRange {
                    name: "i_key",
                    value: u64::from(i_key),
                    bits: level,
                });
            }
            if j_key >= n {
                return Err(SpacetimeError::CoordinateOutOfRange {
                    name: "j_key",
                    value: u64::from(j_key),
                    bits: level,
                });
            }
            (i_key, j_key)
        }
        _ => unreachable!(),
    };
    if u64::from(i) + u64::from(j) > u64::from(n) {
        return Err(SpacetimeError::CoordinateOutOfRange {
            name: "i+j",
            value: u64::from(i) + u64::from(j),
            bits: level,
        });
    }
    let (ti, tj) = if i + j < n {
        (i, j)
    } else if i > 0 {
        (i - 1, j)
    } else {
        (0, n - 1)
    };
    let face_id = tri_ij_to_a4_face(level, base_face, ti, tj, false)?;
    let (_, verts) = a4_face_to_lattice_vertices(level, face_id)?;
    let corner = verts
        .iter()
        .position(|&v| v == (i, j))
        .ok_or(SpacetimeError::Overflow)?;
    let vertex = grid.face_vertices(level, face_id)?[corner];
    Ok(HexCell {
        resolution: level,
        vertex,
    })
}

// =============================================================================
// 128-Bit CFL-Coupled Spatiotemporal Key (`SpacetimeKey`)
// =============================================================================

/// Self-describing 128-bit CFL-coupled spatiotemporal index (`catalan-st-v1`).
///
/// Big-endian byte order (`to_be_bytes`) matches numerical `Ord`, enabling direct
/// range pruning in Parquet/Iceberg/Lance/Arrow/RocksDB/Zarr-v3 stores.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct SpacetimeKey(pub u128);

impl SpacetimeKey {
    /// Raw `u128` bit representation.
    pub const fn raw(self) -> u128 {
        self.0
    }

    /// Big-endian 16-byte representation preserving lexicographic sort order.
    pub const fn to_be_bytes(self) -> [u8; 16] {
        self.0.to_be_bytes()
    }

    /// Reconstruct from big-endian 16-byte representation (validates header on decode).
    pub const fn from_be_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_be_bytes(bytes))
    }

    /// Extract spatial refinement level `L` from bits `4..0`.
    pub const fn level(self) -> u8 {
        (self.0 & 0x1F) as u8
    }

    /// Decode the embedded 16-bit header configuration.
    pub fn config(self) -> Result<SpacetimeConfig, SpacetimeError> {
        let ver = ((self.0 >> 124) & 0xF) as u8;
        if ver != KEY_VERSION {
            return Err(SpacetimeError::InvalidVersion(ver));
        }
        let regime = SpacetimeRegime::from_u8(((self.0 >> 122) & 0x3) as u8)?;
        let curve = SpacetimeCurve::from_u8(((self.0 >> 121) & 0x1) as u8)?;
        let gamma = (((self.0 >> 116) & 0x1F) as i8) - 16;
        let z_onset = ((self.0 >> 112) & 0xF) as u8;
        SpacetimeConfig::new(regime, curve, gamma, z_onset)
    }

    /// Encode lattice coordinates directly into a 128-bit `SpacetimeKey`.
    ///
    /// - When `kind == CellKind::PrimalA4Digits`, `i` holds the `2 * level`-bit
    ///   packed Aperture-4 child digits (and `j` must be `0`, `curve == Morton`).
    /// - Otherwise, `i` and `j` are `level`-bit barycentric lattice coordinates.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lattice(
        config: SpacetimeConfig,
        epoch: u32,
        base_face: u8,
        i: u64,
        j: u32,
        z: u32,
        t_local: u64,
        level: u8,
        kind: CellKind,
    ) -> Result<Self, SpacetimeError> {
        config.validate()?;
        let max_level = config.max_level();
        if level > max_level {
            return Err(SpacetimeError::LevelOutOfRange { level, max_level });
        }
        if epoch >= (1u32 << 20) {
            return Err(SpacetimeError::EpochOverflow(u64::from(epoch)));
        }
        if base_face >= 60 {
            return Err(SpacetimeError::InvalidBaseFace(base_face));
        }
        let bz = config.vertical_bits(level);
        if u64::from(z) >= (1u64 << bz) {
            return Err(SpacetimeError::CoordinateOutOfRange {
                name: "z",
                value: u64::from(z),
                bits: bz,
            });
        }
        let tb = config.time_bits(level);
        if t_local >= (1u64 << tb) {
            return Err(SpacetimeError::CoordinateOutOfRange {
                name: "t_local",
                value: t_local,
                bits: tb,
            });
        }

        let pbits = config.payload_bits(level);
        let payload: u128 = if kind == CellKind::PrimalA4Digits {
            if config.curve != SpacetimeCurve::Morton {
                return Err(SpacetimeError::A4DigitsRequiresMorton);
            }
            if j != 0 {
                return Err(SpacetimeError::CoordinateOutOfRange {
                    name: "j (PrimalA4Digits)",
                    value: u64::from(j),
                    bits: 0,
                });
            }
            let a4_bits = 2 * level;
            if a4_bits < 64 && i >= (1u64 << a4_bits) {
                return Err(SpacetimeError::CoordinateOutOfRange {
                    name: "a4_digits",
                    value: i,
                    bits: a4_bits,
                });
            }
            encode_a4_raw_payload(config, level, i, z, t_local)
        } else {
            let lim_xy = 1u64 << level;
            if i >= lim_xy {
                return Err(SpacetimeError::CoordinateOutOfRange {
                    name: "i",
                    value: i,
                    bits: level,
                });
            }
            if u64::from(j) >= lim_xy {
                return Err(SpacetimeError::CoordinateOutOfRange {
                    name: "j",
                    value: u64::from(j),
                    bits: level,
                });
            }
            encode_lattice_payload(config, level, i as u32, j, z, t_local)?
        };

        let payload_aligned = payload << (MAX_PAYLOAD_BITS - pbits);
        let face_sfc = FACE_TO_SFC[usize::from(base_face)];
        let key = (u128::from(KEY_VERSION) << 124)
            | (u128::from(config.regime as u8) << 122)
            | (u128::from(config.curve as u8) << 121)
            | (u128::from((config.gamma + 16) as u8) << 116)
            | (u128::from(config.z_onset) << 112)
            | (u128::from(epoch) << 92)
            | (u128::from(face_sfc) << 86)
            | (payload_aligned << 8)
            | (u128::from(kind as u8) << 5)
            | u128::from(level);
        Ok(Self(key))
    }

    fn validate_metadata(self) -> Result<(SpacetimeConfig, u8, CellKind, u8), SpacetimeError> {
        let cfg = self.config()?;
        let level = self.level();
        let max_level = cfg.max_level();
        if level > max_level {
            return Err(SpacetimeError::LevelOutOfRange { level, max_level });
        }
        let kind = CellKind::from_u8(((self.0 >> 5) & 0x7) as u8)?;
        if kind == CellKind::PrimalA4Digits && cfg.curve != SpacetimeCurve::Morton {
            return Err(SpacetimeError::A4DigitsRequiresMorton);
        }
        let face_sfc = ((self.0 >> 86) & 0x3F) as u8;
        if face_sfc >= 60 {
            return Err(SpacetimeError::InvalidBaseFace(face_sfc));
        }
        Ok((cfg, level, kind, face_sfc))
    }

    /// Losslessly decode this 128-bit key into its structured components.
    ///
    /// Rejects malformed metadata and non-zero trailing unused payload bits so
    /// canonical bijectivity `encode(decode(k)) == k` holds strictly.
    pub fn decode_lattice(&self) -> Result<DecodedSpacetime, SpacetimeError> {
        let (config, level, kind, face_sfc) = self.validate_metadata()?;
        let epoch = ((self.0 >> 92) & 0xFFFFF) as u32;
        let base_face = SFC_TO_FACE[usize::from(face_sfc)];

        let pbits = config.payload_bits(level);
        let payload_mask = (1u128 << MAX_PAYLOAD_BITS) - 1;
        let payload_aligned = (self.0 >> 8) & payload_mask;
        let unused_bits = MAX_PAYLOAD_BITS - pbits;
        let trailing_mask = (1u128 << unused_bits) - 1;
        if (payload_aligned & trailing_mask) != 0 {
            return Err(SpacetimeError::Overflow);
        }
        let payload = payload_aligned >> unused_bits;

        let (i, j, z, t_local) = if kind == CellKind::PrimalA4Digits {
            let (a4, z, t_local) = decode_a4_raw_payload(config, level, payload);
            (a4, 0u32, z, t_local)
        } else {
            let (i32, j32, z, t_local) = decode_lattice_payload(config, level, payload)?;
            (u64::from(i32), j32, z, t_local)
        };

        Ok(DecodedSpacetime {
            version: KEY_VERSION,
            config,
            epoch,
            base_face,
            i,
            j,
            z,
            t_local,
            kind,
            level,
        })
    }

    /// Encode an Aperture-4 dual [`HexCell`], global `time_step`, and vertical index `z`.
    pub fn encode_hex_cell(
        grid: &HexA3,
        config: SpacetimeConfig,
        cell: HexCell,
        time_step: u64,
        z: u32,
    ) -> Result<Self, SpacetimeError> {
        config.validate()?;
        let level = cell.resolution;
        if level > config.max_level() {
            return Err(SpacetimeError::LevelOutOfRange {
                level,
                max_level: config.max_level(),
            });
        }
        let (base_face, i, j, kind) = hex_cell_to_lattice(grid, cell)?;
        let (epoch, t_local) = split_global_time(config, level, time_step)?;
        Self::encode_lattice(
            config,
            epoch,
            base_face,
            u64::from(i),
            j,
            z,
            t_local,
            level,
            kind,
        )
    }

    /// Decode back to the exact Aperture-4 dual `(HexCell, time_step, z)`.
    ///
    /// A cell on a base-face edge or corner can be addressed from several base faces,
    /// but only its canonical address (the one [`hex_cell_to_lattice`] returns, and
    /// hence the one the encoders produce) is accepted; any other alias is rejected
    /// with [`SpacetimeError::CoordinateOutOfRange`], so `encode(decode(k)) == k`.
    pub fn decode_hex_cell(&self, grid: &HexA3) -> Result<(HexCell, u64, u32), SpacetimeError> {
        let dec = self.decode_lattice()?;
        if !dec.kind.is_hex() {
            return Err(SpacetimeError::IncompatibleCellKind {
                kind: dec.kind,
                expected: "dual hex cell",
            });
        }
        let cell = lattice_to_hex_cell(
            grid,
            dec.level,
            dec.base_face,
            dec.i as u32,
            dec.j,
            dec.kind,
        )?;
        if hex_cell_to_lattice(grid, cell)? != (dec.base_face, dec.i as u32, dec.j, dec.kind) {
            return Err(SpacetimeError::CoordinateOutOfRange {
                name: "i/j (non-canonical hex cell alias)",
                value: dec.i,
                bits: dec.level,
            });
        }
        Ok((cell, dec.time_step(), dec.z))
    }

    /// Encode an Aperture-4 primal triangle `(level, face)`, global `time_step`, and vertical `z`.
    pub fn encode_primal_face(
        grid: &HexA3,
        config: SpacetimeConfig,
        level: u8,
        face: u64,
        time_step: u64,
        z: u32,
    ) -> Result<Self, SpacetimeError> {
        validate_a4_pentakis(grid)?;
        config.validate()?;
        if level > config.max_level() {
            return Err(SpacetimeError::LevelOutOfRange {
                level,
                max_level: config.max_level(),
            });
        }
        if face >= grid.face_count(level)? {
            return Err(SpacetimeError::InvalidPrimalFace { level, face });
        }
        let (base_face, i, j, is_down) = a4_face_to_tri_ij(level, face)?;
        let kind = if is_down {
            CellKind::PrimalTriDown
        } else {
            CellKind::PrimalTriUp
        };
        let (epoch, t_local) = split_global_time(config, level, time_step)?;
        Self::encode_lattice(
            config,
            epoch,
            base_face,
            u64::from(i),
            j,
            z,
            t_local,
            level,
            kind,
        )
    }

    /// Encode an Aperture-4 primal triangle directly via raw base-4 digits (`Morton` only).
    pub fn encode_primal_a4_digits(
        grid: &HexA3,
        config: SpacetimeConfig,
        level: u8,
        face: u64,
        time_step: u64,
        z: u32,
    ) -> Result<Self, SpacetimeError> {
        validate_a4_pentakis(grid)?;
        config.validate()?;
        if level > config.max_level() {
            return Err(SpacetimeError::LevelOutOfRange {
                level,
                max_level: config.max_level(),
            });
        }
        if face >= grid.face_count(level)? {
            return Err(SpacetimeError::InvalidPrimalFace { level, face });
        }
        let base_face = (face >> (2 * u32::from(level))) as u8;
        let a4_digits = if level == 0 {
            0
        } else {
            face & ((1u64 << (2 * u32::from(level))) - 1)
        };
        let (epoch, t_local) = split_global_time(config, level, time_step)?;
        Self::encode_lattice(
            config,
            epoch,
            base_face,
            a4_digits,
            0,
            z,
            t_local,
            level,
            CellKind::PrimalA4Digits,
        )
    }

    /// Decode back to the exact Aperture-4 primal `(level, face, time_step, z)`.
    pub fn decode_primal_face(&self, grid: &HexA3) -> Result<(u8, u64, u64, u32), SpacetimeError> {
        validate_a4_pentakis(grid)?;
        let dec = self.decode_lattice()?;
        let face = match dec.kind {
            CellKind::PrimalTriUp => {
                tri_ij_to_a4_face(dec.level, dec.base_face, dec.i as u32, dec.j, false)?
            }
            CellKind::PrimalTriDown => {
                tri_ij_to_a4_face(dec.level, dec.base_face, dec.i as u32, dec.j, true)?
            }
            CellKind::PrimalA4Digits => {
                (u64::from(dec.base_face) << (2 * u32::from(dec.level))) | dec.i
            }
            _ => {
                return Err(SpacetimeError::IncompatibleCellKind {
                    kind: dec.kind,
                    expected: "primal A4 face",
                });
            }
        };
        Ok((dec.level, face, dec.time_step(), dec.z))
    }

    /// Number of significant MSB prefix bits (header `16` + epoch/face `26` + `payload_bits(level)`),
    /// safely capped at `42 + MAX_PAYLOAD_BITS` (`120 <= 128`) even on malformed keys.
    pub fn prefix_bits(&self) -> u32 {
        match self.config() {
            Ok(cfg) => {
                let level = self.level().min(cfg.max_level());
                (42 + cfg.payload_bits(level)).min(42 + MAX_PAYLOAD_BITS)
            }
            Err(_) => 42,
        }
    }

    /// Compute the exact coarser LTS-AMR parent key at `level - 1` by O(1) MSB prefix truncation.
    ///
    /// Because Morton and Skilling Hilbert curves are strictly prefix-preserving,
    /// truncating the bottom 3 (Hyp2D), 4 (Diff2D / Hyp3D fine), or 5 (Diff3D fine)
    /// payload bits yields the exact level `L - 1` parent key covering all 2:1
    /// hyperbolic or 4:1 diffusive subcycling descendants:
    /// - For square-lattice cell kinds (`HexStandard`, `HexCornerA`, `HexCornerC`,
    ///   `PrimalTriUp`, `PrimalTriDown`), truncation maps to the enclosing level `L - 1`
    ///   dyadic `(i >> 1, j >> 1)` space-time bucket (emitted as `HexStandard` for dual
    ///   hex kinds and `PrimalTriUp` for lattice triangle kinds).
    /// - For [`CellKind::PrimalA4Digits`] (Morton only), truncation drops the lowest
    ///   base-4 digit and maps directly to the exact Aperture-4 primal parent triangle
    ///   `face >> 2` (retaining `PrimalA4Digits`).
    pub fn parent_prefix(&self) -> Result<Self, SpacetimeError> {
        let (cfg, level, kind, _face_sfc) = self.validate_metadata()?;
        if level == 0 {
            return Err(SpacetimeError::NoParentAtLevelZero);
        }
        let parent_level = level - 1;
        let parent_pbits = cfg.payload_bits(parent_level);
        let shift = 8 + (MAX_PAYLOAD_BITS - parent_pbits);
        let mask = !0u128 << shift;
        let parent_kind = match kind {
            CellKind::HexStandard | CellKind::HexCornerA | CellKind::HexCornerC => {
                CellKind::HexStandard
            }
            CellKind::PrimalA4Digits => CellKind::PrimalA4Digits,
            CellKind::PrimalTriUp | CellKind::PrimalTriDown => CellKind::PrimalTriUp,
        };
        let parent_raw =
            (self.0 & mask) | (u128::from(parent_kind as u8) << 5) | u128::from(parent_level);
        Ok(Self(parent_raw))
    }

    /// Return `true` iff `self` lies inside the LTS-AMR space-time prefix subtree of `ancestor`.
    ///
    /// Returns `false` if either key has invalid metadata, out-of-range level/face,
    /// or incompatible payload encodings (`PrimalA4Digits` vs lattice-coordinate kinds).
    pub fn shares_amr_prefix(&self, ancestor: &Self) -> bool {
        let (Ok((c_self, l_self, k_self, _)), Ok((c_anc, l_anc, k_anc, _))) =
            (self.validate_metadata(), ancestor.validate_metadata())
        else {
            return false;
        };
        if c_self != c_anc || l_anc > l_self {
            return false;
        }
        if (k_self == CellKind::PrimalA4Digits) != (k_anc == CellKind::PrimalA4Digits) {
            return false;
        }
        let anc_prefix = 42 + c_anc.payload_bits(l_anc);
        let shift = 128 - anc_prefix;
        (self.0 >> shift) == (ancestor.0 >> shift)
    }

    /// Inclusive `[min_key, max_key]` `u128` interval covering all keys sharing `self`'s AMR prefix.
    pub fn amr_key_range(&self) -> Result<(Self, Self), SpacetimeError> {
        let (cfg, level, _kind, _face_sfc) = self.validate_metadata()?;
        let pbits = cfg.payload_bits(level);
        let shift = 8 + (MAX_PAYLOAD_BITS - pbits);
        let lo_mask = !0u128 << shift;
        let hi_fill = (1u128 << shift) - 1;
        let lo = self.0 & lo_mask;
        let hi = lo | hi_fill;
        Ok((Self(lo), Self(hi)))
    }
}

fn split_global_time(
    config: SpacetimeConfig,
    level: u8,
    time_step: u64,
) -> Result<(u32, u64), SpacetimeError> {
    let tb = config.time_bits(level);
    let epoch = time_step >> tb;
    if epoch >= (1u64 << 20) {
        return Err(SpacetimeError::EpochOverflow(epoch));
    }
    let t_local = if tb == 0 {
        0
    } else {
        time_step & ((1u64 << tb) - 1)
    };
    Ok((epoch as u32, t_local))
}

fn encode_a4_raw_payload(
    config: SpacetimeConfig,
    level: u8,
    a4: u64,
    z: u32,
    t_local: u64,
) -> u128 {
    let mut payload = 0u128;
    match config.regime {
        SpacetimeRegime::Hyperbolic2D1D => {
            for k in (0..level).rev() {
                let d = (a4 >> (2 * u32::from(k))) & 3;
                let tb = (t_local >> k) & 1;
                payload = (payload << 3) | u128::from((d << 1) | tb);
            }
        }
        SpacetimeRegime::Diffusive2D1D => {
            for k in (0..level).rev() {
                let d = (a4 >> (2 * u32::from(k))) & 3;
                let tb2 = (t_local >> (2 * u32::from(k))) & 3;
                payload = (payload << 4) | u128::from((d << 2) | tb2);
            }
        }
        SpacetimeRegime::Hyperbolic3D1D => {
            let coarse = level.min(config.z_onset);
            let fine = level - coarse;
            for idx in 0..level {
                let k = level - 1 - idx;
                let d = (a4 >> (2 * u32::from(k))) & 3;
                let tb = (t_local >> k) & 1;
                if idx < coarse {
                    payload = (payload << 3) | u128::from((d << 1) | tb);
                } else {
                    let zb = u64::from((z >> (fine - 1 - (idx - coarse))) & 1);
                    payload = (payload << 4) | u128::from((d << 2) | (zb << 1) | tb);
                }
            }
        }
        SpacetimeRegime::Diffusive3D1D => {
            let coarse = level.min(config.z_onset);
            let fine = level - coarse;
            for idx in 0..level {
                let k = level - 1 - idx;
                let d = (a4 >> (2 * u32::from(k))) & 3;
                let tb2 = (t_local >> (2 * u32::from(k))) & 3;
                if idx < coarse {
                    payload = (payload << 4) | u128::from((d << 2) | tb2);
                } else {
                    let zb = u64::from((z >> (fine - 1 - (idx - coarse))) & 1);
                    payload = (payload << 5) | u128::from((d << 3) | (zb << 2) | tb2);
                }
            }
        }
    }
    payload
}

fn decode_a4_raw_payload(config: SpacetimeConfig, level: u8, payload: u128) -> (u64, u32, u64) {
    let mut a4 = 0u64;
    let mut z = 0u32;
    let mut t_local = 0u64;
    match config.regime {
        SpacetimeRegime::Hyperbolic2D1D => {
            for k in (0..level).rev() {
                let w3 = ((payload >> (3 * u32::from(k))) & 7) as u64;
                a4 = (a4 << 2) | (w3 >> 1);
                t_local = (t_local << 1) | (w3 & 1);
            }
        }
        SpacetimeRegime::Diffusive2D1D => {
            for k in (0..level).rev() {
                let w4 = ((payload >> (4 * u32::from(k))) & 15) as u64;
                a4 = (a4 << 2) | (w4 >> 2);
                t_local = (t_local << 2) | (w4 & 3);
            }
        }
        SpacetimeRegime::Hyperbolic3D1D => {
            let coarse = level.min(config.z_onset);
            let fine = level - coarse;
            let fine_bits = 4 * u32::from(fine);
            let p_hi = payload >> fine_bits;
            let p_lo = if fine_bits == 0 {
                0
            } else {
                payload & ((1u128 << fine_bits) - 1)
            };
            for k in (0..coarse).rev() {
                let w3 = ((p_hi >> (3 * u32::from(k))) & 7) as u64;
                a4 = (a4 << 2) | (w3 >> 1);
                t_local = (t_local << 1) | (w3 & 1);
            }
            for k in (0..fine).rev() {
                let w4 = ((p_lo >> (4 * u32::from(k))) & 15) as u64;
                a4 = (a4 << 2) | (w4 >> 2);
                z = (z << 1) | (((w4 >> 1) & 1) as u32);
                t_local = (t_local << 1) | (w4 & 1);
            }
        }
        SpacetimeRegime::Diffusive3D1D => {
            let coarse = level.min(config.z_onset);
            let fine = level - coarse;
            let fine_bits = 5 * u32::from(fine);
            let p_hi = payload >> fine_bits;
            let p_lo = if fine_bits == 0 {
                0
            } else {
                payload & ((1u128 << fine_bits) - 1)
            };
            for k in (0..coarse).rev() {
                let w4 = ((p_hi >> (4 * u32::from(k))) & 15) as u64;
                a4 = (a4 << 2) | (w4 >> 2);
                t_local = (t_local << 2) | (w4 & 3);
            }
            for k in (0..fine).rev() {
                let w5 = ((p_lo >> (5 * u32::from(k))) & 31) as u64;
                a4 = (a4 << 2) | (w5 >> 3);
                z = (z << 1) | (((w5 >> 2) & 1) as u32);
                t_local = (t_local << 2) | (w5 & 3);
            }
        }
    }
    (a4, z, t_local)
}

fn encode_lattice_payload(
    config: SpacetimeConfig,
    level: u8,
    i: u32,
    j: u32,
    z: u32,
    t_local: u64,
) -> Result<u128, SpacetimeError> {
    let enc3 = |c: [u32; 3], b: u8| match config.curve {
        SpacetimeCurve::Morton => morton_encode(c, b),
        SpacetimeCurve::Hilbert => hilbert_encode(c, b),
    };
    let enc4 = |c: [u32; 4], b: u8| match config.curve {
        SpacetimeCurve::Morton => morton_encode(c, b),
        SpacetimeCurve::Hilbert => hilbert_encode(c, b),
    };
    match config.regime {
        SpacetimeRegime::Hyperbolic2D1D => enc3([i, j, t_local as u32], level),
        SpacetimeRegime::Diffusive2D1D => {
            let (t_hi, t_lo) = split_diffusive_time(t_local, level);
            match config.curve {
                SpacetimeCurve::Morton => morton_encode([i, j, t_hi, t_lo], level),
                SpacetimeCurve::Hilbert => {
                    let h3 = hilbert_encode([i, j, t_hi], level)?;
                    Ok(interleave_hilbert_diffusive(h3, t_lo, level, 3))
                }
            }
        }
        SpacetimeRegime::Hyperbolic3D1D => {
            let coarse = level.min(config.z_onset);
            let fine = level - coarse;
            let mask = if fine == 0 { 0 } else { (1u32 << fine) - 1 };
            let t32 = t_local as u32;
            let p_hi = enc3([i >> fine, j >> fine, t32 >> fine], coarse)?;
            let p_lo = enc4([i & mask, j & mask, z, t32 & mask], fine)?;
            Ok((p_hi << (4 * u32::from(fine))) | p_lo)
        }
        SpacetimeRegime::Diffusive3D1D => {
            let coarse = level.min(config.z_onset);
            let fine = level - coarse;
            let mask = if fine == 0 { 0 } else { (1u32 << fine) - 1 };
            let (th, tl) = split_diffusive_time(t_local, level);
            let (p_hi, p_lo) = match config.curve {
                SpacetimeCurve::Morton => (
                    morton_encode([i >> fine, j >> fine, th >> fine, tl >> fine], coarse)?,
                    morton_encode([i & mask, j & mask, z, th & mask, tl & mask], fine)?,
                ),
                SpacetimeCurve::Hilbert => {
                    let h3 = hilbert_encode([i >> fine, j >> fine, th >> fine], coarse)?;
                    let hi = interleave_hilbert_diffusive(h3, tl >> fine, coarse, 3);
                    let h4 = hilbert_encode([i & mask, j & mask, z, th & mask], fine)?;
                    let lo = interleave_hilbert_diffusive(h4, tl & mask, fine, 4);
                    (hi, lo)
                }
            };
            Ok((p_hi << (5 * u32::from(fine))) | p_lo)
        }
    }
}

fn decode_lattice_payload(
    config: SpacetimeConfig,
    level: u8,
    payload: u128,
) -> Result<(u32, u32, u32, u64), SpacetimeError> {
    let dec3 = |code: u128, b: u8| match config.curve {
        SpacetimeCurve::Morton => morton_decode::<3>(code, b),
        SpacetimeCurve::Hilbert => hilbert_decode::<3>(code, b),
    };
    let dec4 = |code: u128, b: u8| match config.curve {
        SpacetimeCurve::Morton => morton_decode::<4>(code, b),
        SpacetimeCurve::Hilbert => hilbert_decode::<4>(code, b),
    };
    match config.regime {
        SpacetimeRegime::Hyperbolic2D1D => {
            let [i, j, t] = dec3(payload, level)?;
            Ok((i, j, 0, u64::from(t)))
        }
        SpacetimeRegime::Diffusive2D1D => {
            let (i, j, t_hi, t_lo) = match config.curve {
                SpacetimeCurve::Morton => {
                    let [i, j, th, tl] = morton_decode::<4>(payload, level)?;
                    (i, j, th, tl)
                }
                SpacetimeCurve::Hilbert => {
                    let (h3, tl) = deinterleave_hilbert_diffusive(payload, level, 3);
                    let [i, j, th] = hilbert_decode::<3>(h3, level)?;
                    (i, j, th, tl)
                }
            };
            Ok((i, j, 0, join_diffusive_time(t_hi, t_lo, level)))
        }
        SpacetimeRegime::Hyperbolic3D1D => {
            let coarse = level.min(config.z_onset);
            let fine = level - coarse;
            let fine_bits = 4 * u32::from(fine);
            let p_hi = payload >> fine_bits;
            let p_lo = if fine_bits == 0 {
                0
            } else {
                payload & ((1u128 << fine_bits) - 1)
            };
            let [i_hi, j_hi, t_hi] = dec3(p_hi, coarse)?;
            let [i_lo, j_lo, z, t_lo] = dec4(p_lo, fine)?;
            Ok((
                (i_hi << fine) | i_lo,
                (j_hi << fine) | j_lo,
                z,
                u64::from((t_hi << fine) | t_lo),
            ))
        }
        SpacetimeRegime::Diffusive3D1D => {
            let coarse = level.min(config.z_onset);
            let fine = level - coarse;
            let fine_bits = 5 * u32::from(fine);
            let p_hi = payload >> fine_bits;
            let p_lo = if fine_bits == 0 {
                0
            } else {
                payload & ((1u128 << fine_bits) - 1)
            };
            let (i_hi, j_hi, th_hi, tl_hi, i_lo, j_lo, z, th_lo, tl_lo) = match config.curve {
                SpacetimeCurve::Morton => {
                    let [ih, jh, thh, tlh] = morton_decode::<4>(p_hi, coarse)?;
                    let [il, jl, z, thl, tll] = morton_decode::<5>(p_lo, fine)?;
                    (ih, jh, thh, tlh, il, jl, z, thl, tll)
                }
                SpacetimeCurve::Hilbert => {
                    let (h3, tlh) = deinterleave_hilbert_diffusive(p_hi, coarse, 3);
                    let [ih, jh, thh] = hilbert_decode::<3>(h3, coarse)?;
                    let (h4, tll) = deinterleave_hilbert_diffusive(p_lo, fine, 4);
                    let [il, jl, z, thl] = hilbert_decode::<4>(h4, fine)?;
                    (ih, jh, thh, tlh, il, jl, z, thl, tll)
                }
            };
            let i = (i_hi << fine) | i_lo;
            let j = (j_hi << fine) | j_lo;
            let t_local =
                join_diffusive_time((th_hi << fine) | th_lo, (tl_hi << fine) | tl_lo, level);
            Ok((i, j, z, t_local))
        }
    }
}

// =============================================================================
// Cloud Object-Store Byte-Range Coalescer
// =============================================================================

/// A coalesced byte-range GET request `[start, end)` against a sorted cloud object.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64,
    pub useful_bytes: u64,
}

impl ByteRange {
    /// Total fetched bytes in this range request (`end - start`).
    pub const fn fetched_bytes(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// Read amplification ratio `fetched_bytes / useful_bytes`.
    pub fn read_amplification(&self) -> f64 {
        if self.useful_bytes == 0 {
            1.0
        } else {
            self.fetched_bytes() as f64 / self.useful_bytes as f64
        }
    }
}

/// Coalesce record byte offsets into minimal cloud-storage range GETs.
///
/// If `sorted_offsets` is not already sorted in non-decreasing order, a local
/// sorted copy is used so no records are dropped. Adjacent records separated by
/// a gap `<= max_gap_bytes` (e.g., 64 KiB or 256 KiB for S3/GCS) are merged into
/// a single [`ByteRange`]. Exact duplicate offsets are deduplicated without
/// double-counting `useful_bytes`, and `useful_bytes <= fetched_bytes()` holds
/// even under `u64::MAX` saturation.
pub fn coalesce_key_ranges(
    sorted_offsets: &[u64],
    record_bytes: u64,
    max_gap_bytes: u64,
) -> Vec<ByteRange> {
    if sorted_offsets.is_empty() || record_bytes == 0 {
        return Vec::new();
    }
    let owned_sorted: Vec<u64>;
    let offsets: &[u64] = if sorted_offsets.windows(2).all(|w| w[0] <= w[1]) {
        sorted_offsets
    } else {
        let mut copy = sorted_offsets.to_vec();
        copy.sort_unstable();
        owned_sorted = copy;
        &owned_sorted
    };

    let mut ranges = Vec::new();
    let mut cur_start = offsets[0];
    let mut cur_end = cur_start.saturating_add(record_bytes);
    let mut cur_useful = cur_end - cur_start;
    let mut prev_start = cur_start;

    for &off in &offsets[1..] {
        if off == prev_start {
            continue;
        }
        let rec_end = off.saturating_add(record_bytes);
        if off <= cur_end {
            let added = rec_end.saturating_sub(cur_end);
            cur_end = cur_end.max(rec_end);
            cur_useful = cur_useful.saturating_add(added);
        } else if off - cur_end <= max_gap_bytes {
            cur_end = rec_end;
            cur_useful = cur_useful.saturating_add(rec_end - off);
        } else {
            ranges.push(ByteRange {
                start: cur_start,
                end: cur_end,
                useful_bytes: cur_useful,
            });
            cur_start = off;
            cur_end = rec_end;
            cur_useful = rec_end - off;
        }
        prev_start = off;
    }
    ranges.push(ByteRange {
        start: cur_start,
        end: cur_end,
        useful_bytes: cur_useful,
    });
    ranges
}
