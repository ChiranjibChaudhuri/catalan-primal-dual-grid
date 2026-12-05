//! Argument helpers shared by the module commands: value arrays, level
//! budgets, the default-grid check, space-time configurations and key text.

use crate::{Args, Result, read_bounded_file};
use catalan_dggs::{
    analytic_base::pentakis_seed,
    hex_a3::{Aperture, HexA3, HexGeometry},
    native::{Family, NativeGrid},
    spatiotemporal::{SpacetimeConfig, SpacetimeCurve, SpacetimeRegime},
};
use serde_json::{Value, json};

/// Bytes allowed per value in a JSON number array (pretty printing included).
const BYTES_PER_VALUE: usize = 64;

/// A required option that takes a value.
pub(super) fn required<'a>(a: &'a Args, key: &str) -> Result<&'a str> {
    a.option(key)
        .ok_or_else(|| format!("--{key} is required").into())
}

/// Parses a required option.
pub(super) fn required_number<T: std::str::FromStr>(a: &Args, key: &str) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    let text = required(a, key)?;
    text.parse()
        .map_err(|e| format!("invalid --{key} {text}: {e}").into())
}

/// Parses an optional option, with `default` when absent.
pub(super) fn number<T: std::str::FromStr>(a: &Args, key: &str, default: T) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    match a.option(key) {
        None => Ok(default),
        Some(text) => text
            .parse()
            .map_err(|e| format!("invalid --{key} {text}: {e}").into()),
    }
}

/// A finite floating-point option; required when `default` is `None`.
pub(super) fn finite(a: &Args, key: &str, default: Option<f64>) -> Result<f64> {
    let value = match default {
        Some(d) => number(a, key, d)?,
        None => required_number(a, key)?,
    };
    if !value.is_finite() {
        return Err(format!("--{key} must be finite").into());
    }
    Ok(value)
}

/// The level from a positional argument or `--level`, else `default`.
pub(super) fn selected_or(
    g: &NativeGrid,
    a: &Args,
    positional: Option<&String>,
    default: u8,
) -> Result<u8> {
    if positional.is_some() || a.option("level").is_some() {
        crate::selected_level(g, a, positional)
    } else {
        g.count_zones(default)?;
        Ok(default)
    }
}

/// Number of cells at `level`, refused unless it is within `--max-zones`.
pub(super) fn level_cells(g: &NativeGrid, level: u8) -> Result<usize> {
    let count = g.count_zones(level)?;
    let max = g.limits().max_zones;
    if count > max as u128 {
        return Err(format!("level {level} has {count} cells, above --max-zones {max}").into());
    }
    Ok(usize::try_from(count)?)
}

/// Reads a JSON array of exactly `expected` finite numbers.
pub(super) fn read_values(path: &str, expected: usize, label: &str) -> Result<Vec<f64>> {
    let cap = expected
        .saturating_mul(BYTES_PER_VALUE)
        .saturating_add(8192)
        .min(usize::MAX / 2);
    let bytes = read_bounded_file(path, cap, label)?;
    let values: Vec<f64> = serde_json::from_slice(&bytes)
        .map_err(|e| format!("{label} must be a JSON array of numbers: {e}"))?;
    if values.len() != expected {
        return Err(format!("{label} has {} values, expected {expected}", values.len()).into());
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(format!("{label} values must be finite").into());
    }
    Ok(values)
}

/// The geometry of the default Catalan aperture-4 grid, which is what the
/// space-time keys, the exterior-calculus and adaptive-mesh exports and the
/// swath cover are defined on. Any other configuration is refused with a
/// message naming what is supported.
pub(super) fn default_a4_geometry(g: &NativeGrid, command: &str) -> Result<HexGeometry> {
    let unsupported = || -> Box<dyn std::error::Error> {
        format!(
            "{command} supports only the default Catalan aperture-4 grid \
             (--aperture 4 on the catalan base) with --hex-geometry slice-dice or smooth-catalan"
        )
        .into()
    };
    let geometry = match g.hex_geometry() {
        Some(geometry @ (HexGeometry::SliceDice | HexGeometry::SmoothCatalan)) => geometry,
        _ => return Err(unsupported()),
    };
    if g.family() != Family::Hexagon4 {
        return Err(unsupported());
    }
    // The configuration ID fingerprints the base mesh, family, surface and
    // geometry, so equality with the default recipe identifies the grid.
    let reference = NativeGrid::new(pentakis_seed()?, Family::Hexagon4, g.surface(), g.limits())?
        .with_hex_geometry(geometry)?;
    if reference.configuration_id() != g.configuration_id() {
        return Err(unsupported());
    }
    Ok(geometry)
}

/// The low-level aperture-4 hex grid behind the default Catalan grid `g`.
pub(super) fn default_a4_hex(g: &NativeGrid, command: &str) -> Result<HexA3> {
    let geometry = default_a4_geometry(g, command)?;
    Ok(HexA3::with_aperture(pentakis_seed()?, Aperture::Four)?.with_geometry(geometry)?)
}

/// Space-time key configuration from `--regime`, `--curve`, `--gamma` and
/// `--z-onset`.
pub(super) fn spacetime_config(a: &Args, default_gamma: i8) -> Result<SpacetimeConfig> {
    let regime = match a.option("regime").unwrap_or("hyperbolic-2d") {
        "hyperbolic-2d" => SpacetimeRegime::Hyperbolic2D1D,
        "diffusive-2d" => SpacetimeRegime::Diffusive2D1D,
        "hyperbolic-3d" => SpacetimeRegime::Hyperbolic3D1D,
        "diffusive-3d" => SpacetimeRegime::Diffusive3D1D,
        _ => {
            return Err(
                "regime must be hyperbolic-2d, diffusive-2d, hyperbolic-3d or diffusive-3d".into(),
            );
        }
    };
    let curve = match a.option("curve").unwrap_or("hilbert") {
        "hilbert" => SpacetimeCurve::Hilbert,
        "morton" => SpacetimeCurve::Morton,
        _ => return Err("curve must be hilbert or morton".into()),
    };
    let gamma = number(a, "gamma", default_gamma)?;
    let z_onset = number(a, "z-onset", 0u8)?;
    Ok(SpacetimeConfig::new(regime, curve, gamma, z_onset)?)
}

/// JSON description of a space-time configuration, in the option spelling.
pub(super) fn config_json(cfg: SpacetimeConfig) -> Value {
    let regime = match cfg.regime {
        SpacetimeRegime::Hyperbolic2D1D => "hyperbolic-2d",
        SpacetimeRegime::Diffusive2D1D => "diffusive-2d",
        SpacetimeRegime::Hyperbolic3D1D => "hyperbolic-3d",
        SpacetimeRegime::Diffusive3D1D => "diffusive-3d",
    };
    let curve = match cfg.curve {
        SpacetimeCurve::Hilbert => "hilbert",
        SpacetimeCurve::Morton => "morton",
    };
    json!({"regime": regime, "curve": curve, "gamma": cfg.gamma, "zOnset": cfg.z_onset})
}

/// A 128-bit key as `0x` followed by 32 lowercase hex digits.
pub(super) fn key_text(raw: u128) -> String {
    format!("0x{raw:032x}")
}

/// Parses `0x` followed by 1 to 32 hex digits.
pub(super) fn parse_key(text: &str) -> Result<u128> {
    let digits = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .ok_or("space-time key must start with 0x")?;
    if digits.is_empty() || digits.len() > 32 || !digits.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err("space-time key must be 0x followed by 1 to 32 hex digits".into());
    }
    Ok(u128::from_str_radix(digits, 16)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_round_trip_through_text() {
        for raw in [0u128, 1, 0xdead_beef, u128::MAX] {
            let text = key_text(raw);
            assert_eq!(text.len(), 34);
            assert_eq!(parse_key(&text).unwrap(), raw);
        }
        assert_eq!(parse_key("0XFF").unwrap(), 255);
        for bad in ["", "0x", "ff", "0xg1", "0x+1", &format!("0x1{:032x}", 0)] {
            assert!(parse_key(bad).is_err(), "{bad}");
        }
    }
}
