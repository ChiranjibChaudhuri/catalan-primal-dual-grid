//! `swath`: space-time key intervals swept by a satellite's nadir swath, over
//! `orbital::cover_swath_4d`.

use super::support::{
    config_json, default_a4_hex, finite, key_text, number, selected_or, spacetime_config,
};
use crate::{Args, Result};
use catalan_dggs::{
    native::NativeGrid,
    orbital::{KeplerianOrbit, SwathCoverOptions, cover_swath_4d},
};
use serde_json::{Value, json};

/// Schema name of the swath cover document (shared with the C ABI export).
const SWATH_SCHEMA: &str = "catalan-swath-cover-v1";

/// `--gamma` when absent: the CFL match for a low-orbit ground speed of about
/// 7 km/s (`SpacetimeConfig::for_wave_speed(7000.0, ..)` gives 13).
const DEFAULT_SWATH_GAMMA: i8 = 13;

pub(super) fn swath(g: &NativeGrid, a: &Args) -> Result<Value> {
    let hex = default_a4_hex(g, "swath")?;
    let defaults = SwathCoverOptions::default();
    let level = selected_or(g, a, a.operands().first(), defaults.level)?;
    let cfg = spacetime_config(a, DEFAULT_SWATH_GAMMA)?;
    let orbit = KeplerianOrbit::new(
        finite(a, "sma-km", None)? * 1000.0,
        finite(a, "ecc", Some(0.0))?,
        finite(a, "inc-deg", None)?.to_radians(),
        finite(a, "raan-deg", Some(0.0))?.to_radians(),
        finite(a, "argp-deg", Some(0.0))?.to_radians(),
        finite(a, "ma-deg", Some(0.0))?.to_radians(),
        finite(a, "epoch", Some(0.0))?,
        finite(a, "half-swath-deg", None)?.to_radians(),
    )?;
    let t0 = finite(a, "t0", Some(0.0))?;
    let t1 = finite(a, "t1", None)?;
    let limits = g.limits();
    let max_zones = limits.max_zones;
    let opts = SwathCoverOptions {
        level,
        max_cells_per_step: number(
            a,
            "max-cells-per-step",
            defaults.max_cells_per_step.min(max_zones),
        )?,
        max_intervals: number(a, "max-intervals", defaults.max_intervals.min(max_zones))?,
        coalesce_gap: number(a, "coalesce-gap", defaults.coalesce_gap)?,
    };
    if opts.max_cells_per_step > max_zones || opts.max_intervals > max_zones {
        return Err(format!(
            "--max-cells-per-step and --max-intervals must not exceed --max-zones {max_zones}"
        )
        .into());
    }
    let dt = cfg.dt_seconds(level);
    if t0 >= 0.0 && t1 >= t0 {
        let steps = (t1 / dt).floor() - (t0 / dt).floor() + 1.0;
        if steps > limits.max_visits as f64 {
            return Err(format!(
                "{steps} time steps of {dt} s exceed --max-visits {}",
                limits.max_visits
            )
            .into());
        }
    }
    let intervals = cover_swath_4d(&hex, cfg, &orbit, t0, t1, opts)?;
    Ok(json!({
        "schema": SWATH_SCHEMA,
        "level": level,
        "configuration": config_json(cfg),
        "timeStepSeconds": dt,
        "tStartSeconds": t0,
        "tEndSeconds": t1,
        "earthRotation": "measured from t = 0",
        "count": intervals.len(),
        "intervals": intervals
            .iter()
            .map(|iv| [key_text(iv.start.raw()), key_text(iv.end.raw())])
            .collect::<Vec<_>>(),
    }))
}
