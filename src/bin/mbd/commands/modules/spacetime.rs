//! `st-encode` and `st-decode`: 128-bit space-time keys of aperture-4 cells,
//! over `SpacetimeKey::{encode_hex_cell, decode_hex_cell}`.

use super::support::{config_json, default_a4_hex, key_text, number, parse_key, spacetime_config};
use crate::{Args, Result};
use catalan_dggs::{
    native::{NativeGrid, Zone},
    spatiotemporal::{SpacetimeConfig, SpacetimeKey},
};
use serde_json::{Value, json};

fn key_document(
    g: &NativeGrid,
    key: SpacetimeKey,
    cfg: SpacetimeConfig,
    zone: Zone,
    time_step: u64,
    altitude_step: u32,
) -> Result<Value> {
    Ok(json!({
        "key": key_text(key.raw()),
        "zoneId": g.text_id(zone)?,
        "level": zone.level(),
        "timeStep": time_step.to_string(),
        "altitudeStep": altitude_step,
        "configuration": config_json(cfg),
        "timeStepSeconds": cfg.dt_seconds(zone.level()),
    }))
}

/// Encodes ZONE at TIME_STEP (and `--altitude-step`) under the configuration
/// given by `--regime`, `--curve`, `--gamma` and `--z-onset`.
pub(super) fn encode(g: &NativeGrid, a: &Args) -> Result<Value> {
    let hex = default_a4_hex(g, "st-encode")?;
    let p = a.operands();
    let zone = g.parse_id(&p[0])?;
    let Zone::Hexagon(cell) = zone else {
        return Err("st-encode requires a hex zone".into());
    };
    let time_step: u64 = p[1]
        .parse()
        .map_err(|e| format!("invalid time step {}: {e}", p[1]))?;
    let altitude_step: u32 = number(a, "altitude-step", 0)?;
    let cfg = spacetime_config(a, 0)?;
    let key = SpacetimeKey::encode_hex_cell(&hex, cfg, cell, time_step, altitude_step)?;
    key_document(g, key, cfg, zone, time_step, altitude_step)
}

/// Decodes a key; the configuration comes from the key's header.
pub(super) fn decode(g: &NativeGrid, a: &Args) -> Result<Value> {
    let hex = default_a4_hex(g, "st-decode")?;
    let key = SpacetimeKey(parse_key(&a.operands()[0])?);
    let cfg = key.config()?;
    let (cell, time_step, altitude_step) = key.decode_hex_cell(&hex)?;
    key_document(g, key, cfg, Zone::Hexagon(cell), time_step, altitude_step)
}
