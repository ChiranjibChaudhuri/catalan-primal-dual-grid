//! `remap-latlon` and `remap-weights`: exact conservative remapping between a
//! regular longitude-latitude grid and one level of the configured grid.

use super::support::{level_cells, read_values, required_number};
use crate::{Args, Result, selected_level};
use catalan_dggs::{
    native::NativeGrid,
    remap::{ConservativeRemapper, SphericalCellMesh},
};
use serde_json::{Value, json};

/// The remapper from the `--nlon` x `--nlat` grid to level `level`, after
/// checking both cell counts against `--max-zones`. The overlap count is
/// bounded by `--max-visits`.
fn remapper(g: &NativeGrid, a: &Args, level: u8) -> Result<ConservativeRemapper> {
    let n_lon: usize = required_number(a, "nlon")?;
    let n_lat: usize = required_number(a, "nlat")?;
    if n_lon < 3 || n_lat < 2 {
        return Err("--nlon must be at least 3 and --nlat at least 2".into());
    }
    let max = g.limits().max_zones;
    let source_cells = n_lon
        .checked_mul(n_lat)
        .filter(|&n| n <= max)
        .ok_or_else(|| format!("--nlon x --nlat exceeds --max-zones {max}"))?;
    let target_cells = level_cells(g, level)?;
    let source = match a.option("latitude").unwrap_or("geodetic") {
        "geodetic" => SphericalCellMesh::regular_lon_lat_geodetic(n_lon, n_lat)?,
        "authalic" => SphericalCellMesh::regular_lon_lat(n_lon, n_lat)?,
        _ => return Err("latitude must be geodetic or authalic".into()),
    };
    let target = SphericalCellMesh::from_native_grid(g, level)?;
    if source.len() != source_cells || target.len() != target_cells {
        return Err("remapping mesh does not match the requested cell counts".into());
    }
    Ok(ConservativeRemapper::build(
        &source,
        &target,
        g.limits().max_visits,
    )?)
}

/// Remaps a row-major longitude-latitude field to level L, or with
/// `--adjoint` a level-L field back to the longitude-latitude grid.
pub(super) fn latlon(g: &NativeGrid, a: &Args) -> Result<Value> {
    let p = a.operands();
    let level = selected_level(g, a, p.get(1))?;
    let (second_order, adjoint) = (a.flag("second-order"), a.flag("adjoint"));
    if second_order && adjoint {
        return Err("--adjoint is first order; it cannot be combined with --second-order".into());
    }
    let r = remapper(g, a, level)?;
    let out = if adjoint {
        r.remap_adjoint(&read_values(&p[0], r.target_count(), "remap input")?)?
    } else {
        let values = read_values(&p[0], r.source_count(), "remap input")?;
        if second_order {
            r.remap_second_order(&values)?
        } else {
            r.remap_first_order(&values)?
        }
    };
    Ok(json!(out))
}

/// The `catalan-cross-dggs-remap-v1` weights document.
pub(super) fn weights(g: &NativeGrid, a: &Args) -> Result<Value> {
    let level = selected_level(g, a, a.operands().first())?;
    Ok(remapper(g, a, level)?.to_json_document())
}
