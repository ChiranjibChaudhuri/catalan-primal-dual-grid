//! `dec-complex` and `amr-mesh`: the exterior-calculus complex and the
//! adaptive finite-volume mesh of the default aperture-4 grid, exported as
//! `catalan-dec-complex-v1` and `catalan-amr-finite-volume-v1` documents.

use super::support::{default_a4_hex, level_cells, required_number};
use crate::{Args, Result, selected_level};
use catalan_dggs::{
    amr::{AmrError, AmrLimits, AmrRefinement},
    dec::DecMesh,
    native::NativeGrid,
};
use serde_json::Value;

/// Refinement caps accepted by one `amr-mesh` call.
const MAX_CAPS: usize = 1024;

/// The DEC complex of level L. Sites are the level's cells; the complex has
/// about three edges per site, so the request is refused unless the sites fit
/// `--max-zones` and `--max-sites` and the edges fit `--max-visits`.
pub(super) fn dec(g: &NativeGrid, a: &Args) -> Result<Value> {
    let hex = default_a4_hex(g, "dec-complex")?;
    let level = selected_level(g, a, a.operands().first())?;
    let sites = level_cells(g, level)?;
    let limits = g.limits();
    if sites > limits.max_sites {
        return Err(format!(
            "level {level} has {sites} sites, above --max-sites {}",
            limits.max_sites
        )
        .into());
    }
    let edges = sites.saturating_mul(3).saturating_sub(6);
    if edges > limits.max_visits {
        return Err(format!(
            "level {level} has {edges} edges, above --max-visits {}",
            limits.max_visits
        )
        .into());
    }
    let mesh = DecMesh::from_hex_a3(&hex, level, limits.max_sites)?;
    Ok(mesh.to_json_document(g.surface().radius())?)
}

/// Parses `--cap` as `c1,c2,RADIUS_M[,LEVEL]` items separated by `;`. The
/// coordinate order follows `--crs` like `zone`; LEVEL defaults to `fine`.
fn caps(g: &NativeGrid, a: &Args, fine: u8) -> Result<Vec<(catalan_dggs::Vec3, f64, u8)>> {
    let Some(text) = a.option("cap") else {
        return Ok(Vec::new());
    };
    let crs = a.crs()?;
    let items: Vec<&str> = text.split(';').filter(|s| !s.trim().is_empty()).collect();
    if items.is_empty() || items.len() > MAX_CAPS {
        return Err(format!("--cap needs 1 to {MAX_CAPS} caps separated by ';'").into());
    }
    items
        .into_iter()
        .map(|item| {
            let parts: Vec<&str> = item.split(',').map(str::trim).collect();
            if !(3..=4).contains(&parts.len()) {
                return Err(format!("cap {item:?} must be c1,c2,RADIUS_M[,LEVEL]").into());
            }
            let number = |s: &str| -> Result<f64> {
                let v: f64 = s.parse().map_err(|e| format!("cap {item:?}: {e}"))?;
                if v.is_finite() {
                    Ok(v)
                } else {
                    Err(format!("cap {item:?} must be finite").into())
                }
            };
            let center = g
                .surface()
                .from_crs(crs, [number(parts[0])?, number(parts[1])?])?;
            let radius_m = number(parts[2])?;
            if radius_m < 0.0 {
                return Err(format!("cap {item:?} radius must not be negative").into());
            }
            let level = match parts.get(3) {
                Some(s) => s.parse().map_err(|e| format!("cap {item:?} level: {e}"))?,
                None => fine,
            };
            Ok((center, radius_m / g.surface().radius(), level))
        })
        .collect()
}

/// The adaptive mesh refined from `--coarse-level` towards `--level` inside
/// the caps. Cells are bounded by `--max-zones` and `--max-sites`, Lawson
/// flips by `--max-visits`; a larger mesh stops with an error while building.
pub(super) fn amr(g: &NativeGrid, a: &Args) -> Result<Value> {
    let hex = default_a4_hex(g, "amr-mesh")?;
    let fine: u8 = required_number(a, "level")?;
    let coarse: u8 = required_number(a, "coarse-level")?;
    if coarse > fine {
        return Err("--coarse-level must not exceed --level".into());
    }
    let caps = caps(g, a, fine)?;
    let limits = g.limits();
    let budget = limits.max_sites.min(limits.max_zones);
    let coarse_cells = level_cells(g, coarse)?;
    if coarse_cells > budget {
        return Err(format!(
            "level {coarse} has {coarse_cells} cells, above --max-sites {}",
            limits.max_sites
        )
        .into());
    }
    let mut refinement = AmrRefinement::new(coarse, fine)?.with_limits(AmrLimits {
        max_faces: budget.saturating_mul(2),
        max_sites: budget,
        max_lawson_flips: limits.max_visits,
    });
    for (center, radius_rad, level) in caps {
        refinement = refinement.with_cap(center, radius_rad, level)?;
    }
    let mesh = refinement.build(&hex).map_err(|e| match e {
        AmrError::ResourceLimit => format!(
            "{e}: the mesh would exceed --max-zones/--max-sites {budget} cells or --max-visits {} flips",
            limits.max_visits
        )
        .into(),
        other => Box::<dyn std::error::Error>::from(other),
    })?;
    Ok(mesh.to_json_document(g.surface().radius())?)
}
