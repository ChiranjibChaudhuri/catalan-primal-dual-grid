//! WGS84 geodesic commands (`geodesic`).
//!
//! Add a command by appending a `Command` to `COMMANDS`; see the template in
//! `commands/mod.rs`. Nothing outside this file needs to change.

use super::Command;
use crate::{Args, Result};
use catalan_dggs::{
    geodesic::Ellipsoid,
    geographic::{Crs, Surface},
    native::NativeGrid,
};
use serde_json::{Value, json};

pub const COMMANDS: &[Command] = &[Command {
    name: "geodesic",
    help: "geodesic A B             WGS84 distance and azimuths between two zone centres or two coordinates",
    value_options: &[],
    flag_options: &[],
    allowed_options: &["crs"],
    positionals: (2, 2),
    owns_output: false,
    run: geodesic,
}];

/// `mbd geodesic A B`: A and B are both zone IDs or both coordinates
/// (`lat,lon`, or `lon,lat` with `--crs OGC:CRS84`). Prints the ellipsoidal
/// distance and azimuths, and the great-circle distance on the authalic
/// sphere the grid uses, for comparison.
fn geodesic(g: &NativeGrid, a: &Args) -> Result<Value> {
    if g.surface() != Surface::Wgs84Authalic {
        return Err("geodesic requires the WGS84 authalic surface".into());
    }
    let p = a.operands();
    let ends = match (p[0].contains(','), p[1].contains(',')) {
        (true, true) => {
            let crs = a.crs()?;
            [coordinates(&p[0], crs)?, coordinates(&p[1], crs)?]
        }
        (false, false) => [
            g.zone_center_crs(g.parse_id(&p[0])?, Crs::Epsg4326)?,
            g.zone_center_crs(g.parse_id(&p[1])?, Crs::Epsg4326)?,
        ],
        _ => return Err("geodesic takes two zone IDs or two coordinates".into()),
    };
    let [[lat1, lon1], [lat2, lon2]] = ends;
    let r = Ellipsoid::WGS84.inverse(lat1, lon1, lat2, lon2)?;
    let u = Surface::Wgs84Authalic.direction(lat1, lon1)?;
    let v = Surface::Wgs84Authalic.direction(lat2, lon2)?;
    let sphere = u.cross(v).length().atan2(u.dot(v)) * Surface::Wgs84Authalic.radius();
    Ok(json!({
        "distanceMeters": r.distance_m,
        "azimuth1": r.azimuth1_deg,
        "azimuth2": r.azimuth2_deg,
        "authalicSphereDistanceMeters": sphere,
    }))
}

/// Geodetic `[lat, lon]` from a coordinate operand in the order of `crs`.
fn coordinates(text: &str, crs: Crs) -> Result<[f64; 2]> {
    let c = crate::csv::<f64>(text, 2)?;
    Ok(match crs {
        Crs::Epsg4326 => [c[0], c[1]],
        Crs::Crs84 => [c[1], c[0]],
    })
}
