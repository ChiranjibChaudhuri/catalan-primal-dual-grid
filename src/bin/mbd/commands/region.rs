//! Region covering commands (`cover`, `trace`, `buffer`).
//!
//! Add a command by appending a `Command` to `COMMANDS`; see the template in
//! `commands/mod.rs`. Nothing outside this file needs to change.
//!
//! GeoJSON input is always longitude, latitude. Output is the zone-ID JSON
//! document of `list`; `--compact` and `-o` behave as they do there.

use super::Command;
use crate::{Args, Result};
use catalan_dggs::{
    geographic::Crs,
    native::{
        NativeGrid, Zone,
        region::{CoverMode, EdgeKind, RingOrientation, SphericalRegion, path_from_crs},
    },
};
use serde_json::Value;
use std::collections::BTreeSet;

pub const COMMANDS: &[Command] = &[
    Command {
        name: "cover",
        help: "cover FILE [L]          Cells of a GeoJSON (Multi)Polygon: --mode center|intersects|within --edges great-circle|lonlat --orientation smaller|right-hand",
        value_options: &["mode", "edges", "orientation"],
        flag_options: &[],
        allowed_options: &["level", "compact"],
        positionals: (1, 2),
        owns_output: false,
        run: cover,
    },
    Command {
        name: "trace",
        help: "trace FILE [L]          Cells along a GeoJSON (Multi)LineString in path order, --edges great-circle|lonlat",
        value_options: &["edges"],
        flag_options: &[],
        allowed_options: &["level", "compact"],
        positionals: (1, 2),
        owns_output: false,
        run: trace,
    },
    Command {
        name: "buffer",
        help: "buffer coord1,coord2 RADIUS_M [L] Cells of a metric-radius disk (--crs order), --mode center|intersects|within",
        value_options: &["mode"],
        flag_options: &[],
        allowed_options: &["level", "compact", "crs"],
        positionals: (2, 3),
        owns_output: false,
        run: buffer,
    },
];

fn mode(a: &Args) -> Result<CoverMode> {
    match a.option("mode").unwrap_or("center") {
        "center" => Ok(CoverMode::Center),
        "intersects" => Ok(CoverMode::Intersects),
        "within" => Ok(CoverMode::Within),
        _ => Err("mode must be center, intersects or within".into()),
    }
}

fn edges(a: &Args) -> Result<EdgeKind> {
    match a.option("edges").unwrap_or("great-circle") {
        "great-circle" => Ok(EdgeKind::GreatCircle),
        "lonlat" => Ok(EdgeKind::LonLat),
        _ => Err("edges must be great-circle or lonlat".into()),
    }
}

fn orientation(a: &Args) -> Result<RingOrientation> {
    match a.option("orientation").unwrap_or("smaller") {
        "smaller" => Ok(RingOrientation::SmallerSide),
        "right-hand" => Ok(RingOrientation::RightHand),
        _ => Err("orientation must be smaller or right-hand".into()),
    }
}

/// The zone-ID document of `list`, compacted with `--compact`.
fn document(g: &NativeGrid, a: &Args, zones: Vec<Zone>, level: u8) -> Result<Value> {
    if a.flag("compact") {
        let zones = g.compact(&zones, Some(level))?.zones;
        crate::set_document(g, &zones, level)
    } else {
        crate::ids(g, &zones)
    }
}

/// The geometries of a GeoJSON geometry, `Feature` or `FeatureCollection`.
fn geometries(doc: &Value) -> Result<Vec<&Value>> {
    match doc["type"].as_str() {
        Some("Feature") => Ok(vec![&doc["geometry"]]),
        Some("FeatureCollection") => doc["features"]
            .as_array()
            .ok_or("FeatureCollection needs a features array")?
            .iter()
            .map(|f| match f["type"].as_str() {
                Some("Feature") => Ok(&f["geometry"]),
                _ => Err("FeatureCollection members must be Features".into()),
            })
            .collect(),
        Some(_) => Ok(vec![doc]),
        None => Err("GeoJSON object needs a type".into()),
    }
}

fn position(v: &Value) -> Result<[f64; 2]> {
    let a = v
        .as_array()
        .filter(|a| a.len() >= 2)
        .ok_or("a GeoJSON position needs longitude and latitude")?;
    let number = |x: &Value| x.as_f64().ok_or("GeoJSON coordinates must be numbers");
    Ok([number(&a[0])?, number(&a[1])?])
}

fn positions(v: &Value) -> Result<Vec<[f64; 2]>> {
    v.as_array()
        .ok_or("GeoJSON coordinates must be arrays")?
        .iter()
        .map(position)
        .collect()
}

type Rings = Vec<Vec<[f64; 2]>>;

fn rings(v: &Value) -> Result<Rings> {
    let rings = v
        .as_array()
        .ok_or("GeoJSON coordinates must be arrays")?
        .iter()
        .map(positions)
        .collect::<Result<Rings>>()?;
    if rings.is_empty() {
        return Err("a Polygon needs an exterior ring".into());
    }
    Ok(rings)
}

fn read_geojson(g: &NativeGrid, path: &str) -> Result<Value> {
    let cap = g
        .limits()
        .max_visits
        .saturating_mul(64)
        .saturating_add(8192)
        .min(usize::MAX / 2);
    Ok(serde_json::from_slice(&crate::read_bounded_file(
        path,
        cap,
        "GeoJSON input",
    )?)?)
}

fn cover(g: &NativeGrid, a: &Args) -> Result<Value> {
    let p = a.operands();
    let level = crate::selected_level(g, a, p.get(1))?;
    let (mode, edges, orientation) = (mode(a)?, edges(a)?, orientation(a)?);
    let doc = read_geojson(g, &p[0])?;
    let mut polygons = Vec::new();
    for geometry in geometries(&doc)? {
        let coordinates = &geometry["coordinates"];
        if coordinates.is_null() {
            return Err("GeoJSON geometry needs coordinates".into());
        }
        match geometry["type"].as_str() {
            Some("Polygon") => polygons.push(rings(coordinates)?),
            Some("MultiPolygon") => {
                for polygon in coordinates
                    .as_array()
                    .ok_or("GeoJSON coordinates must be arrays")?
                {
                    polygons.push(rings(polygon)?);
                }
            }
            _ => return Err("cover needs a Polygon or MultiPolygon geometry".into()),
        }
    }
    let mut zones = BTreeSet::new();
    for polygon in polygons {
        let region = SphericalRegion::from_crs(
            g.surface(),
            Crs::Crs84,
            &polygon[0],
            &polygon[1..],
            edges,
            orientation,
            g.limits().max_visits,
        )?;
        zones.extend(g.cover_region(level, &region, mode)?);
        if zones.len() > g.limits().max_zones {
            return Err("result exceeds configured resource limits".into());
        }
    }
    document(g, a, zones.into_iter().collect(), level)
}

fn trace(g: &NativeGrid, a: &Args) -> Result<Value> {
    let p = a.operands();
    let level = crate::selected_level(g, a, p.get(1))?;
    let edges = edges(a)?;
    let doc = read_geojson(g, &p[0])?;
    let mut lines = Vec::new();
    for geometry in geometries(&doc)? {
        let coordinates = &geometry["coordinates"];
        if coordinates.is_null() {
            return Err("GeoJSON geometry needs coordinates".into());
        }
        match geometry["type"].as_str() {
            Some("LineString") => lines.push(positions(coordinates)?),
            Some("MultiLineString") => lines.extend(rings(coordinates)?),
            _ => return Err("trace needs a LineString or MultiLineString geometry".into()),
        }
    }
    let mut zones: Vec<Zone> = Vec::new();
    for line in lines {
        let path = path_from_crs(g.surface(), Crs::Crs84, &line, edges, g.limits().max_visits)?;
        for z in g.trace_path(level, &path)? {
            if zones.last() != Some(&z) {
                zones.push(z);
            }
        }
        if zones.len() > g.limits().max_zones {
            return Err("result exceeds configured resource limits".into());
        }
    }
    document(g, a, zones, level)
}

fn buffer(g: &NativeGrid, a: &Args) -> Result<Value> {
    let p = a.operands();
    let c = crate::csv::<f64>(&p[0], 2)?;
    let radius: f64 = p[1].parse()?;
    let level = crate::selected_level(g, a, p.get(2))?;
    let center = g.surface().from_crs(a.crs()?, [c[0], c[1]])?;
    let zones = g.cover_cap(level, center, radius, mode(a)?)?;
    document(g, a, zones, level)
}
