use catalan_dggs::{
    geographic::{Crs, GeoExtent, Surface},
    native::{Family, HierarchyRelation, Limits, NativeGrid, Zone},
};
use serde_json::{Value, json};
use std::{error::Error, hint::black_box, time::Instant};
type R<T> = Result<T, Box<dyn Error>>;

fn grid() -> R<NativeGrid> {
    let grid = NativeGrid::paper_with_family(
        Family::Hexagon,
        0,
        Surface::Wgs84Authalic,
        Limits::default(),
        100_000,
    )?;
    Ok(
        if std::env::var("MBD_BENCH_GEOMETRY").as_deref() == Ok("intrinsic") {
            grid.with_hex_geometry(catalan_dggs::hex_a3::HexGeometry::Intrinsic)?
        } else {
            grid
        },
    )
}
fn measure(case: &str, level: u8, count: usize, operation: &str, mut f: impl FnMut() -> R<Value>) {
    if std::env::args().nth(1).as_deref() == Some("quiet")
        && !((level == 5
            && [
                "neighbors",
                "centers_unit_vectors_reused_query",
                "centers_wgs84_reused_query",
                "polygons_unit_vectors_reused_query",
                "polygons_wgs84_reused_query",
            ]
            .contains(&operation))
            || (level == 3 && operation.starts_with("geometric_parent")))
    {
        return;
    }
    for sample in -2..7 {
        let start = Instant::now();
        let result = f();
        let elapsed = start.elapsed().as_nanos();
        let mut record = json!({"engine":"native-rust-release", "case":case,"level":level,"count":count,"operation":operation,"sample":sample,"warmup":sample<0,"elapsed_ns":elapsed});
        match result {
            Ok(value) => {
                black_box(&value);
                record["result"] = value;
                record["status"] = json!("ok");
            }
            Err(e) => {
                record["status"] = json!("error");
                record["error"] = json!(e.to_string());
            }
        }
        println!("{record}");
    }
}
fn points() -> Vec<[f64; 2]> {
    let mut state = 20261030u32;
    let mut u = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(state) / 4294967296.0
    };
    (0..64)
        .map(|_| {
            let lat = -70.0 + 140.0 * u();
            let lon = -180.0 + 360.0 * u();
            [lon, lat]
        })
        .collect()
}
fn suite(g: &NativeGrid, case: &str, level: u8, zones: &[Zone], geometry: bool) -> R<()> {
    let n = zones.len();
    println!(
        "{}",
        json!({"engine":"native-rust-release","kind":"case","case":case,"level":level,"count":n,"population":g.count_zones(level)?.to_string(),"mean_reference_area_m2":g.reference_area(level)?,"zone_ranks":zones.iter().map(|&z|g.zone_rank(z).unwrap().to_string()).collect::<Vec<_>>()})
    );
    measure(case, level, n, "neighbors", || {
        let rows = zones
            .iter()
            .map(|&z| g.neighbors(z))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(json!({"edges":rows.iter().map(Vec::len).sum::<usize>()}))
    });
    measure(case, level, n, "parents", || {
        let rows = zones
            .iter()
            .map(|&z| g.parents(z))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(json!({"edges":rows.iter().map(Vec::len).sum::<usize>()}))
    });
    measure(case, level, n, "children", || {
        let rows = zones
            .iter()
            .map(|&z| g.children(z))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(json!({"edges":rows.iter().map(Vec::len).sum::<usize>()}))
    });
    measure(case, level, n, "stencil_build", || {
        let s = g.hex_stencil(level, Some(zones))?;
        Ok(json!({"inputs":s.input_ranks.len(),"outputs":s.output_ranks.len()}))
    });
    measure(case, level, n, "logical_parent_stencil", || {
        let s = g.hierarchy_stencil(level, HierarchyRelation::Parents, Some(zones))?;
        Ok(json!({"inputs":s.input_ranks.len(),"edges":s.indices.len()}))
    });
    for fresh in [true, false] {
        let mut query = g.query();
        let suffix = if fresh { "fresh_query" } else { "reused_query" };
        measure(
            case,
            level,
            n,
            &format!("centers_unit_vectors_{suffix}"),
            || {
                if fresh {
                    query = g.query();
                }
                let centers = zones
                    .iter()
                    .map(|&z| query.center(z))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(json!({"checksum":centers.iter().map(|p|p.x+p.y+p.z).sum::<f64>()}))
            },
        );
        let mut query = g.query();
        measure(case, level, n, &format!("centers_wgs84_{suffix}"), || {
            if fresh {
                query = g.query();
            }
            let centers = zones
                .iter()
                .map(|&z| Ok(g.surface().to_crs(Crs::Epsg4326, query.center(z)?)?))
                .collect::<R<Vec<_>>>()?;
            Ok(json!({"checksum":centers.iter().flatten().sum::<f64>()}))
        });
        if geometry {
            let mut query = g.query();
            measure(
                case,
                level,
                n,
                &format!("polygons_unit_vectors_{suffix}"),
                || {
                    if fresh {
                        query = g.query();
                    }
                    let polygons = zones
                        .iter()
                        .map(|&z| query.polygon(z))
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok(
                        json!({"vertices":polygons.iter().map(|p|p.vertices().len()).sum::<usize>(),"area_m2":polygons.iter().map(|p|p.area()*g.surface().radius().powi(2)).sum::<f64>()}),
                    )
                },
            );
            let mut query = g.query();
            measure(case, level, n, &format!("polygons_wgs84_{suffix}"), || {
                if fresh {
                    query = g.query();
                }
                let mut polygons = Vec::new();
                for &z in zones {
                    polygons.push(
                        query
                            .polygon(z)?
                            .vertices()
                            .iter()
                            .map(|&p| g.surface().to_crs(Crs::Epsg4326, p))
                            .collect::<Result<Vec<_>, _>>()?,
                    );
                }
                Ok(
                    json!({"vertices":polygons.iter().map(Vec::len).sum::<usize>(),"checksum":polygons.iter().flatten().flatten().sum::<f64>()}),
                )
            });
        }
    }
    let coords = points();
    let dirs = coords
        .iter()
        .map(|&p| g.surface().from_crs(Crs::Crs84, p))
        .collect::<Result<Vec<_>, _>>()?;
    let mut query = g.query();
    measure(
        case,
        level,
        coords.len(),
        "point_lookup_reused_query",
        || {
            let zones = dirs
                .iter()
                .map(|&p| query.point_to_zone(p, level))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(
                json!({"checksum":zones.iter().map(|&z|g.zone_rank(z).unwrap()).sum::<u128>().to_string()}),
            )
        },
    );
    let s = g.hex_stencil(level, Some(zones))?;
    let doc = json!({"indices":s.indices,"degrees":s.degrees,"inputRanks":s.input_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),"outputRanks":s.output_ranks.iter().map(u128::to_string).collect::<Vec<_>>()});
    measure(case, level, n, "stencil_json_serialization", || {
        Ok(json!({"bytes":serde_json::to_vec(&doc)?.len()}))
    });
    if level == 3 || case != "whole" {
        measure(case, level, n, "geometric_parent_stencil_build", || {
            let s =
                g.geometric_hierarchy_stencil(level, HierarchyRelation::Parents, Some(zones))?;
            Ok(json!({"inputs":s.input_ranks.len(),"edges":s.indices.len()}))
        });
        measure(
            case,
            level,
            n,
            "geometric_parent_complete_support_export",
            || {
                let s =
                    g.geometric_hierarchy_stencil(level, HierarchyRelation::Parents, Some(zones))?;
                let doc = s.support_document(g)?;
                Ok(json!({"support_keys":doc.as_object().map(|o|o.len())}))
            },
        );
    }
    Ok(())
}
fn main() -> R<()> {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if mode == "all" || mode == "whole" {
        measure("construction", 0, 1, "grid_construction", || {
            let g = grid()?;
            Ok(json!({"id":g.configuration_id()}))
        });
    }
    let g = grid()?;
    if mode == "quiet" {
        suite(&g, "whole", 5, &g.list_zones(5, None)?, true)?;
        suite(&g, "whole", 3, &g.list_zones(3, None)?, false)?;
    }
    println!(
        "{}",
        json!({"kind":"configuration","geometry":format!("{:?}",g.hex_geometry()),"configuration_id":g.configuration_id()})
    );
    if mode == "diagnostic" {
        let [plat, plon] = g.zone_center_crs(g.zone_at_rank(0, 0)?, Crs::Epsg4326)?;
        for (name, b) in [
            ("ordinary", [43.625, -79.405, 43.675, -79.355]),
            (
                "native_pentagon",
                [plat - 0.025, plon - 0.025, plat + 0.025, plon + 0.025],
            ),
        ] {
            let bbox = GeoExtent::new(b[0], b[1], b[2], b[3])?;
            let zones = g.list_zones(15, Some(bbox))?;
            let mut query = g.query();
            let mut rows = Vec::new();
            for z in zones {
                let poly = query.polygon(z)?;
                rows.push(json!({"rank":g.zone_rank(z)?.to_string(),"center":g.surface().geographic(query.center(z)?)?,"area_m2":poly.area()*g.surface().radius().powi(2),"degree":g.neighbors(z)?.len(),"vertices":poly.vertices().iter().map(|&p|g.surface().geographic(p)).collect::<Result<Vec<_>,_>>()?}));
            }
            println!(
                "{}",
                json!({"kind":"patch_diagnostic","case":name,"geometry":"interpolating","level":15,"bbox_south_west_north_east":b,"rows":rows})
            );
        }
    }
    if mode == "supplement" {
        use std::collections::{BTreeSet, VecDeque};
        for (name, coordinates) in [
            ("disk_ordinary", [43.65, -79.38]),
            ("disk_seam", [0.0, 180.0]),
            (
                "disk_ivea3h_pentagon",
                [58.39714590743127, -168.79999999999993],
            ),
        ] {
            let bounded_disk = || -> R<Vec<Zone>> {
                let seed = g.zone_from_crs(15, Crs::Epsg4326, coordinates)?;
                let mut seen = BTreeSet::from([seed]);
                let mut pending = VecDeque::from([(seed, 0)]);
                while let Some((zone, depth)) = pending.pop_front() {
                    if depth == 3 {
                        continue;
                    }
                    for neighbor in g.neighbors(zone)? {
                        if seen.insert(neighbor) {
                            if seen.len() > 256 {
                                return Err("supplementary visited cap exceeded".into());
                            }
                            pending.push_back((neighbor, depth + 1));
                        }
                    }
                }
                Ok(seen.into_iter().collect())
            };
            println!(
                "{}",
                json!({"kind":"bounded_disk","engine":"native-rust-release","case":name,"seed_lat_lon":coordinates,"radius":3,"visited_cap":256})
            );
            measure(name, 15, 0, "bounded_disk_enumeration", || {
                Ok(json!({"count":bounded_disk()?.len()}))
            });
            suite(&g, name, 15, &bounded_disk()?, true)?;
        }
    }
    if mode == "all" || mode == "whole" {
        for level in [3, 4, 5] {
            measure(
                "whole",
                level,
                g.count_zones(level)? as usize,
                "enumeration",
                || Ok(json!({"count":g.list_zones(level,None)?.len()})),
            );
            let zones = g.list_zones(level, None)?;
            suite(&g, "whole", level, &zones, true)?;
        }
    }
    if mode == "all" || mode == "patch" {
        let level = 15;
        let pentagon = (0..g.count_zones(0)?)
            .map(|r| g.zone_at_rank(0, r).unwrap())
            .find(|&z| g.neighbors(z).unwrap().len() == 5)
            .unwrap();
        let [plat, plon] = g.zone_center_crs(pentagon, Crs::Epsg4326)?;
        let patches = [
            ("ordinary", [43.625, -79.405, 43.675, -79.355]),
            ("seam", [-0.025, 179.975, 0.025, -179.975]),
            (
                "native_pentagon",
                [plat - 0.025, plon - 0.025, plat + 0.025, plon + 0.025],
            ),
        ];
        for (name, b) in patches {
            let bbox = GeoExtent::new(b[0], b[1], b[2], b[3])?;
            println!(
                "{}",
                json!({"engine":"native-rust-release","kind":"patch","case":name,"bbox_south_west_north_east":b})
            );
            measure(name, level, 0, "patch_enumeration", || {
                Ok(json!({"count":g.list_zones(level,Some(bbox))?.len()}))
            });
            match g.list_zones(level, Some(bbox)) {
                Ok(zones) => {
                    suite(&g, name, level, &zones, true)?;
                }
                Err(e) => println!(
                    "{}",
                    json!({"engine":"native-rust-release","case":name,"kind":"case_error","error":e.to_string()})
                ),
            }
        }
    }
    Ok(())
}
