use catalan_dggs::{
    geographic::{Crs, Surface},
    native::{Family, HierarchyRelation, Limits, NativeGrid, Zone},
};
use serde_json::{Value, json};
use std::{error::Error, hint::black_box, time::Instant};
type R<T> = Result<T, Box<dyn Error>>;

fn grid_recipe() -> R<NativeGrid> {
    let family = if std::env::var("MBD_BENCH_APERTURE").as_deref() == Ok("3") {
        Family::Hexagon
    } else { Family::Hexagon4 };
    Ok(NativeGrid::primal_dual(family, Surface::Wgs84Authalic, Limits::default())?)
}
fn grid() -> R<NativeGrid> {
    if std::env::var("MBD_BENCH_APERTURE").as_deref() == Ok("3") { return grid_recipe(); }
    let snapshot:Value = serde_json::from_str(include_str!("../../default-configuration.json"))?;
    Ok(NativeGrid::from_configuration_snapshot(&snapshot,Limits::default(),100_000)?)
}
fn measure(case: &str, level: u8, count: usize, operation: &str, mut f: impl FnMut() -> R<Value>) {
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
    if level == 4 || level == 5 || case != "whole" {
        let selected = if case == "whole" { &zones[..zones.len().min(32)] } else { zones };
        let zones = selected;
        let n = zones.len();
        measure(case, level, n, "geometric_parent_stencil_build", || {
            let s =
                g.geometric_hierarchy_stencil(level, HierarchyRelation::Parents, Some(zones))?;
            Ok(json!({"inputs":s.input_ranks.len(),"edges":s.indices.len()}))
        });
        let built = g.geometric_hierarchy_stencil(level, HierarchyRelation::Parents, Some(zones))?;
        measure(case, level, n, "geometric_parent_sealed_support_export", || {
            let doc = built.support_document(g)?;
            Ok(json!({"bytes":serde_json::to_vec(&doc)?.len()}))
        });
        measure(
            case,
            level,
            n,
            "geometric_parent_build_and_support_export",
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
fn disk(g: &NativeGrid, level: u8, coordinates: [f64; 2]) -> R<Vec<Zone>> {
    use std::collections::{BTreeSet,VecDeque};
    let seed = g.zone_from_crs(level, Crs::Epsg4326, coordinates)?;
    let mut seen = BTreeSet::from([seed]);
    let mut pending = VecDeque::from([(seed,0)]);
    while let Some((zone, depth)) = pending.pop_front() {
        if depth == 3 { continue; }
        for neighbor in g.neighbors(zone)? {
            if seen.insert(neighbor) {
                if seen.len() > 256 { return Err("visited cap exceeded".into()); }
                pending.push_back((neighbor,depth+1));
            }
        }
    }
    Ok(seen.into_iter().collect())
}
fn correctness(g: &NativeGrid, level: u8, zones: &[Zone], case: &str) -> R<()> {
    use sha2::{Digest,Sha256};
    let mut hash = Sha256::new();
    let mut query = g.query();
    let mut area = 0.0;
    let mut pentagons = 0;
    for &zone in zones {
        hash.update(g.text_id(zone)?.as_bytes());
        for x in query.center(zone)?.to_array() { hash.update(x.to_bits().to_le_bytes()); }
        let polygon = query.polygon(zone)?;
        area += polygon.area()*g.surface().radius().powi(2);
        hash.update(polygon.area().to_bits().to_le_bytes());
        for point in polygon.vertices() {
            for x in point.to_array() { hash.update(x.to_bits().to_le_bytes()); }
        }
        let ns = g.neighbors(zone)?;
        pentagons += usize::from(ns.len() == 5);
        for n in ns { hash.update(g.zone_rank(n)?.to_le_bytes()); }
    }
    for [lon,lat] in points() {
        let p=g.surface().from_crs(Crs::Crs84,[lon,lat])?;
        hash.update(g.zone_rank(query.point_to_zone(p,level)?)?.to_le_bytes());
    }
    println!("{}",json!({"kind":"correctness","case":case,"level":level,"count":zones.len(),"configuration":g.configuration_id(),"sha256":format!("{:x}",hash.finalize()),"pentagons":pentagons,"actual_mean_area_m2":area/zones.len() as f64}));
    Ok(())
}
fn main() -> R<()> {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "whole".into());
    let control = std::env::var("MBD_BENCH_APERTURE").as_deref() == Ok("3");
    let level = if control {5} else {4};
    if mode == "whole" {
        measure("construction",0,1,"grid_recipe_construction",||Ok(json!({"id":grid_recipe()?.configuration_id()})));
        if !control {
            let text=include_str!("../../default-configuration.json");
            let snapshot:Value=serde_json::from_str(text)?;
            measure("construction",0,1,"snapshot_json_parse",|| {
                let value:Value=serde_json::from_str(black_box(text))?;
                Ok(json!({"fields":value.as_object().unwrap().len()}))
            });
            measure("construction",0,1,"snapshot_validated_replay",|| {
                Ok(json!({"id":NativeGrid::from_configuration_snapshot(black_box(&snapshot),Limits::default(),100_000)?.configuration_id()}))
            });
        }
    }
    let g=grid()?;
    println!("{}",json!({"kind":"configuration","geometry":format!("{:?}",g.hex_geometry()),"aperture":if control {3} else {4},"configuration_id":g.configuration_id()}));
    if mode == "whole" || mode == "correctness" {
        let zones=g.list_zones(level,None)?;
        if mode == "correctness" { correctness(&g,level,&zones,"whole")?; }
        else {
            measure("whole",level,zones.len(),"enumeration",||Ok(json!({"count":g.list_zones(level,None)?.len()})));
            suite(&g,"whole",level,&zones,true)?;
        }
    }
    if mode == "profile" {
        use catalan_dggs::analytic_base::{pentakis_seed,slice_dice_inverse};
        let seed=pentakis_seed()?;
        let f=seed.faces()[0];
        let apex=f.iter().position(|&v|v<12).unwrap();
        let vertices=std::array::from_fn(|i|seed.vertices()[f[(apex+i)%3] as usize]);
        let barys:Vec<_>=(1..=20000).map(|i|{let m=i as f64/20001.0;[0.2,0.8*(1.0-m),0.8*m]}).collect();
        measure("root_map_profile",0,barys.len(),"unprepared_root_map",||{
            let mut checksum=0.;
            for &bary in &barys { let p=slice_dice_inverse(black_box(vertices),black_box(bary))?;checksum+=p.x+p.y+p.z; }
            Ok(json!({"checksum":checksum}))
        });
    }
    if mode.starts_with("fine-") || mode.starts_with("check-fine-") {
        let name=mode.trim_start_matches("check-").trim_start_matches("fine-");
        let own_pentagon=|| -> R<[f64;2]> {
            let z=(0..g.count_zones(0)?).map(|r|g.zone_at_rank(0,r).unwrap()).find(|&z|g.neighbors(z).unwrap().len()==5).unwrap();
            Ok(g.zone_center_crs(z,Crs::Epsg4326)?)
        };
        let coordinates=match name {
            "ordinary"=>[43.65,-79.38],"seam"=>[0.,180.],
            "ivea-pentagon"=>[58.39714590743127,-168.79999999999993],
            "own-pentagon"=>own_pentagon()?,_=>return Err("unknown fine case".into())
        };
        println!("{}",json!({"kind":"bounded_disk","case":name,"seed_lat_lon":coordinates,"radius":3,"visited_cap":256}));
        let zones=disk(&g,12,coordinates)?;
        if mode.starts_with("check-") { correctness(&g,12,&zones,name)?; }
        else {
            measure(name,12,zones.len(),"bounded_disk_enumeration",||Ok(json!({"count":disk(&g,12,coordinates)?.len()})));
            suite(&g,name,12,&zones,true)?;
        }
    }
    Ok(())
}
