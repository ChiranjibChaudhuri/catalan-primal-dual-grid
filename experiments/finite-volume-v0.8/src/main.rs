use catalan_dggs::{
    hex_a3::HexGeometry,
    native::{Family, NativeGrid},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

fn sha256(path: &Path) -> String {
    Sha256::digest(fs::read(path).unwrap())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn main() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = directory.join("../..");
    let source_files = [
        "src/native/finite_volume.rs",
        "src/native/stencil.rs",
        "src/native/support.rs",
        "src/native/mod.rs",
        "src/hex_metric.rs",
        "src/spherical.rs",
        "src/geographic.rs",
        "experiments/finite-volume-v0.8/src/main.rs",
    ];
    let hashes = source_files
        .into_iter()
        .map(|path| (path.to_owned(), json!(sha256(&root.join(path)))))
        .collect::<serde_json::Map<_, _>>();
    let mut results = Vec::<Value>::new();
    for geometry in [HexGeometry::Interpolating, HexGeometry::Intrinsic] {
        let grid = NativeGrid::icosahedral(Family::Hexagon4)
            .unwrap()
            .with_hex_geometry(geometry)
            .unwrap();
        let mut previous_error: Option<f64> = None;
        for level in 0..=3 {
            let stencil = match grid.finite_volume_stencil(level, None) {
                Ok(stencil) => stencil,
                Err(error) => {
                    results.push(json!({"geometry":format!("{geometry:?}"),"level":level,"status":"rejected","error":error.to_string()}));
                    previous_error = None;
                    continue;
                }
            };
            let graph = stencil.topology();
            let mut query = grid.query();
            let centers = graph
                .input_ranks
                .iter()
                .map(|&rank| {
                    query
                        .center(grid.zone_at_rank(level, rank).unwrap())
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let mut axes = Vec::new();
            let mut combined_error = 0.0;
            let mut combined_reference = 0.0;
            for axis in 0..3 {
                let axis_name = ["x", "y", "z"][axis];
                let mut squared_error = 0.0;
                let mut squared_reference = 0.0;
                let mut max_error: f64 = 0.0;
                for (i, row) in graph.indices.iter().enumerate() {
                    let center = centers[row[0] as usize][axis];
                    let laplacian = (0..graph.degrees[i] as usize)
                        .map(|slot| {
                            stencil.conductances()[i][slot]
                                * (centers[row[slot + 1] as usize][axis] - center)
                        })
                        .sum::<f64>()
                        / stencil.output_areas()[i];
                    let reference = -2.0 * center;
                    let error = laplacian - reference;
                    squared_error += stencil.output_areas()[i] * error * error;
                    squared_reference += stencil.output_areas()[i] * reference * reference;
                    max_error = max_error.max(error.abs());
                }
                axes.push(json!({
                    "axis":axis_name,
                    "relativeAreaL2":(squared_error / squared_reference).sqrt(),
                    "areaRms":(squared_error / (4.0 * std::f64::consts::PI)).sqrt(),
                    "maxAbsolute":max_error,
                }));
                combined_error += squared_error;
                combined_reference += squared_reference;
            }
            let relative = (combined_error / combined_reference).sqrt();
            results.push(json!({
                "geometry":format!("{geometry:?}"), "configuration":grid.configuration_id(),
                "level":level, "status":"measured", "cells":graph.output_ranks.len(),
                "combinedRelativeAreaL2":relative,
                "errorReductionFromPrevious":previous_error.map(|previous| previous / relative),
                "observedOrderForHalvedNominalSpacing":previous_error.map(|previous| (previous / relative).log2()),
                "axes":axes,
            }));
            previous_error = Some(relative);
            if geometry == HexGeometry::Interpolating && level == 0 {
                let selected = [grid.zone_at_rank(0, 0).unwrap()];
                let sample = grid
                    .finite_volume_stencil(0, Some(&selected))
                    .unwrap()
                    .to_document(&grid)
                    .unwrap();
                fs::write(
                    directory.join("sample-pentagon-patch.json"),
                    serde_json::to_vec_pretty(&sample).unwrap(),
                )
                .unwrap();
            }
        }
    }
    let document = json!({
        "schema":"catalan-finite-volume-y1-measurement-v1",
        "scope":"native two-point finite volumes on locally checked spherical duals; no all-level Delaunay or universal convergence claim",
        "family":"Hexagon4", "levels":[0,1,2,3], "numericPrecision":"f64",
        "field":"native generator coordinates x,y,z sampled at cell centers",
        "reference":"unit-sphere Laplace-Beltrami Y1 eigenvalue: Delta x = -2 x",
        "errorNorm":"sqrt(sum_i A_i*(Lx_i+2*x_i)^2 / sum_i A_i*(-2*x_i)^2)",
        "sourceSha256":hashes, "results":results,
    });
    fs::write(
        directory.join("y1-convergence.json"),
        serde_json::to_vec_pretty(&document).unwrap(),
    )
    .unwrap();
    println!("{}", serde_json::to_string_pretty(&document).unwrap());
}
