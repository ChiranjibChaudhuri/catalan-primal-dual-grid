use serde_json::Value;
use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn geometry_derived_finite_volume_coefficients_are_exported() {
    let output = run(&[
        "--family",
        "hex",
        "--aperture",
        "3",
        "--base",
        "icosahedron",
        "--hex-geometry",
        "intrinsic",
        "finite-volume-stencil",
        "1",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let d: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(d["schema"], "catalan-finite-volume-v1");
    assert_eq!(d["topology"]["support"]["complete"], true);
    assert_eq!(d["units"]["areas"], "steradians");
    assert!(d["maxStableUnitStep"].as_f64().unwrap() > 0.0);
    assert_eq!(
        d["conductances"].as_array().unwrap().len(),
        d["outputAreas"].as_array().unwrap().len()
    );
}

#[test]
fn portable_configuration_and_support_are_exported_for_consumers() {
    let snapshot = run(&[
        "--family",
        "hex",
        "--aperture",
        "3",
        "--base",
        "icosahedron",
        "--hex-geometry",
        "intrinsic",
        "configuration-snapshot",
    ]);
    assert!(
        snapshot.status.success(),
        "{}",
        String::from_utf8_lossy(&snapshot.stderr)
    );
    let document: Value = serde_json::from_slice(&snapshot.stdout).unwrap();
    let path =
        std::env::temp_dir().join(format!("catalan-provider-cli-{}.json", std::process::id()));
    std::fs::write(&path, &snapshot.stdout).unwrap();
    let p = path.to_str().unwrap();
    for (command, level, relation) in [
        ("stencil", "1", None),
        ("geometric-stencil", "0", Some("children")),
        ("geometric-stencil", "1", Some("parents")),
    ] {
        let mut args = vec!["--snapshot", p, command, level];
        if let Some(r) = relation {
            args.extend(["--relation", r]);
        }
        let output = run(&args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let d: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(d["configuration"], document["configurationId"]);
        assert_eq!(d["support"]["complete"], true);
        assert_eq!(d["support"]["schema"], "catalan-stencil-support-v1");
        assert_eq!(
            d["support"]["requiredInputIds"].as_array().unwrap().len(),
            d["inputRanks"].as_array().unwrap().len()
        );
        if relation == Some("parents") {
            assert_eq!(d["parentOrder"], "ascending-global-rank-v1");
            for row in d["parentInputs"].as_array().unwrap() {
                let indices = row
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap())
                    .collect::<Vec<_>>();
                assert!(indices.windows(2).all(|p| p[0] < p[1]));
            }
        }
    }
    assert!(
        !run(&["--snapshot", p, "--hex-geometry", "interpolating", "info"])
            .status
            .success()
    );
    assert!(
        !run(&["--snapshot", p, "--family", "triangle", "info"])
            .status
            .success()
    );
    assert!(
        !run(&["--snapshot", p, "--max-base-faces", "2", "info"])
            .status
            .success()
    );
    std::fs::remove_file(path).unwrap();
}
