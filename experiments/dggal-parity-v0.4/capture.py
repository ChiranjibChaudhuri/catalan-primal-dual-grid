"""Capture actual native CLI workflows on eight configurations; stdlib only."""
from pathlib import Path
import json
import os
import subprocess
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    if version != "0.4.0":
        raise RuntimeError("Use the version-0.4 source bundle for these versioned fixtures.")
    subprocess.run(["cargo", "build", "--locked", "--release", "--bin", "mbd"], cwd=ROOT, check=True)
    metadata = json.loads(subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--no-deps"], cwd=ROOT))
    binary = Path(metadata["target_directory"]) / "release" / ("mbd.exe" if os.name == "nt" else "mbd")
    summary = []
    configurations = [("triangle", [])] + [(f"hex-{a}", ["--family", "hex", "--aperture", str(a), "--hex-geometry", "intrinsic"])
                                                   for a in [3, 4, 7, 13, 9, 49, 169]]
    for name, specific in configurations:
        flags = ["--base", "paper", "--refinements", "0"] + specific
        folder = HERE / "fixtures" / name

        def call(*arguments):
            result = subprocess.run([str(binary)] + flags + list(arguments), cwd=ROOT, check=True, capture_output=True)
            return json.loads(result.stdout)

        cap = call("capabilities")
        assert len(cap["dggalMethods"]) == 58 and not cap["dggalRuntimeRequired"]
        write(folder / "capabilities.json", cap)
        identity = call("numeric-id", "0")
        parent = identity["zoneId"]
        assert call("numeric-id", parent) == identity
        write(folder / "numeric-id.json", identity)
        neighbors = call("neighbors", parent)
        for neighbor in neighbors:
            back = call("neighbors", neighbor["zoneId"])[neighbor["reverseSlot"]]
            assert back["zoneId"] == parent and back["reverseSlot"] == neighbor["slot"]
        write(folder / "neighbors.json", neighbors)
        extent = call("extent", parent, "--crs", "OGC:CRS84")
        latitude_first = call("extent", parent, "--crs", "EPSG:4326")
        assert extent["lower"] == latitude_first["lower"][::-1]
        write(folder / "extent.json", extent)
        subzones = call("sub", parent, "--depth", "1")
        data = [100*z + 10*t + b for z in range(len(subzones)) for t in range(2) for b in range(3)]
        input_path = folder / "input.json"
        write(input_path, {"dimensions": [{"name": "time", "coordinates": [0, 1]},
                                         {"name": "band", "coordinates": ["r", "g", "b"]}], "values": {"signal": data}})
        encoded = call("encode-data", parent, str(input_path), "--depth", "1")
        tensor_path = folder / "tensor.json"
        write(tensor_path, encoded)
        geo = call("togeo", str(tensor_path), "--slice", "time=1,band=2", "--centroids")
        assert call("togeo", str(tensor_path), "--slice", '[["time",1],["band",2]]', "--centroids") == geo
        assert len(geo["features"]) == len(subzones)
        for index, feature in enumerate(geo["features"]):
            assert feature["id"] == subzones[index] and feature["properties"]["signal"] == 100*index+12
        write(folder / "slice.geojson", geo)
        audit = call("validate", "1")
        assert audit["complete"] and (name == "triangle" or audit["pentagons"] == "12")
        write(folder / "audit.json", audit)
        summary.append({"configuration": name, "grid_id": cap["configuration"], "subzone_count": len(subzones),
                        "tensor_elements": len(data), "checked_audit_cells": audit["checkedZones"],
                        "area_closure_steradians": audit["coverageResidual_steradians"]})
    write(HERE / "summary.json", {"version": version, "all_passed": True, "configurations": summary,
                                "complete_audit_cells": str(sum(int(s["checked_audit_cells"]) for s in summary))})
    print(json.dumps({"configurations": len(summary), "complete_audit_cells": sum(int(s["checked_audit_cells"]) for s in summary),
                      "all_workflows_passed": True}, indent=2))


if __name__ == "__main__":
    main()
