"""Build and capture geometry exports with source-change detection."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = ["src/analytic_base.rs", "src/hex_a3.rs", "src/hex_geometry.rs",
           "src/hex_slice_dice.rs", "src/hex_metric.rs", "src/mesh.rs", "src/polyhedra.rs",
           "experiments/primal-dual-v0.9/src/main.rs", "experiments/primal-dual-v0.9/Cargo.toml",
           "experiments/primal-dual-v0.9/Cargo.lock", "experiments/primal-dual-v0.9/capture.py"]


def source_hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCES}


def main():
    before = source_hashes()
    started = datetime.now(timezone.utc).isoformat()
    command = ["cargo", "run", "--locked", "--release", "--manifest-path", str(HERE/"Cargo.toml"),
               "--target-dir", str(ROOT/"target/primal-reference-check"), "--", str(HERE/"raw")]
    subprocess.run(command, cwd=ROOT, check=True)
    after = source_hashes()
    if before != after:
        changed = [name for name in before if before[name] != after[name]]
        raise RuntimeError(f"geometry source changed during capture; rerun after edits stop: {changed}")
    provenance = {"schema":"primal-dual-native-capture-v1", "started_utc":started,
                  "finished_utc":datetime.now(timezone.utc).isoformat(), "command":command,
                  "source_sha256":before, "source_unchanged_during_capture":True,
                  "rustc":subprocess.check_output(["rustc","--version"],text=True).strip()}
    (HERE/"raw/capture-provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__ == "__main__":
    main()
