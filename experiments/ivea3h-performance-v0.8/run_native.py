"""Record source/toolchain provenance, build once, then retain all stdout."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def manifest():
    files = sorted((ROOT / "src").rglob("*.rs")) + [ROOT / "Cargo.toml", ROOT / "Cargo.lock", HERE / "PROTOCOL.md", HERE / "native-runner/src/main.rs", HERE / "native-runner/Cargo.toml"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def run(command):
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()


def main():
    raw_dir = HERE / "raw"
    raw_dir.mkdir(exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    phase = sys.argv[2] if len(sys.argv) > 2 else ""
    geometry = sys.argv[3] if len(sys.argv) > 3 else "interpolating"
    if geometry not in ("interpolating", "intrinsic"):
        raise ValueError("geometry must be interpolating or intrinsic")
    suffix = f"{phase}-{mode}" if phase else mode
    before = manifest()
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(ROOT / "target/performance-check")
    env["MBD_BENCH_GEOMETRY"] = geometry
    build = subprocess.run(["cargo", "build", "--release", "--manifest-path", str(HERE / "native-runner/Cargo.toml")], cwd=ROOT, env=env, capture_output=True, text=True)
    (raw_dir / f"native-build-{suffix}.log").write_text(build.stdout + build.stderr, encoding="utf-8")
    build.check_returncode()
    after = manifest()
    metadata = dict(kind="provenance", mode=mode, phase=phase, geometry=geometry, platform=platform.platform(), python=sys.version,
                    rustc=run(["rustc", "--version", "--verbose"]), git_head=run(["git", "rev-parse", "HEAD"]),
                    git_status=run(["git", "status", "--short"]), source_before=before, source_after=after,
                    source_unchanged_during_build=before == after,
                    caveat="Shared workstation; other development processes may contend for CPU. Sequential measured engines, no GPU.")
    (raw_dir / f"native-provenance-{suffix}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if before != after:
        raise RuntimeError("Source changed during build; rerun to establish actual binary provenance")
    with (raw_dir / f"native-{suffix}.jsonl").open("w", encoding="utf-8") as out, (raw_dir / f"native-{suffix}.stderr").open("w", encoding="utf-8") as err:
        result = subprocess.run([str(ROOT / "target/performance-check/release/ivea3h-performance-runner.exe"), mode], cwd=ROOT, stdout=out, stderr=err, env=env)
    (raw_dir / f"native-exit-{suffix}.json").write_text(json.dumps(dict(returncode=result.returncode, source_after_measurement=manifest()), indent=2), encoding="utf-8")
    result.check_returncode()


if __name__ == "__main__":
    main()
