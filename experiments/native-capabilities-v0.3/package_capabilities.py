"""Package and hash the source and native capability evidence (stdlib only)."""
from pathlib import Path
import hashlib
import json
import platform
import re
import subprocess
import tomllib
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FROZEN_SHA = "06fb2dd0f1a3d5540fc879ac9821b1a113daf7b58abb45cfb55c5afc6c218f6f"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def totals(path):
    content = path.read_text(encoding="utf-8-sig")
    assert "test result: FAILED" not in content, path
    rows = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;", content)
    assert rows, path
    return [sum(int(row[i]) for row in rows) for i in range(3)]


def main():
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    if version != "0.3.0":
        raise RuntimeError("Extract catalan_native_capabilities_v0.3.0.zip to reproduce v0.3; current source has another version.")
    frozen = ROOT / "output/catalan_hex_research_v0.2.0.zip"
    # An extracted v0.3 source bundle need not include the separate v0.2 ZIP.
    frozen_present = frozen.exists()
    if frozen_present:
        assert sha(frozen) == FROZEN_SHA, "frozen v0.2 archive changed"
    logs = ROOT / "docs/validation"
    assert totals(logs / "native_0_3_tests.txt") == [136, 0, 1]
    assert totals(logs / "native_0_3_doctests.txt") == [1, 0, 0]
    assert totals(logs / "native_0_3_stress.txt") == [1, 0, 0]
    oracle = json.loads((HERE / "moment_oracle.json").read_text())
    snapshot = json.loads((HERE / "snapshot.json").read_text())
    assert snapshot["version"] == "0.3.0"
    assert oracle["all_passed"] and len(oracle["cases"]) == 52
    assert oracle["snapshot_sha256"] == sha(HERE / "snapshot.json")
    assert len(snapshot["complete_level_audits"]) == 15
    probe = (HERE / "review-probe/probe_output.txt").read_text(encoding="utf-8-sig")
    assert "slender accepted=0 rejected=24" in probe
    assert "passed=3200 existing_geometry_errors=0 metric_failures=0" in probe

    files = [ROOT / p for p in ["Cargo.toml", "Cargo.lock", "README.md", ".gitignore"]]
    for directory in ["src", "tests", "examples", "docs", "scripts", "experiments/native-capabilities-v0.3"]:
        files += [p for p in (ROOT / directory).rglob("*") if p.is_file()
                  and not {"__pycache__", "target"}.intersection(p.relative_to(ROOT).parts)
                  and p.suffix != ".pyc" and p.name != "source_manifest.json"]
    files = sorted(set(files), key=lambda p: p.relative_to(ROOT).as_posix())
    hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    manifest = {
        "version": "0.3.0",
        "scope": "source and native capability evidence; historical report assets are separate",
        "frozen_v0_2_sha256": FROZEN_SHA,
        "toolchain": {"rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
                      "cargo": subprocess.check_output(["cargo", "--version"], text=True).strip(),
                      "python": platform.python_version(), "platform": platform.platform()},
        "verification": {"routine_passed": 136, "doctests_passed": 1, "release_stress_passed": 1,
                         "snapshot_polygons": 52, "complete_level_audits": 15,
                         "review_metric_query_attempts": 3200},
        "sha256": hashes,
    }
    manifest_path = HERE / "source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files.append(manifest_path)
    output = ROOT / "output/catalan_native_capabilities_v0.3.0.zip"
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(files):
            info = zipfile.ZipInfo("catalan-dggs/" + path.relative_to(ROOT).as_posix(), (2026, 10, 29, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files)
        for path in files:
            data = archive.read("catalan-dggs/" + path.relative_to(ROOT).as_posix())
            assert hashlib.sha256(data).hexdigest() == sha(path), path
    if frozen_present:
        assert sha(frozen) == FROZEN_SHA
    digest = sha(output)
    output.with_suffix(".sha256.txt").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(output), "bytes": output.stat().st_size,
                      "files": len(files), "sha256": digest,
                      "frozen_v0_2_present_and_verified": frozen_present}, indent=2))


if __name__ == "__main__":
    main()
