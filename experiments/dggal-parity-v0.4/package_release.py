"""Package version-0.4 source/evidence; verify archives and every ZIP entry."""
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
FROZEN = {
    "catalan_hex_research_v0.2.0.zip": "06fb2dd0f1a3d5540fc879ac9821b1a113daf7b58abb45cfb55c5afc6c218f6f",
    "catalan_native_capabilities_v0.3.0.zip": "cf1b20d5096fe66c5837fba80a73c7103560fe3628daf023df3e814ffcd435b6",
}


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
    if version != "0.4.0":
        raise RuntimeError("Use the version-0.4 source bundle for this package runner.")
    frozen_status = {}
    for name, digest in FROZEN.items():
        path = ROOT / "output" / name
        if path.exists():
            assert sha(path) == digest, name
        frozen_status[name] = {"sha256": digest, "present_and_verified": path.exists()}
    logs = ROOT / "docs/validation"
    assert totals(logs / "native_0_4_tests.txt") == [150, 0, 1]
    assert totals(logs / "native_0_4_doctests.txt") == [1, 0, 0]
    assert totals(logs / "native_0_4_stress.txt") == [1, 0, 0]
    for name in ["native_0_4_fmt.txt", "native_0_4_clippy.txt"]:
        content = (logs / name).read_text(encoding="utf-8-sig")
        assert "error:" not in content and "warning:" not in content, name
    methods = json.loads((ROOT / "docs/dggal-method-map.json").read_text(encoding="utf-8"))
    inventory = json.loads((HERE / "reference_inventory.json").read_text(encoding="utf-8"))
    assert len(methods["methods"]) == 58
    assert {m["dggal"] for m in methods["methods"]} == set(inventory["method_names"])
    assert inventory["revision"] == methods["referenceRevision"]
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    assert summary["all_passed"] and len(summary["configurations"]) == 8
    assert summary["complete_audit_cells"] == "7874"
    guards = json.loads((HERE / "historical_guards.json").read_text(encoding="utf-8"))
    assert guards["all_passed"]
    for name, digest in guards["unchanged_sha256"].items():
        assert sha(ROOT / name) == digest
    probe = (HERE / "review-probe/geometry_output.txt").read_text(encoding="utf-8-sig")
    assert "ordinal+topology 182 samples" in probe and "extent 1504 samples" in probe
    ordering = (HERE / "review-probe/validation_order_output.txt").read_text(encoding="utf-8-sig")
    assert "selected-input pregeometry checks PASS" in ordering

    files = [ROOT / p for p in ["Cargo.toml", "Cargo.lock", "README.md", ".gitignore"]]
    for name in ["src", "tests", "examples", "docs", "scripts", "experiments/native-capabilities-v0.3", "experiments/dggal-parity-v0.4"]:
        files += [p for p in (ROOT / name).rglob("*") if p.is_file()
                  and not {"target", "__pycache__"}.intersection(p.relative_to(ROOT).parts)
                  and p.suffix != ".pyc" and p != HERE / "source_manifest.json"]
    files = sorted(set(files), key=lambda p: p.relative_to(ROOT).as_posix())
    manifest = {
        "version": version, "scope": "native source, method comparison and capability evidence; historical report assets separate",
        "toolchain": {"rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
                      "cargo": subprocess.check_output(["cargo", "--version"], text=True).strip(),
                      "python": platform.python_version(), "platform": platform.platform()},
        "verification": {"routine_passed": 150, "doctests_passed": 1, "release_stress_passed": 1,
                         "method_mappings": 58, "reference_cli_workflows": 12,
                         "captured_configurations": 8, "complete_audit_cells": 7874,
                         "review_maximum_level_samples": 182, "review_extent_samples": 1504},
        "frozen_archives": frozen_status,
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in files},
    }
    manifest_path = HERE / "source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files.append(manifest_path)
    output = ROOT / "output/catalan_native_parity_v0.4.0.zip"
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(files):
            info = zipfile.ZipInfo("catalan-dggs/" + path.relative_to(ROOT).as_posix(), (2026, 10, 29, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == len(files)
        for path in files:
            data = archive.read("catalan-dggs/" + path.relative_to(ROOT).as_posix())
            assert hashlib.sha256(data).hexdigest() == sha(path), path
    for name, digest in FROZEN.items():
        path = ROOT / "output" / name
        if path.exists():
            assert sha(path) == digest, name
    digest = sha(output)
    output.with_suffix(".sha256.txt").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(output), "bytes": output.stat().st_size,
                      "files": len(files), "sha256": digest, "frozen_archives": frozen_status}, indent=2))


if __name__ == "__main__":
    main()
