"""Ensure current-source runners cannot overwrite frozen version-0.3 records."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def main():
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    if version != "0.4.0":
        raise RuntimeError("Use the version-0.4 source bundle for this check.")
    paths = [ROOT / "experiments/native-capabilities-v0.3" / name for name in ["snapshot.json", "source_manifest.json"]]
    before = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    commands = [["cargo", "run", "--locked", "--quiet", "--example", "capability_snapshot"],
                [sys.executable, "experiments/native-capabilities-v0.3/package_capabilities.py"]]
    checks = []
    for command in commands:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        assert result.returncode != 0 and "v0.3" in result.stderr, result
        checks.append({"command": command, "exit_status": result.returncode, "rejected": True})
    after = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert before == after
    report = {"all_passed": True, "checks": checks, "unchanged_sha256": after}
    (HERE / "historical_guards.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Both historical runners rejected version 0.4; frozen records remained unchanged.")


if __name__ == "__main__":
    main()
