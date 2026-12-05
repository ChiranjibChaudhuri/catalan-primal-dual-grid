"""Run the standalone crate's validation, preserving logs and return codes."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "validation"
COMMANDS = [
    ["rustc", "--version"],
    ["cargo", "--version"],
    ["cargo", "fmt", "--check"],
    ["cargo", "clippy", "--locked", "--all-targets", "--", "-D", "warnings"],
    ["cargo", "test", "--locked", "--all-targets"],
    ["cargo", "test", "--locked", "--doc"],
    ["cargo", "test", "--locked", "--release", "--all-targets", "--", "--include-ignored"],
    ["cargo", "run", "--locked", "--release", "--example", "inspect"],
]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    root_str = str(ROOT)
    root_posix = ROOT.as_posix()
    with (OUT / "checks.txt").open("w", encoding="utf-8", newline="\n") as log:
        for command in COMMANDS:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180)
            label = " ".join(command)
            output = (result.stdout + result.stderr).replace("\r\n", "\n")
            output = output.replace(root_str, "<REPO_ROOT>").replace(root_posix, "<REPO_ROOT>")
            log.write(f"> {label}\n{output}\nexit={result.returncode}\n\n")
            checks.append({"command": command, "exit_code": result.returncode})
            print(f"{'PASS' if result.returncode == 0 else 'FAIL'}: {label}", flush=True)
            if result.returncode:
                break
    with (OUT / "checks.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(checks, indent=2) + "\n")
    return 0 if len(checks) == len(COMMANDS) and all(c["exit_code"] == 0 for c in checks) else 1

if __name__ == "__main__":
    sys.exit(main())
