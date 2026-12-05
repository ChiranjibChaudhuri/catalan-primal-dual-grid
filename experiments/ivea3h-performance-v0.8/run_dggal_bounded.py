"""Run the supplemental bounded BFS; kill its process tree on timeout."""
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
INTERPRETER = Path("C:/Users/Chiranjib Chaudhuri/Documents/Chiranjib/TerraCube_DGGS/ivea3h_venv/Scripts/python.exe")
start = time.perf_counter_ns()
with (HERE / "raw/dggal-supplement.jsonl").open("w", encoding="utf-8") as out, (HERE / "raw/dggal-supplement.stderr").open("w", encoding="utf-8") as err:
    process = subprocess.Popen([str(INTERPRETER), str(HERE / "dggal_benchmark.py"), "supplement"], stdout=out, stderr=err)
    try:
        code = process.wait(timeout=30)
        status = "ok" if code == 0 else "error"
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
        code = process.wait(timeout=10)
        status = "timeout"
(HERE / "raw/dggal-supplement-exit.json").write_text(json.dumps(dict(status=status, returncode=code, elapsed_ns=time.perf_counter_ns()-start, timeout_seconds=30), indent=2), encoding="utf-8")
if status != "ok":
    raise SystemExit(1)
