"""Run every configured grid x resolution, then build results.json/.md.

    python compare_all.py S        # scale S (~7-8k cells, plus H3 r3 / rHEALPix L4)
    python compare_all.py L        # scale L (~2M cells)
    python compare_all.py report   # only rebuild results.json / results.md
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
DG = "1,2,4,8,16,32,64,128,256,512,1024"   # dggal 0.0.6 native refinement; stops at convergence
RHP = "1,2,4,8,16,32,64,128,256,512,1024,2048,4096"

S = [
    ["cpdg-a4", "4", "--residual", "--lattice", "2000000"],
    ["mbd-analytic16", "0", "--residual", "--lattice", "2000000"],
    ["mbd-paper4", "0", "--residual", "--lattice", "2000000"],
    ["h3", "2", "--residual", "--lattice", "2000000"],
    ["h3", "3", "--residual", "--lattice", "2000000"],
    ["isea3h", "6", "--refine", DG, "--residual", "--residual-r", "128", "--residual-check",
     "--lattice", "2000000"],
    ["ivea3h", "6", "--refine", DG, "--residual", "--residual-r", "128", "--residual-check",
     "--lattice", "2000000"],
    ["rhealpix", "3", "--refine", RHP, "--residual", "--residual-r", "128", "--residual-check",
     "--lattice", "2000000"],
    ["rhealpix", "4", "--refine", RHP, "--residual", "--residual-r", "128", "--residual-check",
     "--lattice", "2000000"],
]
L = [
    ["cpdg-a4", "8", "--residual"],
    ["h3", "5", "--residual"],
    ["isea3h", "11", "--refine", "4,8,16,32,64,128,256,512,1024", "--residual", "--residual-r", "32"],
    ["ivea3h", "11", "--refine", "4,8,16,32,64,128,256,512,1024", "--residual", "--residual-r", "32"],
    # rHEALPix L6: per-point Python calls of DGGAL's inverse cost ~2 us; r capped at 128 for runtime
    ["rhealpix", "6", "--refine", "16,32,64,128", "--residual", "--residual-r", "32"],
]

if __name__ == "__main__":
    which = sys.argv[1]
    only = set(sys.argv[2:])
    jobs = {"S": S, "L": L}.get(which, [])
    for job in jobs:
        if only and f"{job[0]}-{job[1]}" not in only:
            continue
        subprocess.run([PY, "-u", str(HERE / "compare_run.py"), *job, "--scale", which,
                        "--workers", "12" if which == "L" else "6", "--target-verts", "1000000"], check=True)
    subprocess.run([PY, str(HERE / "compare_report.py")], check=True)
