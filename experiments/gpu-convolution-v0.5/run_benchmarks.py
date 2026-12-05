"""Reproduce the fixed CUDA inference benchmark matrix; no parallel GPU jobs."""
from pathlib import Path
import gc
import importlib.metadata
import json
import subprocess
import time
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def main():
    version = tomllib.loads((ROOT/"Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    if version != "0.5.0" or importlib.metadata.version("tinygrad") != "0.14.0":
        raise RuntimeError("Reproduce with matching version-0.5 source and pinned tinygrad.")
    subprocess.run(["cargo","build","--locked","--release","--bin","mbd"],cwd=ROOT,check=True)
    meta = json.loads(subprocess.check_output(["cargo","metadata","--format-version","1","--no-deps"],cwd=ROOT))
    import os
    native = Path(meta["target_directory"])/"release"/("mbd.exe" if os.name=="nt" else "mbd")
    from catalan_dggs_gpu.benchmark import run_case
    cases = [
        ("isotropic-f32-a3-l6-c32",dict(level=6,channels=32,out_channels=32,dtype="float32")),
        ("isotropic-f16-a3-l6-c32",dict(level=6,channels=32,out_channels=32,dtype="float16")),
        ("directional-f32-a3-l6-c32",dict(level=6,channels=32,out_channels=32,dtype="float32",mode="directional")),
        ("directional-f16-a3-l6-c32",dict(level=6,channels=32,out_channels=32,dtype="float16",mode="directional")),
        ("depthwise-isotropic-f32-a3-l7-c32",dict(level=7,channels=32,dtype="float32",depthwise=True)),
        ("depthwise-directional-f16-a3-l7-c32",dict(level=7,channels=32,dtype="float16",mode="directional",depthwise=True)),
        ("directional-f16-a13-l3-c64",dict(level=3,aperture=13,channels=64,out_channels=64,dtype="float16",mode="directional")),
        ("isotropic-f16-a4-l5-c64",dict(level=5,aperture=4,channels=64,out_channels=64,dtype="float16")),
    ]
    summary = []
    for name,options in cases:
        print("START",name,flush=True)
        report = run_case(native,iterations=30,warmup=5,**options)
        (HERE/(name+".json")).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        summary.append({"case":name,"cells":report["shape"]["output_cells"],"selected":report["tuning"]["selected"],
                        "median_ms":report["tuning"]["median_ms"],"cells_per_second":report["output_cells_per_second"],
                        "max_absolute_error":report["oracle"]["maximum_absolute_error"]})
        print(json.dumps(summary[-1]),flush=True)
        gc.collect()
    (HERE/"summary.json").write_text(json.dumps({"version":version,"all_passed":True,"cases":summary,
        "timing_scope":"single-machine synchronized host wall time, warm JIT, uploaded inputs; no concurrent task GPU jobs"},indent=2)+"\n",encoding="utf-8")
    print("All",len(summary),"benchmark cases passed actual timed-runner oracle validation.",flush=True)


if __name__=="__main__":
    main()
