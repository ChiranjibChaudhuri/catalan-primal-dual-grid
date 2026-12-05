"""Synchronized tinygrad GPU benchmark; python -m catalan_dggs_gpu.benchmark."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from tinygrad import Device, Tensor
from tinygrad.helpers import Context
from . import Stencil, HexConv, HexDepthwiseConv, autotune
from .reference import reference_forward


def run_case(native, *, level=6, aperture=3, refinements=0, channels=32, out_channels=32,
             batch=1, dtype="float32", mode="isotropic", depthwise=False, device="CUDA",
             iterations=20, warmup=3, beam=0, seed=5):
    if type(batch) is not int or batch < 1 or type(beam) is not int or beam < 0:
        raise ValueError("batch must be positive and beam nonnegative")
    start = time.perf_counter()
    flags = ["--family","hex","--aperture",str(aperture),"--base","paper","--refinements",str(refinements),
             "--hex-geometry","intrinsic","--max-zones","1000000","--max-visits","7000000"]
    stencil = Stencil.from_native(native,level,grid_args=flags)
    topology_seconds = time.perf_counter()-start
    host = np.random.default_rng(seed).standard_normal((batch,stencil.input_count,channels)).astype(dtype)
    start = time.perf_counter()
    layer = (HexDepthwiseConv(stencil,channels,mode=mode,dtype=dtype,device=device,seed=seed) if depthwise else
             HexConv(stencil,channels,out_channels,mode=mode,dtype=dtype,device=device,seed=seed))
    x = Tensor(host,device=device).realize()
    Device[x.device].synchronize()
    upload_seconds = time.perf_counter()-start
    rows = np.unique(np.linspace(0,stencil.output_count-1,min(128,stencil.output_count),dtype=int))
    weight = layer.weight.numpy()
    bias = None if layer.bias is None else layer.bias.numpy()
    expected = reference_forward(stencil,host,weight,bias,mode=mode,depthwise=depthwise,output_rows=rows)
    start = time.perf_counter()
    errors = {}
    with Context(BEAM=beam):
        runner = autotune(layer,x,iterations=iterations,warmup=warmup)
        compile_tune_seconds = time.perf_counter()-start
        # Check the exact warmed/timed executions, outside timing and under
        # their original BEAM setup; a new first call would not certify replay.
        for strategy,candidate in runner.candidates.items():
            actual = candidate(x).numpy()[:,rows,:]
            np.testing.assert_allclose(actual,expected,atol=0.015 if dtype=="float16" else 2e-4,rtol=0.015 if dtype=="float16" else 2e-4)
            errors[strategy] = float(np.max(np.abs(actual-expected)))
    Device[x.device].synchronize()
    renderer = Device[x.device].renderer
    try:
        hardware = subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version,compute_cap","--format=csv,noheader"],text=True).strip()
    except (FileNotFoundError,subprocess.CalledProcessError):
        hardware = None
    return {"implementation":"catalan-dggs-gpu","version":"0.5.0",
        "tinygrad":importlib.metadata.version("tinygrad"),"numpy":np.__version__,"python":platform.python_version(),
        "platform":platform.platform(),"device":x.device,"renderer":type(renderer).__name__,
        "architecture":str(getattr(renderer,"arch","unknown")),"nvidia_smi":hardware,
        "grid":{"configuration":stencil.configuration,"level":stencil.level,"aperture":aperture,"paper_refinements":refinements},
        "shape":{"batch":batch,"input_cells":stencil.input_count,"output_cells":stencil.output_count,
                 "in_channels":channels,"out_channels":layer.out_channels},
        "mode":mode,"depthwise":depthwise,"dtype":dtype,"accumulation_output":"float32","beam":beam,"seed":seed,
        "setup":{"topology_seconds":topology_seconds,"layer_upload_seconds":upload_seconds,"compile_warmup_tuning_seconds":compile_tune_seconds},
        "timing_scope":"synchronized host wall time; uploaded inputs and warmed TinyJit; excludes topology/transfers/compilation",
        "tuning":runner.tuning,"output_cells_per_second":batch*stencil.output_count/(runner.tuning["median_ms"][runner.strategy]/1000),
        "oracle":{"sampled_output_rows":len(rows),"execution":"retained warmed timed candidate replay under original BEAM context",
                  "maximum_absolute_error":errors,"all_passed":True}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--level",type=int,default=6)
    p.add_argument("--aperture",type=int,default=3)
    p.add_argument("--refinements",type=int,default=0)
    p.add_argument("--channels",type=int,default=32)
    p.add_argument("--out-channels",type=int,default=32)
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--dtype",choices=["float32","float16"],default="float32")
    p.add_argument("--mode",choices=["isotropic","directional"],default="isotropic")
    p.add_argument("--depthwise",action="store_true")
    p.add_argument("--device",default="CUDA")
    p.add_argument("--iterations",type=int,default=20)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--beam",type=int,default=0)
    p.add_argument("--seed",type=int,default=5)
    p.add_argument("--output",type=Path)
    args = vars(p.parse_args())
    output = args.pop("output")
    report = run_case(**args)
    text = json.dumps(report,indent=2)+"\n"
    if output is None:
        print(text,end="")
    else:
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(text,encoding="utf-8")
        print(json.dumps({"output":str(output),"selected":report["tuning"]["selected"],"median_ms":report["tuning"]["median_ms"],"oracle":report["oracle"]},indent=2))


if __name__ == "__main__":
    main()
