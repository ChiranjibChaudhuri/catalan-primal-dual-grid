"""Confirm the pinned FP64 PTX reciprocal failure through the CUDA driver JIT.

Run with the existing tinygrad environment. Writes only small diagnostic PTX
and JSON evidence next to this script; does not alter any renderer or backend.
"""
import ctypes
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
from tinygrad import Device,dtypes
from tinygrad.renderer import ptx
from tinygrad.runtime.autogen import cuda
from tinygrad.runtime.ops_cuda import check
from tinygrad.uop.ops import Ops


def main():
    here=Path(__file__).resolve().parent
    root=here.parents[2]
    runtime=Device['CUDA']
    check(cuda.cuCtxSetCurrent(runtime.context))
    arch=runtime.renderer.target.arch
    results=[]
    for instruction in ('rcp.approx.f64','rcp.rn.f64','rcp.approx.ftz.f64'):
        source=f'.version 7.5\n.target {arch}\n.address_size 64\n.visible .entry primitive() {{\n .reg .f64 x;\n mov.f64 x, 0d4008000000000000;\n {instruction} x, x;\n ret;\n}}\n'.encode()
        artifact=instruction.replace('.','-')+'.ptx'
        (here/artifact).write_bytes(source)
        error=ctypes.create_string_buffer(8192)
        module=cuda.CUmodule()
        options=(cuda.CUjit_option*2)(cuda.CU_JIT_ERROR_LOG_BUFFER,cuda.CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES)
        values=(ctypes.c_void_p*2)(ctypes.cast(error,ctypes.c_void_p),ctypes.c_void_p(len(error)))
        status=cuda.cuModuleLoadDataEx(ctypes.byref(module),ctypes.c_char_p(source),2,options,values)
        results.append(dict(instruction=instruction,ptx=artifact,sha256=hashlib.sha256(source).hexdigest(),
                            driver_status=status,driver_error_log=error.value.decode()))
        if status==0: check(cuda.cuModuleUnload(module))
    hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader','--id=0'],text=True).strip()
    weighted=root/'gpu/catalan_dggs_gpu/weighted.py'
    report=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),scope='driver module JIT primitive probes only; no benchmark or renderer mutation',
        environment=dict(python=platform.python_version(),tinygrad=importlib.metadata.version('tinygrad'),numpy=importlib.metadata.version('numpy'),
                         renderer=type(runtime.renderer).__name__,architecture=arch,nvidia_smi=hardware),
        baseline_rendered_reciprocal=ptx.PTXRenderer.code_for_op[Ops.RECIPROCAL]('%d','%x',dtypes.float64,'f64'),
        sources=dict(probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     installed_ptx_renderer_sha256=hashlib.sha256(Path(ptx.__file__).read_bytes()).hexdigest(),
                     library_weighted_sha256=hashlib.sha256(weighted.read_bytes()).hexdigest()),results=results,
        chosen_library_instruction='rcp.rn.f64; correctly rounded FP64 without flush-to-zero or support downcast')
    (here/'driver-jit-results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    assert [row['driver_status'] for row in results]==[218,0,0]
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
