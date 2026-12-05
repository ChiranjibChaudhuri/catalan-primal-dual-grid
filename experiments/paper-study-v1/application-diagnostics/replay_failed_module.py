"""Load and execute the exact archived PTX in a fresh CUDA context."""
import ctypes
import hashlib
import json
from pathlib import Path
import struct
from tinygrad.runtime.autogen import cuda

ROOT = Path(__file__).resolve().parent
PTX = ROOT/'memory-failure-module.ptx'
lib = PTX.read_bytes()
def check(status):
    if status:
        raise RuntimeError(f'CUDA status {status}')
check(cuda.cuInit(0))
device = cuda.CUdevice()
check(cuda.cuDeviceGet(ctypes.byref(device), 0))
context = cuda.CUcontext()
check(cuda.cuCtxCreate_v2(ctypes.byref(context), 0, device))
free, total = ctypes.c_size_t(), ctypes.c_size_t()
check(cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)))
error = ctypes.create_string_buffer(16384)
info = ctypes.create_string_buffer(16384)
options = (cuda.CUjit_option*5)(cuda.CU_JIT_ERROR_LOG_BUFFER, cuda.CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
    cuda.CU_JIT_INFO_LOG_BUFFER, cuda.CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, cuda.CU_JIT_LOG_VERBOSE)
values = (ctypes.c_void_p*5)(ctypes.cast(error, ctypes.c_void_p), ctypes.c_void_p(len(error)),
    ctypes.cast(info, ctypes.c_void_p), ctypes.c_void_p(len(info)), ctypes.c_void_p(1))
module = cuda.CUmodule()
status = cuda.cuModuleLoadDataEx(ctypes.byref(module), lib, 5, options, values)
evidence = dict(sha256=hashlib.sha256(lib).hexdigest(), bytes=len(lib), load_status=int(status),
    free_device_bytes=free.value, total_device_bytes=total.value,
    jit_error_log=error.value.decode(errors='replace'), jit_info_log=info.value.decode(errors='replace'))
if status == 0:
    function = cuda.CUfunction()
    check(cuda.cuModuleGetFunction(ctypes.byref(function), module, b'r_8'))
    output, source = cuda.CUdeviceptr(), cuda.CUdeviceptr()
    check(cuda.cuMemAlloc_v2(ctypes.byref(output), 4))
    check(cuda.cuMemAlloc_v2(ctypes.byref(source), 32))
    host_source = (ctypes.c_float*8)(*range(8))
    check(cuda.cuMemcpyHtoD_v2(source, ctypes.addressof(host_source), 32))
    arguments = (ctypes.c_void_p*2)(ctypes.cast(ctypes.byref(output), ctypes.c_void_p),
                                    ctypes.cast(ctypes.byref(source), ctypes.c_void_p))
    check(cuda.cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, None, arguments, None))
    check(cuda.cuCtxSynchronize())
    actual = ctypes.c_float()
    check(cuda.cuMemcpyDtoH_v2(ctypes.addressof(actual), output, 4))
    constant = struct.unpack('!f', bytes.fromhex('3CAD5BB6'))[0]
    expected = ctypes.c_float(sum(range(8))*constant).value
    evidence.update(actual=actual.value, expected=expected, exact_result=actual.value == expected)
    check(cuda.cuMemFree_v2(output))
    check(cuda.cuMemFree_v2(source))
    check(cuda.cuModuleUnload(module))
check(cuda.cuCtxDestroy_v2(context))
(ROOT/'fresh-context-replay.json').write_text(json.dumps(evidence, indent=2)+'\n')
print(json.dumps(evidence, indent=2))
assert status == 0 and evidence['exact_result']
