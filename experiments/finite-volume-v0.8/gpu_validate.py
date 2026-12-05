"""Reproduce finite-volume tests on one explicitly selected CPU/CUDA device.

Run with the pinned tinygrad Python environment. No GPU benchmarking or training
is performed. Outputs are fresh verification records for the source hashes.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
import unittest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['CPU','CUDA'],required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    destination=args.output or Path(__file__).resolve().parent
    destination.mkdir(parents=True,exist_ok=True)
    os.environ['FV_TEST_DEVICE']=args.device
    sys.path[:0]=[str(root/'gpu'),str(root/'gpu/tests')]
    import test_finite_volume
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_finite_volume)
    stream=io.StringIO();started=time.perf_counter()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    elapsed=time.perf_counter()-started
    from tinygrad import Device
    from importlib.metadata import version
    backend=Device[args.device]
    source=['gpu/catalan_dggs_gpu/metric.py','gpu/catalan_dggs_gpu/physics.py',
            'gpu/catalan_dggs_gpu/operators.py','gpu/catalan_dggs_gpu/topology.py',
            'gpu/catalan_dggs_gpu/stencil.py','gpu/catalan_dggs_gpu/support.py',
            'gpu/tests/test_finite_volume.py','experiments/finite-volume-v0.8/gpu_validate.py',
            'src/native/finite_volume.rs','src/bin/mbd.rs']
    record=dict(utc=datetime.now(timezone.utc).isoformat(),host=platform.platform(),device=args.device,
                rendererTarget=str(backend.renderer.target),python=sys.version,tinygrad=version('tinygrad'),
                testsRun=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
                passed=result.wasSuccessful(),elapsedSeconds=elapsed,precisions=['float32','float64'],
                maxAbsoluteErrors=test_finite_volume.ERRORS,
                scope='Native low-level and patch finite-volume algebra, both VJPs, masks, units and changing JIT replay; no throughput, training or universal convergence claim.',
                sourceSha256={path:hashlib.sha256((root/path).read_bytes()).hexdigest() for path in source})
    prefix='gpu' if args.device=='CUDA' else 'gpu-cpu'
    (destination/(prefix+'-tests.txt')).write_text(stream.getvalue(),encoding='utf8')
    (destination/(prefix+'-validation.json')).write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print(stream.getvalue());print(json.dumps(record,indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':sys.exit(main())
