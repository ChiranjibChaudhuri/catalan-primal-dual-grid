"""Record actual optional-kernel test executions and exact validated sources."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['CPU','CUDA'],required=True)
    args=parser.parse_args()
    os.environ['OPTIONAL_TEST_DEVICE']=args.device
    sys.path[:0]=[str(ROOT/'gpu'),str(ROOT/'gpu/tests')]
    import test_edge_messages,test_soft_assignment
    modules=[test_edge_messages,test_soft_assignment]
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules)
    stream=io.StringIO();start=time.perf_counter()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    sources=['gpu/catalan_dggs_gpu/edge_messages.py','gpu/catalan_dggs_gpu/soft_assignment.py',
        'gpu/tests/test_edge_messages.py','gpu/tests/test_soft_assignment.py','experiments/gpu-matched-v1/validate_optionals.py']
    from tinygrad import Device
    record=dict(utc=datetime.now(timezone.utc).isoformat(),device=args.device,python=sys.version,platform=platform.platform(),
        tinygrad=importlib.metadata.version('tinygrad'),renderer=str(Device[args.device].renderer.target),
        tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        passed=result.wasSuccessful(),elapsed_seconds=time.perf_counter()-start,
        scope='Shared nonlinear scalar edge messages and fixed-candidate spherical assignment/scatter; no candidate discovery or geospatial accuracy claim',
        sources_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
    (HERE/f'optional-{args.device.lower()}-tests.txt').write_text(stream.getvalue())
    (HERE/f'optional-{args.device.lower()}-validation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(stream.getvalue());print(json.dumps(record,indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':sys.exit(main())
