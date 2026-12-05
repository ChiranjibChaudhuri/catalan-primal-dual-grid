"""Full GPU project gate, isolating runtime ownership in fresh module processes.

In particular, the PyTorch bridge's single-owner runtime must not share a
process with unrelated main-thread tinygrad programs. No timings are reported
as performance measurements here; elapsed times are test-run metadata only.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exclusive-gpu-window',action='store_true',required=True)
    args=parser.parse_args()
    environment=os.environ.copy()
    environment.update(PYTHONPATH=str(ROOT/'gpu'),MODEL_TEST_DEVICE='CUDA',FV_TEST_DEVICE='CUDA',
        PROVIDER_TEST_DEVICE='CUDA',PRIMAL_TEST_DEVICE='CUDA',OPTIONAL_TEST_DEVICE='CUDA',BRIDGE_TEST_DEVICE='cuda',PARALLEL='0',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    folder=HERE/'regression';folder.mkdir(exist_ok=True)
    records=[]
    for module in sorted((ROOT/'gpu/tests').glob('test_*.py')):
        command=[sys.executable,'-m','pytest',str(module),'-q']
        start=time.perf_counter()
        with (folder/(module.stem+'.log')).open('w',encoding='utf8') as stream:
            try:
                completed=subprocess.run(command,env=environment,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=600)
                code=completed.returncode
            except subprocess.TimeoutExpired:code='timeout-600s'
        output=(folder/(module.stem+'.log')).read_text(encoding='utf8',errors='replace')
        counts={name:int(value) for value,name in re.findall(r'(\d+) (passed|failed|skipped|error)',output)}
        record=dict(module=module.name,command=command,returncode=code,tests_run=sum(counts.values()),counts=counts,
            elapsed_seconds=time.perf_counter()-start,passed=code==0)
        records.append(record);print(json.dumps(record),flush=True)
    summary=dict(utc=datetime.now(timezone.utc).isoformat(),passed=all(r['passed'] for r in records),
        modules=records,tests_run=sum(r['tests_run'] or 0 for r in records),
        execution='One fresh process per test module, CUDA device envs, PARALLEL=0, one numerical-library thread',
        reason='Bridge runtime ownership is intentionally isolated from unrelated main-thread tinygrad programs')
    (folder/'validation.json').write_text(json.dumps(summary,indent=2)+'\n')
    return 0 if summary['passed'] else 1


if __name__=='__main__':sys.exit(main())
