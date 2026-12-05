"""Diagnose each unique frozen failed operator once, retaining every log."""
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
summary=json.loads((HERE/'summary.json').read_text())
keys=sorted({(r['case'],r['op'],r['channels'],r['engine']) for r in summary['failed_records']})
folder=HERE/'diagnostics';folder.mkdir(exist_ok=True)
environment=os.environ.copy();environment.update(PARALLEL='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
records=[]
for case,op,channels,engine in keys:
    key=f'{case}-{op}-c{channels}-{engine}'
    command=[sys.executable,str(HERE/'diagnose_gradients.py'),'--exclusive-gpu-window','--case',case,'--op',op,'--channels',str(channels),'--engine',engine]
    with (folder/(key+'.log')).open('w') as stream:
        try:code=subprocess.run(command,env=environment,stdout=stream,stderr=subprocess.STDOUT,timeout=600).returncode
        except subprocess.TimeoutExpired:code='timeout600'
    records.append(dict(case=case,op=op,channels=channels,engine=engine,returncode=code))
    print(json.dumps(records[-1]),flush=True)
(folder/'runs.json').write_text(json.dumps(records,indent=2)+'\n')
sys.exit(0 if all(r['returncode']==0 for r in records) else 1)
