"""Sequential fresh-process benchmark sessions; use only in an exclusive window."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exclusive-gpu-window',action='store_true',required=True)
    parser.add_argument('--sessions',type=int,nargs='+',default=[1,2])
    parser.add_argument('--cases',nargs='+',default=['whole-l2','whole-l3','whole-l4','patch128-l4'])
    parser.add_argument('--ops',nargs='+',default=['mean','neighbor','composition','laplacian','laplacian64'])
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    results=HERE/'results';results.mkdir(exist_ok=True)
    for session in args.sessions:
        engines=['tinygrad','torch'] if session%2 else ['torch','tinygrad']
        for case in args.cases:
            for engine in engines:
                key=f'{case}-{engine}-s{session}'
                expected=[(op,c) for c in ([16,64] if case in ('whole-l3','patch128-l4') else [16]) for op in args.ops
                    if (HERE/'cases'/case/f'{op}-c{c}.npz').exists()]
                if args.resume and all((results/f'{case}-{op}-c{c}-{engine}-s{session}.json').exists() for op,c in expected):continue
                command=[sys.executable,str(HERE/'benchmark.py'),'batch','--exclusive-gpu-window','--engine',engine,
                    '--case',case,'--session',str(session),'--ops',*args.ops]
                start=time.time()
                with (results/(key+'.log')).open('w',encoding='utf8') as stream:
                    try:
                        run=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
                        status=run.returncode
                    except subprocess.TimeoutExpired:status='timeout-1800s'
                for op,c in expected:
                    record=results/f'{case}-{op}-c{c}-{engine}-s{session}.json'
                    if not record.exists():
                        record.write_text(json.dumps(dict(passed=False,case=case,op=op,channels=c,
                            engine=engine,session=session,failure=f'grouped process status {status}',elapsed_seconds=time.time()-start),indent=2)+'\n')
                print(json.dumps(dict(key=key,status=status,seconds=time.time()-start)),flush=True)


if __name__=='__main__':main()
