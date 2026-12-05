"""Archive this stage's already executed root verification logs and source state.

This does not execute tests or turn arbitrary logs into proof of execution.
It checks the expected explicit success records, retains integration/RED logs,
and records final source-at-capture hashes separately from historical benchmark
source hashes. Run from this repository after the commands in README.md.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess


def main():
    repo=Path(__file__).resolve().parents[2]
    destination=Path(__file__).resolve().parent/'verification'
    destination.mkdir(parents=True,exist_ok=True)
    logs={
        'native-all-features.txt':'provider-native-final.txt',
        'clippy-all-features.txt':'provider-clippy-final.txt',
        'format.txt':'provider-format-final.txt',
        'release-stress.txt':'provider-stress-final.txt',
        'cuda-suite.txt':'provider-gpu-final.txt',
        'gpu-integration-red.txt':'provider-gpu-integration-red.txt',
        'provider-review-red.txt':'provider-review-red.txt',
        'provider-review-green.txt':'provider-review-green.txt',
        'convolution-fixture-green.txt':'provider-convolution-fixture-green.txt',
        'identity-replay.txt':'provider-identity-final.txt',
    }
    captured={name:(repo/'target'/source).read_bytes() for name,source in logs.items()}
    def decoded(name):
        data=captured[name]
        return data.decode('utf-16' if data.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf8',errors='replace')
    native=decoded('native-all-features.txt')
    counts=[tuple(map(int,row)) for row in re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored',native)]
    if not counts or sum(row[1] for row in counts) or 'test result: FAILED' in native:raise RuntimeError('native success not established')
    cuda=decoded('cuda-suite.txt')
    match=re.search(r'Ran (\d+) tests in [\d.]+s\s+OK\s*$',cuda)
    if match is None:raise RuntimeError('full CUDA success not established')
    lint=decoded('clippy-all-features.txt')
    stress=decoded('release-stress.txt')
    if 'Finished' not in lint or 'error:' in lint or captured['format.txt'].strip():raise RuntimeError('lint/format success not established')
    if '1 passed; 0 failed; 0 ignored' not in stress:raise RuntimeError('explicit stress success not established')
    for name,data in captured.items():(destination/name).write_bytes(data)
    sources=[]
    for directory,pattern in [('src','*.rs'),('tests','*.rs'),('tests/fixtures','*.json'),
                              ('gpu/catalan_dggs_gpu','*.py'),('gpu/tests','*.py'),('gpu/examples','*.py')]:
        sources.extend((repo/directory).rglob(pattern))
    record=dict(utc=datetime.now(timezone.utc).isoformat(),host=platform.platform(),
        baseCommit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        nativePassed=sum(row[0] for row in counts),nativeIgnored=sum(row[2] for row in counts),
        explicitReleaseStressPassed=1,pythonSuitePassed=int(match.group(1)),
        deviceEnvironment=dict(MODEL_TEST_DEVICE='CUDA',PROVIDER_TEST_DEVICE='CUDA',FV_TEST_DEVICE='CUDA'),
        scope='Native Windows plus actual CUDA/CPU checks and separate native/WASM snapshot replay; no Linux execution, training or throughput claim.',
        sourceSha256AtCapture={p.relative_to(repo).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(sources))},
        logSha256={name:hashlib.sha256(data).hexdigest() for name,data in captured.items()})
    (destination/'verification.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print(json.dumps({key:record[key] for key in ('nativePassed','nativeIgnored','explicitReleaseStressPassed','pythonSuitePassed')}))


if __name__=='__main__':main()
