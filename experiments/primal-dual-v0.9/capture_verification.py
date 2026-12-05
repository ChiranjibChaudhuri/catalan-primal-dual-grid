"""Archive already executed checks; run the commands in verification/README.md first.

Source hashes identify the final capture state. The complete CUDA suite started
before review strengthened the primal provider test's finite/zero-gradient
assertions; that four-test module is also rerun against its final source and
captured separately. No result is inferred from an unexecuted command.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess


def main():
    here=Path(__file__).resolve().parent;repo=here.parents[1]
    destination=here/'verification';destination.mkdir(parents=True,exist_ok=True)
    names={'native-all-features.txt':'primal-native-final.txt',
           'clippy-all-features.txt':'primal-clippy-final.txt',
           'format.txt':'primal-format-final.txt',
           'release-build.txt':'primal-release-build.txt',
           'release-smoke.txt':'primal-release-smoke.txt',
           'cuda-suite.txt':'primal-gpu-final.txt',
           'cuda-primal-review-check.txt':'primal-gpu-review-final.txt',
           'independent-reference.txt':'primal-independent-final.txt',
           'core-feature-red.txt':'primal-core-red.txt',
           'deep-seams.txt':'primal-seams.txt'}
    logs={name:(repo/'target'/source).read_bytes() for name,source in names.items()}
    def decoded(name):
        data=logs[name]
        return data.decode('utf-16' if data.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf8',errors='replace')
    native=decoded('native-all-features.txt')
    counts=[tuple(map(int,row)) for row in re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored',native)]
    if not counts or any(row[1] for row in counts) or 'test result: FAILED' in native:raise RuntimeError('native suite did not pass')
    tests={}
    for name in ('cuda-suite.txt','cuda-primal-review-check.txt'):
        found=re.search(r'Ran (\d+) tests in [\d.]+s\s+OK\s*$',decoded(name))
        if found is None:raise RuntimeError(f'{name} did not pass')
        tests[name]=int(found.group(1))
    if logs['format.txt'].strip():raise RuntimeError('format check not clean')
    for name in ('clippy-all-features.txt','release-build.txt'):
        if 'Finished' not in decoded(name) or 'error:' in decoded(name):raise RuntimeError(f'{name} did not pass')
    smoke=json.loads(decoded('release-smoke.txt').strip())
    if not smoke['releaseLegacyGoldenPreserved'] or smoke['level0Cells']!=32:raise RuntimeError('release identity/default smoke failed')
    runtime=json.loads(subprocess.check_output([str(repo/'target/tinygrad-venv/Scripts/python.exe'),'-c',
        'import json,sys,numpy;from importlib.metadata import version;from tinygrad import Device;print(json.dumps(dict(python=sys.version,numpy=numpy.__version__,tinygrad=version("tinygrad"),rendererTarget=str(Device["CUDA"].renderer.target))))'],cwd=repo,text=True))
    sources=[]
    for folder,glob in [('src','*.rs'),('tests','*.rs'),('tests/fixtures','*.json'),
                        ('gpu/catalan_dggs_gpu','*.py'),('gpu/tests','*.py')]:
        sources.extend((repo/folder).rglob(glob))
    record=dict(utc=datetime.now(timezone.utc).isoformat(),host=platform.platform(),
        baseCommit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        nativePassed=sum(row[0] for row in counts),nativeIgnored=sum(row[2] for row in counts),
        pythonSuitePassed=tests['cuda-suite.txt'],strengthenedPrimalCudaPassed=tests['cuda-primal-review-check.txt'],
        cudaEnvironment=dict(MODEL_TEST_DEVICE='CUDA',PROVIDER_TEST_DEVICE='CUDA',FV_TEST_DEVICE='CUDA',PRIMAL_TEST_DEVICE='CUDA'),
        defaultConfiguration=smoke['defaultIdentity'],
        gpuRuntime=runtime,
        defaultSnapshotSha256=hashlib.sha256((here/'default-configuration.json').read_bytes()).hexdigest(),
        independentReferenceSha256=hashlib.sha256((here/'reference-results.json').read_bytes()).hexdigest(),
        sourceSha256AtCapture={p.relative_to(repo).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(sources))},
        logSha256={name:hashlib.sha256(data).hexdigest() for name,data in logs.items()},
        scope='Windows native/release plus actual CUDA and independent SciPy geometry; historical IDs preserved. No Linux or new-policy WASM execution, all-level Delaunay proof, monotone CV or optimality claim.')
    for name,data in logs.items():(destination/name).write_bytes(data)
    (destination/'verification.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print(json.dumps({key:record[key] for key in ('nativePassed','nativeIgnored','pythonSuitePassed','strengthenedPrimalCudaPassed','defaultConfiguration')}))


if __name__=='__main__':main()
