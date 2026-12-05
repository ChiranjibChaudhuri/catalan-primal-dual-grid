"""Reproduce host/WASM math drift and exact-bit snapshot replay without a GPU.

Requires Python, Cargo/Rust with wasm32-unknown-unknown installed, and Node.
Run from any directory; outputs default to target/research/native-identity-replay.
Pass --output to write a fresh evidence directory. No frozen archive is touched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from datetime import datetime, timezone


def main():
    source = Path(__file__).resolve().parent
    repo = source.parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=repo/'target/research/native-identity-replay')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    project = repo/'target/research/native-identity-replay-probe'
    (project/'src').mkdir(parents=True, exist_ok=True)
    manifest = '[package]\nname="native-portability-probe"\nversion="0.0.0"\nedition="2024"\n[lib]\ncrate-type=["cdylib","rlib"]\n[dependencies]\ncatalan-dggs={path='+json.dumps(repo.as_posix())+'}\nserde_json="=1.0.154"\n'
    (project/'Cargo.toml').write_text(manifest, encoding='utf8')
    shutil.copyfile(source/'probe.rs', project/'src/lib.rs')
    shutil.copyfile(source/'main.rs', project/'src/main.rs')
    for fixture in (repo/'tests/fixtures').glob('configuration-*.json'):
        shutil.copyfile(fixture,project/'src'/fixture.name)
    env = dict(os.environ, CARGO_TARGET_DIR=str(project/'target'))
    def run(command):
        return subprocess.run(command,cwd=project,env=env,check=True,capture_output=True,text=True)
    native = run(['cargo','run','--offline','--quiet'])
    (output/'native.json').write_text(native.stdout,encoding='utf8')
    run(['cargo','build','--offline','--lib','--target','wasm32-unknown-unknown'])
    result = run(['node',str(source/'compare.mjs'),str(project/'target/wasm32-unknown-unknown/debug/native_portability_probe.wasm'),str(output/'native.json'),str(output),str(repo/'tests/fixtures')])
    print(result.stdout)
    paths = ['Cargo.toml','Cargo.lock']
    paths += [p.relative_to(repo).as_posix() for p in (repo/'src').rglob('*.rs')]
    paths += [p.relative_to(repo).as_posix() for p in source.glob('*') if p.suffix in {'.rs','.mjs','.py'}]
    paths += [p.relative_to(repo).as_posix() for p in (repo/'tests/fixtures').glob('configuration-*.json')]
    metadata = {'utc':datetime.now(timezone.utc).isoformat(),'host':platform.platform(),'rustc':run(['rustc','-vV']).stdout,'node':run(['node','--version']).stdout.strip(),'repositoryHead':run(['git','rev-parse','HEAD']).stdout.strip(),'scope':f'Host {platform.system()} and Rust WASM replay; no other host execution or later metric bit-identity claim.','sourceSha256':{p:hashlib.sha256((repo/p).read_bytes()).hexdigest() for p in sorted(paths)}}
    (output/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
