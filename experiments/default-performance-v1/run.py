"""Prospective-protocol build/check/measurement driver; never overwrites raw evidence."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
# Interpreter of a separate environment with dggal 0.0.6 installed (set DGGAL_PYTHON).
DGGAL=Path(os.environ.get("DGGAL_PYTHON",sys.executable))
TARGET=ROOT/"target/default-perf-check"

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def manifest():
    paths=sorted((ROOT/"src").rglob("*.rs"))+[ROOT/"Cargo.toml",ROOT/"Cargo.lock",HERE/"default-configuration.json"]
    paths+=sorted(p for p in HERE.rglob("*") if p.is_file() and "raw" not in p.parts and "__pycache__" not in p.parts and p.suffix in {".rs",".py",".toml",".md"})
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}
def cmd(command): return subprocess.check_output(command,cwd=ROOT,text=True).strip()
def save(path,value):
    with path.open("x",encoding="utf-8") as f: json.dump(value,f,indent=2)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["build","check","measure"])
    parser.add_argument("label")
    parser.add_argument("--quiet-grant")
    parser.add_argument("--binary-label")
    parser.add_argument("--native-whole-only",action="store_true")
    args=parser.parse_args()
    raw=HERE/"raw"
    env=os.environ.copy()
    env["CARGO_TARGET_DIR"]=str(TARGET)
    binary=TARGET/f"{args.binary_label or args.label}.exe"
    if args.action=="build":
        before=manifest()
        result=subprocess.run(["cargo","build","--release","--manifest-path",str(HERE/"native-runner/Cargo.toml")],cwd=ROOT,env=env,capture_output=True,text=True)
        with (raw/f"build-{args.label}.log").open("x",encoding="utf-8") as f:f.write(result.stdout+result.stderr)
        after=manifest()
        save(raw/f"build-{args.label}.json",dict(source_before=before,source_after=after,unchanged=before==after,returncode=result.returncode))
        result.check_returncode()
        if before!=after: raise RuntimeError("Sources changed during compilation")
        shutil.copyfile(TARGET/"release/default-performance-runner.exe",binary)
        save(raw/f"binary-{args.label}.json",dict(sha256=sha(binary),sources=after))
        return
    if not binary.exists(): raise RuntimeError("Build the labeled binary first")
    if args.action=="measure" and not args.quiet_grant: raise RuntimeError("ROOT quiet-window grant required")
    before=manifest()
    save(raw/f"provenance-{args.action}-{args.label}.json",dict(platform=platform.platform(),python=sys.version,cpu=platform.processor(),
       rustc=cmd(["rustc","--version","--verbose"]),git_head=cmd(["git","rev-parse","HEAD"]),git_status=cmd(["git","status","--short"]),
       sources=before,binary_label=args.binary_label or args.label,binary_sha256=sha(binary),quiet_grant=args.quiet_grant,protocol_sha256=sha(HERE/"PROTOCOL.md")))
    jobs=[]
    modes=["correctness"] if args.action=="check" else ["whole"]
    for aperture in [4,3]:
        for mode in modes: jobs.append((f"native-a{aperture}-{mode}",[str(binary),mode],aperture,120))
    if args.action=="check":
        jobs.extend((f"native-{name}",[str(binary),"check-fine-"+name],4,30) for name in ["ordinary","seam","ivea-pentagon","own-pentagon"])
        jobs.append(("dggal-correctness",[str(DGGAL),str(HERE/"dggal_benchmark.py"),"correctness"],4,120))
    else:
        jobs.append(("dggal-whole",[str(DGGAL),str(HERE/"dggal_benchmark.py"),"whole"],4,120))
        for name in ["ordinary","seam","ivea-pentagon","own-pentagon"]:
            jobs.append(("native-"+name,[str(binary),"fine-"+name],4,30))
            jobs.append(("dggal-"+name,[str(DGGAL),str(HERE/"dggal_benchmark.py"),"fine-"+name],4,30))
        jobs.append(("native-profile",[str(binary),"profile"],4,30))
    if args.native_whole_only: jobs=jobs[:2]
    failed=[]
    for name,command,aperture,timeout in jobs:
        print(name,flush=True)
        env["MBD_BENCH_APERTURE"]=str(aperture)
        with (raw/f"{args.action}-{args.label}-{name}.jsonl").open("x",encoding="utf-8") as out,(raw/f"{args.action}-{args.label}-{name}.stderr").open("x",encoding="utf-8") as err:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err)
            try: code=process.wait(timeout=timeout);status="ok" if code==0 else "error"
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill","/PID",str(process.pid),"/T","/F"],capture_output=True,check=False)
                code=process.wait(timeout=10);status="timeout"
        save(raw/f"{args.action}-{args.label}-{name}-exit.json",dict(status=status,returncode=code,timeout_seconds=timeout))
        if status!="ok":failed.append(name)
    save(raw/f"final-{args.action}-{args.label}.json",dict(sources=manifest(),failed=failed))
    if failed: print("Failed cases retained:",failed)
if __name__=="__main__":main()
