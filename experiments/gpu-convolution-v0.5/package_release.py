"""Verify and package version-0.5 native/Python source and GPU evidence."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import tomllib
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
FROZEN={
    "catalan_hex_research_v0.2.0.zip":"06fb2dd0f1a3d5540fc879ac9821b1a113daf7b58abb45cfb55c5afc6c218f6f",
    "catalan_native_capabilities_v0.3.0.zip":"cf1b20d5096fe66c5837fba80a73c7103560fe3628daf023df3e814ffcd435b6",
    "catalan_native_parity_v0.4.0.zip":"3a82aed154b4903d19f5a16ea620be04500eaf577603c77fb1822758651af1da",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def totals(path):
    content=path.read_text(encoding="utf-8-sig")
    assert "test result: FAILED" not in content,path
    rows=re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;",content)
    assert rows,path
    return [sum(int(row[i]) for row in rows) for i in range(3)]


def main():
    version=tomllib.loads((ROOT/"Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    if version!="0.5.0":
        raise RuntimeError("Use the version-0.5 source bundle to reproduce these records.")
    assert importlib.metadata.version("tinygrad")=="0.14.0"
    assert importlib.metadata.version("numpy")=="2.2.6"
    frozen={}
    for name,digest in FROZEN.items():
        path=ROOT/"output"/name
        if path.exists():
            assert sha(path)==digest,name
        frozen[name]={"sha256":digest,"present_and_verified":path.exists()}
    logs=ROOT/"docs/validation"
    assert totals(logs/"native_0_5_rust_tests.txt")==[155,0,1]
    assert totals(logs/"native_0_5_doctests.txt")==[1,0,0]
    assert totals(logs/"native_0_5_stress.txt")==[1,0,0]
    python_log=(logs/"native_0_5_python_tests.txt").read_text(encoding="utf-8-sig")
    assert "Ran 22 tests" in python_log and python_log.rstrip().endswith("OK")
    for name in ["native_0_5_fmt.txt","native_0_5_clippy.txt"]:
        content=(logs/name).read_text(encoding="utf-8-sig")
        assert "error:" not in content and "warning:" not in content,name
    summary=load(HERE/"summary.json")
    assert summary["all_passed"] and len(summary["cases"])==8
    for case in summary["cases"]:
        record=load(HERE/(case["case"]+".json"))
        assert record["device"].startswith("CUDA") and record["tinygrad"]=="0.14.0"
        assert record["oracle"]["all_passed"] and "retained warmed timed" in record["oracle"]["execution"]
        assert record["tuning"]["iterations"]==30 and record["tuning"]["warmup"]==5
        assert record["tuning"]["median_ms"]==case["median_ms"]
    assert load(HERE/"training-example.json")["all_passed"]
    backward=load(HERE/"backward-check.json")
    assert backward["all_passed"] and backward["cells"]==21872 and "separate GPU outputs" in backward["scope"]
    assert load(HERE/"fixtures/summary.json")["all_passed"]

    files=[ROOT/p for p in ["Cargo.toml","Cargo.lock","README.md",".gitignore"]]
    roots=["src","tests","examples","docs","scripts","gpu","experiments/native-capabilities-v0.3",
           "experiments/dggal-parity-v0.4","experiments/gpu-convolution-v0.5"]
    for name in roots:
        for path in (ROOT/name).rglob("*"):
            parts=path.relative_to(ROOT).parts
            if path.is_file() and not {"target","__pycache__","build","dist"}.intersection(parts) \
               and not any(p.endswith(".egg-info") for p in parts) and path.suffix!=".pyc" \
               and path!=HERE/"source_manifest.json":
                files.append(path)
    files=sorted(set(files),key=lambda p:p.relative_to(ROOT).as_posix())
    manifest={"version":version,"scope":"native and optional tinygrad GPU source, tests, numerical/performance evidence; historical reports separate",
        "toolchain":{"rustc":subprocess.check_output(["rustc","--version"],text=True).strip(),
                     "cargo":subprocess.check_output(["cargo","--version"],text=True).strip(),
                     "python":platform.python_version(),"platform":platform.platform(),"tinygrad":"0.14.0","numpy":"2.2.6"},
        "verification":{"rust_routine_passed":155,"doctests_passed":1,"release_stress_passed":1,
                        "python_cuda_and_host_tests_passed":22,"benchmarks":8,"large_gradient_cells":21872},
        "frozen_archives":frozen,
        "sha256":{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    manifest_path=HERE/"source_manifest.json"
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    files.append(manifest_path)
    output=ROOT/"output/catalan_gpu_convolution_v0.5.0.zip"
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for path in sorted(files):
            info=zipfile.ZipInfo("catalan-dggs/"+path.relative_to(ROOT).as_posix(),(2026,10,30,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,path.read_bytes())
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None and len(archive.namelist())==len(files)
        for path in files:
            assert hashlib.sha256(archive.read("catalan-dggs/"+path.relative_to(ROOT).as_posix())).hexdigest()==sha(path),path
    for name,digest in FROZEN.items():
        path=ROOT/"output"/name
        if path.exists():
            assert sha(path)==digest,name
    digest=sha(output)
    output.with_suffix(".sha256.txt").write_text(f"{digest}  {output.name}\n",encoding="utf-8")
    print(json.dumps({"archive":str(output),"files":len(files),"bytes":output.stat().st_size,"sha256":digest,
                      "frozen_archives":frozen},indent=2))


if __name__=="__main__":
    main()
