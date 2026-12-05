"""Run from the catalan-dggs root with the pinned optional GPU environment."""
import json
from pathlib import Path
from catalan_dggs_gpu.operator_benchmark import run_case

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CASES=[
    dict(kind="restriction",level=5,aperture=3,channels=32,out_channels=32,dtype="float32"),
    dict(kind="prolongation",level=6,aperture=3,channels=32,out_channels=32,dtype="float16"),
    dict(kind="pool-max",level=4,aperture=4,channels=16,dtype="float32"),
    dict(kind="laplacian",level=6,aperture=3,channels=32,dtype="float32"),
    dict(kind="diffusion",level=4,aperture=7,channels=16,dtype="float16"),
    dict(kind="polynomial",level=5,aperture=3,channels=16,out_channels=16,order=3,dtype="float16"),
    dict(kind="restriction",level=2,aperture=9,channels=16,out_channels=16,dtype="float32"),
    dict(kind="prolongation",level=2,aperture=49,channels=16,out_channels=16,dtype="float32"),
    dict(kind="polynomial",level=4,aperture=4,channels=16,out_channels=16,order=2,dtype="float32"),
]


def main():
    summary=[]
    for i,case in enumerate(CASES):
        print(f"case {i+1}/{len(CASES)}: {case}",flush=True)
        result=run_case(ROOT/"target/debug/mbd.exe",iterations=30,warmup=5,**case)
        name=f"case-{i+1:02}-{case['kind']}-a{case['aperture']}.json"
        (HERE/name).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        row={"file":name,**case,"input_cells":result["input_cells"],"output_cells":result["output_cells"],
             "topology":result["topology"],"selected":result["tuning"]["selected"],
             "median_ms":result["tuning"]["median_ms"],"oracle":result["oracle"]}
        summary.append(row)
        print(json.dumps(row),flush=True)
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__": main()
