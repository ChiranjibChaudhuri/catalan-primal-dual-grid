"""Capture small native JSON/NPZ fixtures, including ranks above 2^53."""
from pathlib import Path
import json
import subprocess
from catalan_dggs_gpu import Stencil

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def main():
    native=ROOT/"target/debug/mbd.exe"
    destination=HERE/"fixtures"
    destination.mkdir(exist_ok=True)
    raw=subprocess.check_output([str(native),"--family","hex","stencil","1"])
    (destination/"whole-a3-level1.json").write_bytes(raw)
    whole=Stencil.from_document(json.loads(raw))
    whole.save(destination/"whole-a3-level1.npz")
    flags=["--family","hex","--aperture","4","--max-sites","1"]
    levels=json.loads(subprocess.check_output([str(native)]+flags+["level"]))
    level=levels[-1]["level"]
    ordinal=sum(int(row["count"]) for row in levels[:-1])+int(levels[-1]["count"])//3
    identity=json.loads(subprocess.check_output([str(native)]+flags+["numeric-id",str(ordinal)]))
    patch=Stencil.from_native(native,level,grid_args=flags,zones=[identity["zoneId"]])
    patch.save(destination/"patch-large-rank.npz")
    restored=Stencil.load(destination/"patch-large-rank.npz")
    assert restored.output_ranks==patch.output_ranks and patch.output_ranks[0]>2**53
    info={"all_passed":True,"whole_cells":whole.output_count,"pentagons":int((whole.degrees==5).sum()),
          "large_patch_level":level,"large_output_rank":str(patch.output_ranks[0]),"large_patch_inputs":patch.input_count}
    (destination/"summary.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(info,indent=2))


if __name__=="__main__":
    main()
