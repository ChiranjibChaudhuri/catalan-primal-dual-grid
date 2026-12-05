"""Current-source companion to the frozen exact rational lattice certificate.

The old reconstruction and source pins remain byte-for-byte unchanged.
Only the reviewed current source identities are supplied to that same
reconstruction. See MASK_SOURCE_REVIEW.md for the complete scoped diff.
"""
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = ROOT/"experiments/proofs/check_intrinsic_masks.py"
CURRENT_SOURCE_HASHES = {
    "src/hex_a3.rs": "360f15572a7924755e6f1328352ce0ef243c82a3382602b78a02dd831a2a8a57",
    "src/hex_geometry.rs": "9215e9cc7f314916b9cbb12a5ced0b19699c94d4abeb3507821668673b4c1d9d",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    spec = importlib.util.spec_from_file_location("frozen_mask_reconstruction", FROZEN)
    certificate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(certificate)
    old_pins = certificate.SOURCE_HASHES.copy()
    certificate.SOURCE_HASHES = CURRENT_SOURCE_HASHES
    captured = io.StringIO()
    with redirect_stdout(captured):
        certificate.main()
    output = captured.getvalue()
    expected = "PASS: 27 masks, 243 oriented adjacency cases, 243 birth-corner identities; no floating-point arithmetic"
    if expected not in output:
        raise AssertionError("unexpected exact-certificate completion")
    evidence = [Path(__file__), FROZEN, HERE/"MASK_SOURCE_REVIEW.md"]
    evidence += [ROOT/name for name in CURRENT_SOURCE_HASHES]
    payload = {"schema":"current-default-exact-lattice-certificate-v1",
        "generated_utc":datetime.now(timezone.utc).isoformat(),
        "scope":"Same exact rational mask/coverage/adjacency/ownership reconstruction, reviewed current Rust source pins; no f64 or global Delaunay proof.",
        "frozen_source_pins":old_pins, "current_source_pins":CURRENT_SOURCE_HASHES,
        "checks":{"oriented_similarities":27,"oriented_adjacency_cases":243,"birth_corner_identities":243},
        "stdout":output,
        "inputs":{p.relative_to(ROOT).as_posix():sha(p) for p in evidence}}
    (HERE/"current-mask-certificate.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    print(output,end="")


if __name__ == "__main__":
    main()
