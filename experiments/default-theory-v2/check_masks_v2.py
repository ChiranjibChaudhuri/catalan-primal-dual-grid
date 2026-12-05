"""Theory v2 companion to the frozen exact rational lattice mask certificate.

Re-runs the byte-for-byte frozen exact rational reconstruction from
`experiments/proofs/check_intrinsic_masks.py` against the updated v2 Rust
sources (`src/hex_a3.rs` with zero-allocation bottom-up Aperture-4 indexing and
scale-invariant `materialize`, and `src/hex_geometry.rs` with direct planar
warm-start descent), writing a separate v2 certificate JSON without touching
any frozen v1 or manuscript files.
"""
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = ROOT / "experiments/proofs/check_intrinsic_masks.py"
REVIEW = HERE / "MASK_SOURCE_REVIEW_V2.md"
V2_SOURCE_HASHES = {
    "src/hex_a3.rs": "ba579b8663d3cf622ca208d9dcaf8f662071e7155de8676b0a56d9a2d6c22b1e",
    "src/hex_geometry.rs": "759e13a104e2d5ac039839e5b57119134eb81de6a9bfdacc5bd1a0489b6daefd",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    spec = importlib.util.spec_from_file_location("frozen_mask_reconstruction_v2", FROZEN)
    certificate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(certificate)
    old_pins = certificate.SOURCE_HASHES.copy()
    certificate.SOURCE_HASHES = V2_SOURCE_HASHES
    captured = io.StringIO()
    with redirect_stdout(captured):
        certificate.main()
    output = captured.getvalue()
    expected = "PASS: 27 masks, 243 oriented adjacency cases, 243 birth-corner identities; no floating-point arithmetic"
    if expected not in output:
        raise AssertionError("unexpected exact-certificate completion")
    evidence = [Path(__file__).resolve(), FROZEN, REVIEW] + [
        ROOT / name for name in V2_SOURCE_HASHES
    ]
    payload = {
        "schema": "current-default-exact-lattice-certificate-v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Same exact rational mask/coverage/adjacency/ownership reconstruction "
            "verified against updated v2 Rust sources (zero-alloc A4 + O(w) warm-start)."
        ),
        "frozen_source_pins": old_pins,
        "v2_source_pins": V2_SOURCE_HASHES,
        "checks": {
            "oriented_similarities": 27,
            "oriented_adjacency_cases": 243,
            "birth_corner_identities": 243,
        },
        "stdout": output,
        "inputs": {p.relative_to(ROOT).as_posix(): sha(p) for p in evidence},
    }
    (HERE / "current-mask-certificate-v2.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(output, end="")


if __name__ == "__main__":
    main()
