"""Per-box interval enclosures behind the certified constants j, K, kappa (Figure 3c).

Re-runs, box by box, the evaluation used by
experiments/default-theory-v2/certify_delaunay.py (default grid ns=32, nu=96 on
the half-root (s, u) in [0, 1] x [0, pi/5], precision 80 digits) and stores the
per-box enclosures of sigma_min, sigma_max, kappa and the scaled Hessian bound.
The certificate itself only reports the extremes; this file keeps the per-box
values so that the figure can show where the extremes sit. As a consistency
check, the maxima/minima over boxes must reproduce the certified values in
data/analysis/recert/v2-delaunay-and-bounds.json.

Output: figures/data/fig3_box_enclosures.json
Run from anywhere:  python -B figures/scripts/fig3_box_enclosures.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]                       # reproducibility/primal-dual-grid
REPO = PROJECT.parents[1]                       # repository root
CERT = REPO / "experiments/default-theory-v2/certify_delaunay.py"
RECERT_JSON = PROJECT / "data/analysis/recert/v2-delaunay-and-bounds.json"
OUT = PROJECT / "figures/data/fig3_box_enclosures.json"

NS, NU, PREC = 32, 96, 80


def load_cert():
    spec = importlib.util.spec_from_file_location("cert_v2", CERT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cert_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    m = load_cert()
    I = m.I
    consts = m.base_radicals(PREC)
    u_max = consts["u_max"]
    s_edges = [I.from_fraction(Fraction(i, NS)) for i in range(NS + 1)]
    u_edges = [u_max * I.from_fraction(Fraction(j, NU)) for j in range(NU + 1)]
    s_boxes = [I(s_edges[i].lo, s_edges[i + 1].hi) for i in range(NS)]
    boxes = []
    for jdx in range(NU):
        us = m.prepare_u_slice(I(u_edges[jdx].lo, u_edges[jdx + 1].hi), consts)
        for idx, S in enumerate(s_boxes):
            smin, smax, kappa, op = m.eval_box_jacobian_and_hessian(S, us, consts)
            boxes.append({
                "i_s": idx, "j_u": jdx,
                "sigma_min": [str(smin.lo), str(smin.hi)],
                "sigma_max": [str(smax.lo), str(smax.hi)],
                "kappa": [str(kappa.lo), str(kappa.hi)],
                "s_hessian": [str(op.lo), str(op.hi)],
            })

    def ext(key, side, fn):
        k = 0 if side == "lo" else 1
        return fn(Decimal(b[key][k]) for b in boxes)

    summary = {
        "j_lower (min sigma_min.lo)": str(ext("sigma_min", "lo", min)),
        "K_upper (max sigma_max.hi)": str(ext("sigma_max", "hi", max)),
        "kappa_upper (max kappa.hi)": str(ext("kappa", "hi", max)),
        "kappa_lower (max kappa.lo)": str(ext("kappa", "lo", max)),
        "M_c_upper (max s_hessian.hi)": str(ext("s_hessian", "hi", max)),
    }
    cert = json.loads(RECERT_JSON.read_text())["tight_distortion_bounds"]
    hess = json.loads(RECERT_JSON.read_text())["all_level_aperture4_delaunay_proof"]
    checks = {
        "j_matches_certificate": summary["j_lower (min sigma_min.lo)"] == cert["metric_lower_j"]["lower"],
        "K_matches_certificate": summary["K_upper (max sigma_max.hi)"] == cert["metric_upper_K"]["upper"],
        "kappa_upper_matches_certificate": summary["kappa_upper (max kappa.hi)"] == cert["max_anisotropy_kappa"]["upper"],
        "kappa_lower_matches_certificate": summary["kappa_lower (max kappa.lo)"] == cert["max_anisotropy_kappa"]["lower"],
        "M_c_matches_certificate": summary["M_c_upper (max s_hessian.hi)"] == hess["scaled_hessian_bound_M_cone"]["upper"],
    }
    kap_hi = [Decimal(b["kappa"][1]) for b in boxes]
    arg = max(range(len(boxes)), key=lambda t: kap_hi[t])
    payload = {
        "source": str(CERT.relative_to(REPO)).replace("\\", "/"),
        "grid": {"ns": NS, "nu": NU, "domain": "(s, u) in [0,1] x [0, pi/5]", "precision_digits": PREC},
        "summary": summary,
        "argmax_kappa_box": {"i_s": boxes[arg]["i_s"], "j_u": boxes[arg]["j_u"]},
        "checks_vs_recert_json": checks,
        "boxes": boxes,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1))
    print(json.dumps({k: payload[k] for k in ("summary", "argmax_kappa_box", "checks_vs_recert_json")}, indent=1))


if __name__ == "__main__":
    main()
