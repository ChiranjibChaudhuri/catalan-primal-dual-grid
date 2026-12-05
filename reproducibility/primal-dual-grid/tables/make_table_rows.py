"""Print the rounded LaTeX rows of Tables 3 and 4 (and their markdown mirrors).

Inputs : tables/validation_aggregates.json (from make_validation_tables.py)
         data/analysis/compare/results/*.json (DGGS comparison records)
Output : tables/table_rows.txt (LaTeX rows + markdown rows), also printed.
Run    : python -I tables/make_validation_tables.py && python -I tables/make_table_rows.py
Rounding is done here, once, so text and tables use the same digits.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AGG = json.loads((HERE / "validation_aggregates.json").read_text())
CMP = ROOT / "data" / "analysis" / "compare" / "results"
OUT = HERE / "table_rows.txt"


def sci(x, d=1):
    """Return (mantissa, exponent) strings for x in scientific notation."""
    if x == 0:
        return "0", None
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, d) >= 10:
        m /= 10
        e += 1
    return f"{m:.{d}f}", e


def tex_sci(x, d=1):
    m, e = sci(x, d)
    return "$0$" if e is None else f"${m}\\times10^{{{e}}}$"


def md_sci(x, d=1):
    m, e = sci(x, d)
    return "0" if e is None else f"{m}e{e}"


lines = []
P = lines.append

# ---------------- Table 3a: per aperture ----------------
P("% Table 3(a) LaTeX rows")
md3a = []
pa = AGG["per_aperture"]
for a in ("3", "4", "7", "13"):
    x = pa[a]
    lv = f"{x['levels'][0]}--{x['levels'][1]}"
    mlo, mhi = x["mirror_chord_range_L>=1"]
    if x["mirror_match_all"]:
        mir_t = f"$\\le${tex_sci(mhi)}"
        mir_m = f"<= {md_sci(mhi)}"
    else:
        mir_t = f"{tex_sci(mlo)}--{tex_sci(mhi)}"
        mir_m = f"{md_sci(mlo)} to {md_sci(mhi)}"
    deg = "yes" if (x["all_degrees_ok"] and x["all_counts_ok"]) else "NO"
    P(f"{a} & {lv} & {x['n_configs']} & {x['total_zones']:,} & {deg} & {x['neighbor_mismatches']} & "
      f"{tex_sci(x['max_site_chord'])} & {mir_t} & {tex_sci(x['max_area_disc_sr'])} & "
      f"{tex_sci(x['max_abs_indep_closure_sr'])}\\\\".replace(",", "{,}"))
    md3a.append(f"| {a} | {lv.replace('--', '-')} | {x['n_configs']} | {x['total_zones']:,} | {deg} | "
                f"{x['neighbor_mismatches']} | {md_sci(x['max_site_chord'])} | {mir_m} | "
                f"{md_sci(x['max_area_disc_sr'])} | {md_sci(x['max_abs_indep_closure_sr'])} |")
t = AGG["totals"]
P(f"All & & {t['configs']} & {t['zones']:,} & yes & {t['neighbor_mismatches']} & {tex_sci(t['max_site_chord'])} & "
  f"-- & {tex_sci(t['max_area_disc_sr'])} & {tex_sci(t['max_abs_indep_closure_sr'])}\\\\".replace(",", "{,}"))
md3a.append(f"| All | | {t['configs']} | {t['zones']:,} | yes | {t['neighbor_mismatches']} | "
            f"{md_sci(t['max_site_chord'])} | - | {md_sci(t['max_area_disc_sr'])} | "
            f"{md_sci(t['max_abs_indep_closure_sr'])} |")

# ---------------- Table 3b: area at selected levels ----------------
P("% Table 3(b) LaTeX rows")
md3b = []
pc = {(x["aperture"], x["level"]): x for x in AGG["per_config"]}
sel = [(4, 3), (4, 4), (4, 5), (4, 6), (4, 8), (3, 5), (7, 3), (13, 3)]
for a, L in sel:
    if (a, L) == (4, 8):
        y = AGG["a4_L8_from_compare"]
        row = dict(N=y["N"], cv=y["cv_pct"], fl=y["floor_pct_from_formula"], ra=y["ratio"],
                   mn=y["min"], mx=y["max"], hx=y["hex_cv_pct_from_cache"], p2=AGG["a4_2L_times_cv"]["L8"])
    else:
        x = pc[(a, L)]
        row = dict(N=x["N"], cv=x["cv_pct"], fl=x["floor_pct"], ra=x["ratio"], mn=x["min"],
                   mx=x["max"], hx=x["hex_cv_pct"],
                   p2=AGG["a4_2L_times_cv"][f"L{L}"] if a == 4 else None)
    P(f"{a} & {L} & {row['N']:,} & {row['cv']:.4f} & {row['fl']:.4f} & {row['ra']:.3f} & "
      f"{row['mn']:.4f} & {row['mx']:.4f} & {row['hx']:.4f}\\\\".replace(",", "{,}")
      + (f"  % 2^L CV = {row['p2']:.4f}" if row["p2"] else ""))
    md3b.append(f"| {a} | {L} | {row['N']:,} | {row['cv']:.4f} | {row['fl']:.4f} | {row['ra']:.3f} | "
                f"{row['mn']:.4f} | {row['mx']:.4f} | {row['hx']:.4f} |")

# ---------------- Table 4: DGGS comparison ----------------
runs = [("S", "cpdg-a4-L4", "\\CPDG{} ($a=4$)"), ("S", "isea3h-L6", "ISEA3H"), ("S", "ivea3h-L6", "IVEA3H"),
        ("S", "h3-L2", "H3"), ("S", "h3-L3", "H3"), ("S", "rhealpix-L3", "rHEALPix"),
        ("S", "rhealpix-L4", "rHEALPix"), ("S", "mbd-analytic16-L0", "MBD, pentakis base"),
        ("S", "mbd-paper4-L0", "MBD, paper base"),
        ("L", "cpdg-a4-L8", "\\CPDG{} ($a=4$)"), ("L", "isea3h-L11", "ISEA3H"), ("L", "ivea3h-L11", "IVEA3H"),
        ("L", "h3-L5", "H3"), ("L", "rhealpix-L6", "rHEALPix")]
P("% Table 4 LaTeX rows")
md4 = []
for sc, key, name in runs:
    d = json.loads((CMP / f"{key}.json").read_text())
    m = d["metrics"]
    na = m["norm_area"]
    res = d["residual"]
    rr = max(res, key=lambda z: (z["r"] or 0))
    r = d["densification"]["final_r"]
    conv = d["densification"]["converged"]
    rtxt = "--" if r is None else f"{r}" + ("" if conv else "$^{\\dagger}$")
    rmd = "-" if r is None else f"{r}" + ("" if conv else " (not converged)")
    cv = na["cv_percent"]
    cvt = f"{cv:.4f}" if cv >= 5e-5 else tex_sci(cv)
    cvm = f"{cv:.4f}" if cv >= 5e-5 else md_sci(cv)

    def resid(v):
        return (f"{v:.4f}", f"{v:.4f}") if v >= 1e-4 else (tex_sci(v), md_sci(v))
    rm_t, rm_m = resid(rr["mean"])
    rx_t, rx_m = resid(rr["max"])
    P(f"{name} & {d['level']} & {d['N']:,} & {rtxt} & {cvt} & {na['min']:.4f} & {na['max']:.4f} & "
      f"{na['max_over_min']:.3f} & {m['ipq']['mean']:.4f} & {m['ipq']['min']:.4f} & {rm_t} & {rx_t}\\\\"
      .replace(",", "{,}") + f"  % {sc} residual r={rr['r']}")
    md4.append(f"| {sc} | {name.replace(chr(92) + 'CPDG{} ($a=4$)', 'Catalan grid (a=4)')} | {d['level']} | {d['N']:,} | "
               f"{rmd} | {cvm} | {na['min']:.4f} | {na['max']:.4f} | {na['max_over_min']:.3f} | "
               f"{m['ipq']['mean']:.4f} | {m['ipq']['min']:.4f} | {rm_m} | {rx_m} | {rr['r'] if rr['r'] else '-'} |")

P("# markdown 3a");
lines += md3a
P("# markdown 3b")
lines += md3b
P("# markdown 4")
lines += md4
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
