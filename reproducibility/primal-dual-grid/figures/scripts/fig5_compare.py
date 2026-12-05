# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) area CV and max/min per grid, horizontal dot plot -> cross-type inherit (Forest <- Bar: marker size, colour logic) -> param inherit
# (b) IPQ min-mean-max range per grid -> cross-type inherit (Forest <- Bar) -> param inherit
# (c) nearest-site residual mean/max per grid, log axis -> cross-type inherit (Forest <- Bar) -> param inherit
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.
"""Figure 5 (fig:compare): zone geometry of the Catalan grid (aperture 4) and
five other designs at matched cell counts, unit sphere, complete populations.

Source: data/analysis/compare/results/*.json (one record per grid x level;
the same records produce compare/results.md). Per-zone IPQ values are not
stored by compare_run.py, so IPQ is shown as min / mean / max over all zones.
For residuals the first entry of `residual` is used, as in results.md.
Values plotted are written to figures/data/fig5_plotted.json.
"""
from pathlib import Path
import json

import numpy as np

# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING   = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"

# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,         # TrueType font embedding
    "svg.fonttype": "none",     # editable text in SVG
    "savefig.bbox": "tight",    # trim whitespace
    "savefig.dpi": 300,
})

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

# ----------------------------------------------------------------------------
mpl.use("Agg")
# Math text in the same sans-serif family as the labels (added after the baseline)
mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
FIG = PROJ / "figures"
RES = PROJ / "data" / "analysis" / "compare" / "results"
MM = 1 / 25.4

# grid family -> (display name, colour, marker); colour is redundant with the row label
FAM = {
    "cpdg-a4":        ("Catalan, $a=4$", ACCENT_RED, "s"),
    "isea3h":         ("ISEA3H", CATEGORICAL[0], "o"),
    "ivea3h":         ("IVEA3H", CATEGORICAL_EXTENDED[6], "o"),
    "h3":             ("H3", CATEGORICAL[2], "h"),
    "rhealpix":       ("rHEALPix", CATEGORICAL_EXTENDED[9], "D"),
    "mbd-analytic16": ("MBD, pentakis base", CATEGORICAL[4], "^"),
    "mbd-paper4":     ("MBD, paper base", CATEGORICAL_EXTENDED[10], "v"),
}
LEVEL_WORD = {"h3": "res", "default": "L"}
ROWS_S = [("cpdg-a4", 4), ("isea3h", 6), ("ivea3h", 6), ("h3", 2), ("h3", 3),
          ("rhealpix", 3), ("rhealpix", 4), ("mbd-analytic16", 0), ("mbd-paper4", 0)]
ROWS_L = [("cpdg-a4", 8), ("isea3h", 11), ("ivea3h", 11), ("h3", 5), ("rhealpix", 6)]

# =============================================================== data section
def load(grid, level):
    d = json.loads((RES / f"{grid}-L{level}.json").read_text())
    assert d["grid"] == grid and d["level"] == level
    m = d["metrics"]
    res = d["residual"][0]
    return dict(grid=grid, level=level, scale=d["scale"], N=d["N"],
                cv=m["norm_area"]["cv_percent"], maxmin=m["norm_area"]["max_over_min"],
                amin=m["norm_area"]["min"], amax=m["norm_area"]["max"],
                ipq_mean=m["ipq"]["mean"], ipq_min=m["ipq"]["min"], ipq_max=m["ipq"]["max"],
                res_mean=res["mean"], res_max=res["max"], res_r=res.get("r"),
                final_r=d["densification"].get("final_r"),
                converged=d["densification"].get("converged"),
                native_cv=d.get("native_area_check", {}).get("native_norm_area_cv_percent"),
                src=f"data/analysis/compare/results/{grid}-L{level}.json")

recs = [load(g, L) for g, L in ROWS_S] + [load(g, L) for g, L in ROWS_L]
assert all(r["scale"] == "S" for r in recs[:len(ROWS_S)])
assert all(r["scale"] == "L" for r in recs[len(ROWS_S):])
(FIG / "data").mkdir(exist_ok=True)
(FIG / "data" / "fig5_plotted.json").write_text(json.dumps(recs, indent=1))

# y positions: scale S block on top, gap, scale L block
GAP = 1.9
ys = list(np.arange(len(ROWS_S), dtype=float))
ys += list(len(ROWS_S) - 1 + GAP + np.arange(len(ROWS_L), dtype=float))
ys = np.array(ys)

def label(r):
    name = FAM[r["grid"]][0]
    lw = "res" if r["grid"] == "h3" else "L"
    return f"{name} {lw} {r['level']} ({r['N']:,})"

# ---- validation (Step 5.5): signals span a real range
cv = np.array([r["cv"] for r in recs])
assert cv.max() / np.median(cv) > 5
assert max(r["res_mean"] for r in recs) / min(r["res_mean"] for r in recs) > 1e6

# =============================================================== figure
FIG_W, FIG_H = 137.0, 72.0              # mm; CAGD text width (390 pt), included at 1:1
TICK_EXP = 7.5                          # tick labels with exponents (scripts render at about 5.3 pt)
fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))
gs = fig.add_gridspec(1, 4, left=41.0 / FIG_W, right=133.0 / FIG_W, top=1 - 9.0 / FIG_H, bottom=17.0 / FIG_H,
                      wspace=0.16, width_ratios=[1.0, 0.8, 1.0, 1.25])
axs = [fig.add_subplot(gs[0, i]) for i in range(4)]

def style_rows(ax, first):
    ax.set_ylim(ys[-1] + 0.7, -1.5)
    ax.set_yticks(ys)
    if first:
        ax.set_yticklabels([label(r) for r in recs], fontsize=7)
        for t, r in zip(ax.get_yticklabels(), recs):
            t.set_color(BLACK)
        ax.tick_params(axis="y", pad=1.5, length=2)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    ax.axhline(len(ROWS_S) - 1 + 0.45, color=GREY, lw=0.4, ls="-")
    ax.tick_params(axis="x", labelsize=7, pad=1.5, length=2.5)
    for y in ys:
        ax.axhline(y, color="#EEEEEE", lw=0.35, zorder=0)

def pt(ax, x, y, r, filled=True, ms=3.6, z=4):
    _, c, m = FAM[r["grid"]]
    ax.plot([x], [y], ls="none", marker=m, ms=ms, mfc=c if filled else "white", mec=c,
            mew=0.7, zorder=z)

def log_ticks(ax, major, labeled):
    ax.set_xticks(major)
    ax.set_xticklabels([f"$10^{{{int(np.log10(t))}}}$" if t in labeled else "" for t in major])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.tick_params(axis="x", labelsize=TICK_EXP)

# (a1) area CV (%), log axis; rHEALPix is equal-area by design (DGGAL nominal CV 0)
ax = axs[0]
style_rows(ax, True)
for r, y in zip(recs, ys):
    if r["grid"] == "rhealpix":
        assert r["native_cv"] == 0.0
        ax.annotate("", xy=(1.05e-2, y), xytext=(2.6e-2, y),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=FAM["rhealpix"][1],
                                    mutation_scale=5, shrinkA=0, shrinkB=0))
        ax.text(2.9e-2, y, "0 by design", fontsize=7, va="center", ha="left", color="#555555")
    else:
        pt(ax, r["cv"], y, r)
ax.set_xscale("log")
ax.set_xlim(1e-2, 40)
log_ticks(ax, [1e-2, 1e-1, 1e0, 1e1], [1e-2, 1e0])
ax.set_xlabel("Area CV (%)", fontsize=7, labelpad=1.5)
ax.set_title("Area: CV", fontsize=7.5, pad=3)

# (a2) max/min normalized area
ax = axs[1]
style_rows(ax, False)
for r, y in zip(recs, ys):
    pt(ax, r["maxmin"], y, r)
ax.set_xlim(0.95, 2.5)
ax.set_xticks([1.0, 1.5, 2.0, 2.5])
ax.set_xticklabels(["1", "1.5", "2", "2.5"])
ax.set_xlabel("max / min area", fontsize=7, labelpad=1.5)
ax.set_title("Area: max / min", fontsize=7.5, pad=3)

# (b) IPQ min-mean-max
ax = axs[2]
style_rows(ax, False)
for r, y in zip(recs, ys):
    c = FAM[r["grid"]][1]
    ax.plot([r["ipq_min"], r["ipq_max"]], [y, y], color=c, lw=1.0, solid_capstyle="butt", zorder=3)
    ax.plot([r["ipq_min"], r["ipq_max"]], [y, y], ls="none", marker="|", ms=4, mew=0.8, color=c, zorder=3)
    pt(ax, r["ipq_mean"], y, r)
ax.set_xlim(0.55, 1.0)
ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xticklabels(["0.6", "", "0.8", "", "1.0"])
ax.set_xlabel("IPQ", fontsize=7, labelpad=1.5)
ax.set_title("Compactness: IPQ", fontsize=7.5, pad=3)

# (c) nearest-site residual, log axis
ax = axs[3]
style_rows(ax, False)
for r, y in zip(recs, ys):
    c = FAM[r["grid"]][1]
    ax.plot([r["res_mean"], r["res_max"]], [y, y], color=c, lw=0.8, zorder=3)
    pt(ax, r["res_mean"], y, r)
    pt(ax, r["res_max"], y, r, filled=False)
ax.set_xscale("log")
ax.set_xlim(1e-14, 1)
log_ticks(ax, [1e-12, 1e-9, 1e-6, 1e-3, 1e0], [1e-12, 1e-6, 1e0])
ax.set_xlabel("Fraction of zone area\n(log scale)", fontsize=7, labelpad=1.5, linespacing=1.1)
ax.set_title("Nearest-site residual", fontsize=7.5, pad=3)

# block headings for scale S / L in the left margin (counts are in the caption)
for txt, y in (("Scale S", ys[0] - 0.95), ("Scale L", ys[len(ROWS_S)] - 0.95)):
    axs[0].annotate(txt, xy=(-0.04, y), xycoords=("axes fraction", "data"), ha="right", va="center",
                    fontsize=7, fontweight="bold", color=BLACK, annotation_clip=False)

# legend for marker fills (residual / IPQ)
hand = [Line2D([], [], ls="none", marker="o", ms=3.6, mfc=GREY, mec=GREY, label="mean (IPQ, residual)"),
        Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=GREY, mew=0.7, label="max (residual)"),
        Line2D([], [], color=GREY, lw=1.0, marker="|", ms=4, mew=0.8, label="min to max (IPQ)")]
fig.legend(handles=hand, loc="lower center", bbox_to_anchor=(88.0 / FIG_W, 0.0), ncol=3, fontsize=7,
           handlelength=1.5, columnspacing=1.2, handletextpad=0.4, borderaxespad=0.1)

# panel labels, one style for all figures: bold "(a)" at 8 pt, above the panel titles
for ax, lab in zip((axs[0], axs[2], axs[3]), "abc"):
    x0 = ax.get_position().x0
    fig.text(x0 - 1.0 / FIG_W, 1.0, f"({lab})", fontsize=8, fontweight="bold", ha="left", va="top")

# fixed canvas (no tight crop): the layout is placed in mm at the 137 mm text width
with mpl.rc_context({"savefig.bbox": "standard"}):
    for ext in ("pdf", "png"):
        fig.savefig(str(FIG / f"fig5_compare.{ext}"), dpi=300)
print("ok", len(recs))
