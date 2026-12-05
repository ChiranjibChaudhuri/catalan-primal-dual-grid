# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (globes, 7 panels) orthographic Voronoi globes -> cross-type inherit (no spherical-grid asset) -> param inherit
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.
"""Figure 2 (fig:hierarchy): the site hierarchy.

Top row: aperture 4, levels 0-3. Bottom row: apertures 3, 7, 13 at level 2.
Cells are the true nearest-site cells (SciPy SphericalVoronoi) of the sites of
the independent reference (verify.py). Cells of sites that already existed at
the previous level are shaded; pentagons are filled orange.

Run:  python figures/scripts/fig2_hierarchy.py
Out:  figures/fig2_hierarchy.{pdf,png}, figures/scripts/fig2_hierarchy_data.json
"""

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


# Small save padding so the delivered width equals the canvas width (137 mm).
mpl.rcParams.update({"savefig.pad_inches": 0.02})
# Math text in the same sans-serif family as the labels.
mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "mathtext.bf": "Arial:bold"})

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geom as G  # noqa: E402

# Semantic colors (shared with Figure 1)
PENT = CATEGORICAL[3]          # orange: pentagons / degree-five sites
HEX_EDGE = "#4D4D4D"           # cell boundaries
RETAINED_FILL = "#C6DBEF"      # tint between SEQUENTIAL[0] and SEQUENTIAL[1]
NEW_FILL = "#FFFFFF"
SITE = BLACK

MM = 1 / 25.4
FIG_W = 137.0  # CAGD text width (elsarticle preprint, 390 pt); included at 1:1


def draw_globe(ax, a, level, R, data):
    s = G.sites(a, level)
    keep_mask = G.retained_mask(a, level)
    vor, regions = G.voronoi(s)
    deg = np.array([len(r) for r in regions])
    pent = deg == 5
    per_edge = 6 if level <= 1 else (4 if len(s) < 3000 else 3)
    polys, idx = G.visible_polygons(regions, R, per_edge=per_edge)
    face = np.where(pent[idx], PENT, np.where(keep_mask[idx], RETAINED_FILL, NEW_FILL))
    lw = {0: 0.5, 1: 0.4, 2: 0.3}.get(level if a == 4 else 2, 0.22)
    if len(s) > 3000:
        lw = 0.15
    G.draw_disk(ax, face="#FFFFFF")
    ax.add_collection(PolyCollection(polys, facecolors=face, edgecolors=HEX_EDGE, linewidths=lw,
                                     zorder=2, joinstyle="round"))
    # retained sites (front hemisphere only)
    q = G.project(s, R)
    vis = q[:, 2] > 0.1  # skip markers on the limb
    if level > 0:
        m = vis & keep_mask
        ms = 1.6 if len(s) < 1000 else 0.9
        ax.plot(q[m, 0], q[m, 1], ls="none", marker="o", ms=ms, mec="none", mfc=SITE, zorder=3)
    G.globe_axes(ax)
    data.append({"aperture": a, "level": level, "sites": int(len(s)), "formula_30a^L+2": G.count(a, level),
                 "pentagons": int(pent.sum()), "hexagons": int((deg == 6).sum()),
                 "other_degrees": int(((deg != 5) & (deg != 6)).sum()),
                 "retained_sites": int(keep_mask.sum()),
                 "pentagon_sites_retained": bool(level == 0 or keep_mask[pent].all()),
                 "voronoi_area_closure_sr": float(vor.calculate_areas().sum() - 4 * np.pi),
                 "native_export_check": G.raw_check(a, level)})


def main():
    R = G.default_view()
    D = 32.0      # globe diameter in mm
    gap = 2.6
    title_h = 7.5
    legend_h = 8.5
    row_h = title_h + D
    H = 2 * row_h + 4.0 + legend_h
    fig = plt.figure(figsize=(FIG_W * MM, H * MM))

    def add_globe(x0_mm, y0_mm):
        return fig.add_axes([x0_mm / FIG_W, y0_mm / H, D / FIG_W, D / H])

    data = []
    top_y = legend_h + 4.0 + row_h
    x_top = [(FIG_W - (4 * D + 3 * gap)) / 2 + i * (D + gap) for i in range(4)]
    for i, L in enumerate(range(4)):
        ax = add_globe(x_top[i], top_y)
        draw_globe(ax, 4, L, R, data)
        ax.set_title(f"$a=4$, level {L}\n{G.count(4, L):,} zones", fontsize=7, pad=2, linespacing=1.25)
    bot_y = legend_h
    x_bot = [(FIG_W - (3 * D + 2 * gap)) / 2 + i * (D + gap) for i in range(3)]
    for i, a in enumerate((3, 7, 13)):
        ax = add_globe(x_bot[i], bot_y)
        draw_globe(ax, a, 2, R, data)
        ax.set_title(f"$a={a}$, level 2\n{G.count(a, 2):,} zones", fontsize=7, pad=2, linespacing=1.25)

    handles = [
        Patch(facecolor=PENT, edgecolor=HEX_EDGE, lw=0.4, label="pentagon (12 per level)"),
        Patch(facecolor=RETAINED_FILL, edgecolor=HEX_EDGE, lw=0.4, label="cell of a retained site"),
        Patch(facecolor=NEW_FILL, edgecolor=HEX_EDGE, lw=0.4, label="cell of a site born at this level"),
        Line2D([], [], ls="none", marker="o", ms=2.5, mec="none", mfc=SITE, label="retained site"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=7,
               handlelength=1.2, handleheight=0.9, columnspacing=1.6, borderaxespad=0.0, labelspacing=0.35)

    out = G.FIGDIR / "fig2_hierarchy"
    save_cns_figure(fig, str(out))
    (Path(__file__).resolve().parent / "fig2_hierarchy_data.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
