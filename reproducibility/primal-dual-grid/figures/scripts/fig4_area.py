# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) zone-area map (Mollweide raster of all 1,966,082 zones) + zoom -> cross-type inherit (Heatmap <- CorrHeatmap: diverging cmap, colorbar) -> param inherit
# (b) CV vs cell count, log-log line plot -> cross-type inherit (Line/Trend) -> param inherit
# (c) min/max normalized area vs cell count with certified band -> cross-type inherit (Line/Trend + confidence band style) -> param inherit
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.
"""Figure 4 (fig:area): area uniformity of the Catalan grid.

(a) normalized-area deviation a_{L,p} - 1 of every zone of aperture 4, level 8
    (1,966,082 zones), equal-area Mollweide projection computed in numpy; zoom
    around one pentagon drawn with the exact zone polygons.
(b) CV_L against cell count N_L for apertures 3, 4, 7, 13 with the pentagon
    floor sqrt(12/(N-12)) (1 - b_L).
(c) min and max normalized area against N_L inside the certified band.

Data sources (paths relative to the project directory):
  data/analysis/validation/results.json            (21 configurations)
  data/analysis/compare/results/cpdg-a4-L8.json     (A4 L8 statistics)
  data/analysis/compare/cache/cpdg-a4-L8/*          (per-zone sites, polygons, areas)
  data/analysis/recert/v2-delaunay-and-bounds.json  (certified constants)
Derived numbers written to figures/data/fig4_derived.json.
"""
from pathlib import Path
import itertools
import json
import sys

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
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
import mpmath  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
FIG = PROJ / "figures"
DATA = PROJ / "data" / "analysis"
OUT_JSON = FIG / "data" / "fig4_derived.json"
MM = 1 / 25.4

APERTURES = [3, 4, 7, 13]
AP_COLOR = {3: CATEGORICAL[0], 4: ACCENT_RED, 7: CATEGORICAL_EXTENDED[9], 13: CATEGORICAL[4]}
AP_MARK = {3: "o", 4: "s", 7: "^", 13: "D"}
LOW_BAND, UP_BAND = 0.705025, 1.646074   # outward-rounded, \Lowval and \Upval

derived = {"script": "figures/scripts/fig4_area.py"}

# =============================================================== data section
val = json.loads((DATA / "validation" / "results.json").read_text())
recs = {(r["aperture"], r["level"]): r for r in val["records"]}
assert len(recs) == 21
l8 = json.loads((DATA / "compare" / "results" / "cpdg-a4-L8.json").read_text())
cert = json.loads((DATA / "recert" / "v2-delaunay-and-bounds.json").read_text())
pcf = cert["pentagon_cv_floor_asymptotics"]
tdb = cert["tight_distortion_bounds"]
assert LOW_BAND <= float(tdb["normalized_area_lower_L"]["lower"])   # band is outward-rounded
assert UP_BAND >= float(tdb["normalized_area_upper_U"]["upper"])

def n_cells(a, L):
    return 30 * a ** L + 2

# observed series (all 21 configurations + A4 L8 from the comparison run)
series = {}
for a in APERTURES:
    Ls = sorted(L for (aa, L) in recs if aa == a)
    rows = []
    for L in Ls:
        r = recs[(a, L)]
        assert r["count"] == n_cells(a, L)
        rows.append(dict(L=L, N=r["count"], cv=r["normalized_area"]["cv"] * 100,
                         amin=r["normalized_area"]["min"], amax=r["normalized_area"]["max"],
                         bL=r["normalized_area_pentagons"]["mean"],
                         floor_meas=r["pentagon_cv_floor"] * 100, src="validation/results.json"))
    if a == 4:
        m = l8["metrics"]
        assert l8["N"] == n_cells(4, 8)
        rows.append(dict(L=8, N=l8["N"], cv=m["norm_area"]["cv_percent"],
                         amin=m["norm_area"]["min"], amax=m["norm_area"]["max"],
                         bL=m["norm_area_by_edge_count"]["5"]["mean"], floor_meas=None,
                         src="compare/results/cpdg-a4-L8.json"))
    series[a] = rows

# A4 pentagon area b_L from the closed form of Theorem thm:cv (eq:bL), 60 digits
mpmath.mp.dps = 60
k = mpmath.sqrt((5 + 2 * mpmath.sqrt(5)) / 15)

def b_closed(L):
    N = n_cells(4, L)
    rL = mpmath.acos(1 - (1 - k) / mpmath.mpf(4) ** L)
    return N / (4 * mpmath.pi) * (10 * mpmath.acos(mpmath.sin(mpmath.pi / 5) * mpmath.cos(rL / 2)) - 3 * mpmath.pi)

a4_floor = []
for L in range(0, 9):
    N = n_cells(4, L)
    b = b_closed(L)
    fl = mpmath.sqrt(mpmath.mpf(12) / (N - 12)) * (1 - b) * 100
    entry = dict(L=L, N=N, b_L=mpmath.nstr(b, 15), floor_percent=mpmath.nstr(fl, 15))
    key = f"L{L}"
    if key in pcf["b_L_by_level_a4"]:
        lo, hi = (mpmath.mpf(pcf["b_L_by_level_a4"][key][s]) for s in ("lower", "upper"))
        entry["inside_certified_b_L_enclosure"] = bool(lo - mpmath.mpf("1e-40") <= b <= hi + mpmath.mpf("1e-40"))
        flo, fhi = (mpmath.mpf(pcf["cv_floor_by_level_a4"][key][s]) * 100 for s in ("lower", "upper"))
        entry["inside_certified_floor_enclosure"] = bool(flo - mpmath.mpf("1e-38") <= fl <= fhi + mpmath.mpf("1e-38"))
    meas = [r for r in series[4] if r["L"] == L]
    if meas:
        entry["measured_b_L"] = meas[0]["bL"]
        entry["abs_diff_measured_b_L"] = float(abs(b - meas[0]["bL"]))
    a4_floor.append(entry)
derived["a4_pentagon_floor_closed_form"] = a4_floor
assert all(e.get("inside_certified_b_L_enclosure", True) for e in a4_floor)
assert all(e.get("inside_certified_floor_enclosure", True) for e in a4_floor)
assert all(e.get("abs_diff_measured_b_L", 0) < 1e-9 for e in a4_floor)

# ratio observed CV / floor (A4 closed form; others measured b_L)
ratios = {}
for a in APERTURES:
    for r in series[a]:
        if a == 4:
            fl = float(a4_floor[r["L"]]["floor_percent"])
        else:
            fl = r["floor_meas"]
        ratios[f"A{a}L{r['L']}"] = r["cv"] / fl
derived["cv_over_floor"] = ratios
derived["cv_over_floor_range_L_ge_1"] = [min(v for kk, v in ratios.items() if not kk.endswith("L0")),
                                        max(v for kk, v in ratios.items() if not kk.endswith("L0"))]
allmin = min(r["amin"] for a in APERTURES for r in series[a])
allmax = max(r["amax"] for a in APERTURES for r in series[a])
derived["observed_normalized_area_range_all_22_configs"] = [allmin, allmax]

# ------------------------------------------------------------- A4 L8 zones
cache = DATA / "compare" / "cache" / "cpdg-a4-L8"
C = np.fromfile(cache / "centers.f64", dtype="<f8").reshape(-1, 3)
cnt = np.fromfile(cache / "counts.u32", dtype="<u4").astype(np.int64)
area = np.fromfile(cache / "lib_area.f64", dtype="<f8")
NZ = len(area)
assert NZ == 1966082 == len(C) == len(cnt)
off = np.zeros(NZ + 1, dtype=np.int64)
np.cumsum(cnt, out=off[1:])
VERT = np.memmap(cache / "vertices.f64", dtype="<f8", mode="r").reshape(-1, 3)
dev = NZ * area / (4 * np.pi) - 1.0          # a_{L,p} - 1
assert abs(dev.std() * 100 - l8["metrics"]["norm_area"]["cv_percent"]) < 1e-9
derived["a4_L8_map"] = dict(zones=int(NZ), dev_min=float(dev.min()), dev_max=float(dev.max()),
                             area_source="compare/cache/cpdg-a4-L8/lib_area.f64 (Rust SphericalPolygon::area)")

# seed: 12 pentagon sites, 20 face centres, 90 edges
P = C[cnt == 5]
assert len(P) == 12
G = P @ P.T
tri = [t for t in itertools.combinations(range(12), 3)
       if all(G[i, j] > 0.4 for i, j in itertools.combinations(t, 2))]
Fc = np.array([P[list(t)].sum(0) for t in tri])
Fc /= np.linalg.norm(Fc, axis=1)[:, None]
assert len(Fc) == 20
tree = cKDTree(C)
dF, _ = tree.query(Fc)
derived["face_centres_max_dist_to_L8_site"] = float(dF.max())   # sites persist from L0
assert dF.max() < 1e-12
kf = float(k)
edges = [(P[i], Fc[f]) for i in range(12) for f in range(20) if abs(P[i] @ Fc[f] - kf) < 1e-9]
edges += [(Fc[f], Fc[g]) for f, g in itertools.combinations(range(20), 2)
          if abs(Fc[f] @ Fc[g] - np.sqrt(5) / 3) < 1e-9]
assert len(edges) == 90


def _dist_to_arc(X, u, v):
    """Geodesic distance (rad) from points X to the minor great-circle arc uv."""
    n = np.cross(u, v)
    n /= np.linalg.norm(n)
    d = np.abs(np.arcsin(np.clip(X @ n, -1, 1)))
    Y = X - (X @ n)[:, None] * n
    inside = (np.cross(u, Y) @ n >= 0) & (np.cross(Y, v) @ n >= 0)
    dend = np.minimum(np.arccos(np.clip(X @ u, -1, 1)), np.arccos(np.clip(X @ v, -1, 1)))
    return np.where(inside, d, dend)


# where the deviation sits: zones whose site lies on a seed edge, by distance to the nearest pentagon
d_edge = np.full(NZ, np.inf)
d_pf = np.full(NZ, np.inf)
for u, v in edges:
    dd = _dist_to_arc(C, u, v)
    d_edge = np.minimum(d_edge, dd)
    if abs(u @ v - kf) < 1e-9:              # edge from a pentagon site to a face centre
        d_pf = np.minimum(d_pf, dd)
on_edge = d_edge < 1e-9
on_pf_hex = (d_pf < 1e-9) & (cnt == 6)
d_pent = np.arccos(np.clip(C @ P.T, -1, 1)).min(axis=1)
bins = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, float(np.arccos(kf)) + 1e-9]
by_dist = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = on_pf_hex & (d_pent >= lo) & (d_pent < hi)
    by_dist.append(dict(dist_to_pentagon_rad=[lo, hi], zones=int(m.sum()), mean_dev=float(dev[m].mean()),
                        min_dev=float(dev[m].min()), max_dev=float(dev[m].max())))
derived["a4_L8_map"].update(
    share_zones_larger_than_average=float((dev > 0).mean()),
    zones_on_seed_edges=int(on_edge.sum()),
    zones_on_seed_edges_max_dev=float(dev[on_edge].max()),
    zones_off_seed_edges_share_positive=float((dev[~on_edge] > 0).mean()),
    hexagons_on_pentagon_face_edges_by_distance_to_pentagon=by_dist,
    note="on a seed edge = site within 1e-9 rad of one of the 90 seed edges")
assert dev[on_edge].max() < 0                 # every on-edge zone is smaller than average

# ----------------------------------------------------------- projections
SQ2 = np.sqrt(2.0)

def mollweide(lon, lat):
    th = lat.copy()
    target = np.pi * np.sin(lat)
    for _ in range(50):
        f = 2 * th + np.sin(2 * th) - target
        d = 2 + 2 * np.cos(2 * th)
        step = np.where(d > 1e-12, f / np.where(d > 1e-12, d, 1), 0)
        th -= step
    return 2 * SQ2 / np.pi * lon * np.cos(th), SQ2 * np.sin(th)

def to_lonlat(X):
    return np.arctan2(X[..., 1], X[..., 0]), np.arcsin(np.clip(X[..., 2], -1, 1))

def arc_points(u, v, n=200):
    om = np.arccos(np.clip(u @ v, -1, 1))
    t = np.linspace(0, 1, n)[:, None]
    return (np.sin((1 - t) * om) * u + np.sin(t * om) * v) / np.sin(om)

# ------------------------------------------------------------ colour map
CMAP = LinearSegmentedColormap.from_list("cns_div", DIVERGING, N=512)
LIN = 1e-6
NORM = SymLogNorm(linthresh=LIN, linscale=0.6, vmin=-0.12, vmax=0.12, base=10)

def zone_rgb(d):
    return CMAP(NORM(d))[:, :3]

# -------------------------------------------------- raster of all zones
W_FINAL = 3000         # final raster columns (~600 dpi at ~127 mm)
SS = 3                 # 3x3 supersampling per final pixel
W, H = W_FINAL * SS, W_FINAL * SS // 2
xs = (np.arange(W) + 0.5) / W * 4 * SQ2 - 2 * SQ2
ys = SQ2 - (np.arange(H) + 0.5) / H * 2 * SQ2
rgb_zone = zone_rgb(dev).astype(np.float32)
img = np.ones((H, W, 3), dtype=np.float32)
inside_all = np.zeros((H, W), dtype=bool)
hit = np.zeros(NZ, dtype=bool)
CH = 500
for r0 in range(0, H, CH):
    yy = ys[r0:r0 + CH]
    X, Y = np.meshgrid(xs, yy)
    th = np.arcsin(np.clip(Y / SQ2, -1, 1))
    lat = np.arcsin(np.clip((2 * th + np.sin(2 * th)) / np.pi, -1, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        lon = np.pi * X / (2 * SQ2 * np.cos(th))
    ins = np.abs(lon) <= np.pi
    pts = np.stack([np.cos(lat[ins]) * np.cos(lon[ins]), np.cos(lat[ins]) * np.sin(lon[ins]), np.sin(lat[ins])], 1)
    _, idx = tree.query(pts, workers=-1)       # zones are the Voronoi cells of the sites
    hit[idx] = True
    blk = img[r0:r0 + CH]
    blk[ins] = rgb_zone[idx]
    inside_all[r0:r0 + CH] = ins
hit_by_grid = int(hit.sum())
# zones thinner than one sample (sheared near the ellipse rim) get the sample
# that contains their own site, which lies inside the zone
miss = np.where(~hit)[0]
if len(miss):
    mx, my = mollweide(*to_lonlat(C[miss]))
    ci = np.clip(((mx + 2 * SQ2) / (4 * SQ2) * W).astype(int), 0, W - 1)
    ri = np.clip(((SQ2 - my) / (2 * SQ2) * H).astype(int), 0, H - 1)
    img[ri, ci] = rgb_zone[miss]
    inside_all[ri, ci] = True
    hit[miss] = True
alpha = inside_all.reshape(H // SS, SS, W // SS, SS).mean(axis=(1, 3))
img_f = img.reshape(H // SS, SS, W // SS, SS, 3).mean(axis=(1, 3))
rgba = np.dstack([img_f, alpha]).astype(np.float32)
derived["a4_L8_map"].update(raster_samples=f"{W}x{H} supersampled to {W_FINAL}x{W_FINAL // 2}",
                            zones_hit_by_sample_grid=hit_by_grid, zones_added_at_site_sample=int(len(miss)), zones_rendered=int(hit.sum()))
del img, inside_all

# =============================================================== figure
FIG_W, FIG_H = 137.0, 99.0            # mm; CAGD text width (390 pt), included at 1:1
fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))


def add_ax(x, y, w, h):
    return fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])


axm = add_ax(0.0, 55.5, 87.0, 43.5)
axz = add_ax(95.0, 56.0, 39.5, 39.5)
axb = add_ax(12.0, 10.5, 55.0, 23.0)
axc = add_ax(89.0, 10.5, 46.0, 23.0)
TICK_EXP = 7.5                         # tick labels with exponents (scripts render at about 5.3 pt)

# ---- (a) map
axm.imshow(rgba, extent=(-2 * SQ2, 2 * SQ2, -SQ2, SQ2), interpolation="none",
           origin="upper", zorder=1)
tt = np.linspace(0, 2 * np.pi, 721)
axm.plot(2 * SQ2 * np.cos(tt), SQ2 * np.sin(tt), color=BLACK, lw=0.5, zorder=4)
for u, v in edges:
    lo, la = to_lonlat(arc_points(u, v))
    x, y = mollweide(lo, la)
    brk = np.where(np.abs(np.diff(lo)) > np.pi)[0] + 1
    for sx, sy in zip(np.split(x, brk), np.split(y, brk)):
        axm.plot(sx, sy, color=BLACK, lw=0.3, alpha=0.55, ls=(0, (2.5, 2.0)), zorder=3)
plo, pla = to_lonlat(P)
px, py = mollweide(plo, pla)
axm.scatter(px, py, marker="*", s=34, facecolor="white", edgecolor=BLACK, linewidth=0.5, zorder=5)
axm.set_xlim(-2 * SQ2 * 1.005, 2 * SQ2 * 1.005)
axm.set_ylim(-SQ2 * 1.01, SQ2 * 1.01)
axm.set_aspect("equal")
axm.axis("off")

# zoom centre: pentagon nearest to (lon 0, lat > 0)
pz = P[np.argmax(P @ np.array([0.85, 0.0, 0.53]))]
zr = np.radians(1.25)                              # zoom half-width (rad)
e1 = np.cross([0, 0, 1.0], pz); e1 /= np.linalg.norm(e1)
e2 = np.cross(pz, e1)
# zoom outline on the map: small circle of radius ~3 deg (visible at map scale)
ring_r = np.radians(4.0)
ring = np.cos(ring_r) * pz + np.sin(ring_r) * (np.cos(tt)[:, None] * e1 + np.sin(tt)[:, None] * e2)
rx, ry = mollweide(*to_lonlat(ring))
axm.plot(rx, ry, color=BLACK, lw=0.6, zorder=6)
zx, zy = mollweide(*to_lonlat(pz[None, :]))

# ---- (a, zoom) exact polygons near the pentagon, local orthographic view
cand = tree.query_ball_point(pz, 2 * np.sin(zr * 1.6 / 2))
cand = np.array(sorted(cand))
polys = []
for i in cand:
    v = np.asarray(VERT[off[i]:off[i + 1]])
    polys.append(np.stack([v @ e1, v @ e2], 1) / zr)
pc = PolyCollection(polys, facecolors=zone_rgb(dev[cand]), edgecolors="white", linewidths=0.25, zorder=1)
axz.add_collection(pc)
for u, v in edges:
    if max(u @ pz, v @ pz) > 1 - 1e-9:
        ap = arc_points(u, v, 400)
        m = ap @ pz > np.cos(zr * 1.6)
        axz.plot((ap @ e1)[m] / zr, (ap @ e2)[m] / zr, color=BLACK, lw=0.45, ls=(0, (3, 2)), zorder=3)
axz.scatter([0], [0], marker="*", s=60, facecolor="white", edgecolor=BLACK, linewidth=0.5, zorder=5)
axz.set_xlim(-1, 1)
axz.set_ylim(-1, 1)
axz.set_aspect("equal")
for s in axz.spines.values():
    s.set_visible(True)
    s.set_linewidth(0.6)
axz.set_xticks([])
axz.set_yticks([])
deg_cells = np.degrees(np.sqrt(4 * np.pi / NZ))
# scale bar in the top-left corner, which no seed edge crosses
axz.plot([-0.88, -0.88 + np.radians(0.5) / zr], [0.86, 0.86], color=BLACK, lw=1.0, solid_capstyle="butt",
         zorder=6)
axz.text(-0.88 + np.radians(0.25) / zr, 0.82, "0.5°", ha="center", va="top", fontsize=7, zorder=6,
         bbox=dict(fc="white", ec="none", pad=0.6))
derived["zoom"] = dict(centre_xyz=pz.tolist(), half_width_deg=1.25, zones_drawn=int(len(cand)))

# connector between map ring and zoom panel
axm.annotate("zoom", xy=(float(zx[0]) + 0.09, float(zy[0]) + 0.06), xytext=(float(zx[0]) + 0.42, float(zy[0]) + 0.40),
             fontsize=7, ha="left", va="bottom", color=BLACK,
             arrowprops=dict(arrowstyle="-", lw=0.5, color=BLACK, shrinkA=0.5, shrinkB=0.0))

# colourbar under the map
cax = add_ax(8.0, 51.5, 71.0, 2.0)
sm = mpl.cm.ScalarMappable(norm=NORM, cmap=CMAP)
cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
ticks = [-1e-1, -1e-2, -1e-3, -1e-4, -1e-5, -1e-6, 0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
cb.set_ticks(ticks)
cb.set_ticklabels([r"$-10^{-1}$", "", r"$-10^{-3}$", "", r"$-10^{-5}$", "", "0", "",
                   r"$10^{-5}$", "", r"$10^{-3}$", "", r"$10^{-1}$"])
cb.ax.tick_params(labelsize=TICK_EXP, length=2, width=0.5, pad=1)
cb.outline.set_linewidth(0.5)
cb.set_label(r"$a_{L,p}-1$  (symmetric log scale, linear for $|a_{L,p}-1|<10^{-6}$)", fontsize=7.5, labelpad=2)

# legend for map symbols (outside the ellipse, lower left)
hand = [Line2D([], [], marker="*", ls="none", mfc="white", mec=BLACK, mew=0.5, ms=6.5, label="pentagon site"),
        Line2D([], [], color=BLACK, lw=0.5, ls=(0, (2.5, 2.0)), alpha=0.8, label="seed edge")]
axm.legend(handles=hand, loc="lower left", bbox_to_anchor=(-0.02, -0.04), fontsize=7,
           handlelength=1.6, borderaxespad=0.0, labelspacing=0.3)
axm.text(0.99, 0.0, "aperture 4, level 8\n1,966,082 zones", transform=axm.transAxes,
         ha="right", va="bottom", fontsize=7, color=BLACK)
axz.set_title("zoom: circled pentagon", fontsize=7, pad=2)

# ---- (b) CV vs N
NN = np.array([n_cells(4, L) for L in range(0, 9)], dtype=float)
FL4 = np.array([float(e["floor_percent"]) for e in a4_floor])
axb.plot(NN, FL4, color=BLACK, lw=0.8, ls="--", zorder=2)
for a in APERTURES:
    rs = series[a]
    N = np.array([r["N"] for r in rs], float)
    cv = np.array([r["cv"] for r in rs])
    axb.plot(N, cv, color=AP_COLOR[a], lw=0.9, marker=AP_MARK[a], ms=3.6, mfc=AP_COLOR[a],
             mec="white", mew=0.3, zorder=4)
    if a != 4:
        fm = np.array([r["floor_meas"] for r in rs])
        axb.plot(N, fm, ls="none", marker=AP_MARK[a], ms=3.6, mfc="none", mec=AP_COLOR[a], mew=0.6, zorder=3)
# reference slope N^{-1/2} (= 2^{-L} for a = 4), drawn above the data
xr = np.array([3e3, 3e6])
yr = 6.0 * (xr / 3e3) ** -0.5
axb.plot(xr, yr, color=GREY, lw=0.7, zorder=1)
axb.set_xscale("log")
axb.set_yscale("log")
axb.set_xlim(20, 4e6)
axb.set_ylim(3e-3, 1e1)
_p = axb.transData.transform(np.column_stack([xr, yr]))
_ang = float(np.degrees(np.arctan2(_p[1, 1] - _p[0, 1], _p[1, 0] - _p[0, 0])))
axb.text(1.1e5, 6.0 * (1.1e5 / 3e3) ** -0.5 * 1.15, r"$\propto N_L^{-1/2}$ ($=2^{-L}$ for $a=4$)",
         fontsize=7.5, color="#555555", rotation=_ang, ha="center", va="bottom", rotation_mode="anchor")
axb.set_xlabel(r"Number of zones $N_L=30a^L+2$", fontsize=7.5, labelpad=1.5)
axb.set_ylabel(r"Area CV$_L$ (%)", fontsize=7.5, labelpad=1.5)
axb.tick_params(labelsize=TICK_EXP, pad=1.5)

# top axis: aperture-4 levels
def add_level_axis(ax):
    top = ax.secondary_xaxis("top")
    top.set_xticks(NN)
    top.set_xticklabels([str(L) for L in range(9)], fontsize=7)
    top.tick_params(length=2, width=0.5, pad=1)
    top.set_xlabel(r"Level $L$ for $a=4$", fontsize=7, labelpad=1.5)
    top.spines["top"].set_linewidth(0.4)
    top.xaxis.set_minor_locator(mpl.ticker.NullLocator())
add_level_axis(axb)

# ---- (c) min / max normalized area vs N inside the certified band
axc.axhspan(LOW_BAND, UP_BAND, color="#E8E8E8", zorder=0, lw=0)
axc.axhline(1.0, color=GREY, lw=0.5, zorder=1)
axc.axhline(float(pcf["b_inf_a4"]["lower"]), color=BLACK, lw=0.6, ls=":", zorder=1)
for a in APERTURES:
    rs = series[a]
    N = np.array([r["N"] for r in rs], float)
    axc.plot(N, [r["amax"] for r in rs], color=AP_COLOR[a], lw=0.9, marker=AP_MARK[a], ms=3.2,
             mfc=AP_COLOR[a], mec="white", mew=0.3, zorder=4)
    axc.plot(N, [r["amin"] for r in rs], color=AP_COLOR[a], lw=0.9, marker=AP_MARK[a], ms=3.2,
             mfc="white", mec=AP_COLOR[a], mew=0.6, zorder=4)
axc.set_xscale("log")
axc.set_xlim(20, 4e6)
axc.set_ylim(0.62, 1.74)
axc.set_yticks([0.705025, 0.9, 1.0, 1.2, 1.4, 1.646074])
axc.set_yticklabels(["0.705025", "0.9", "1.0", "1.2", "1.4", "1.646074"])
axc.set_xlabel(r"Number of zones $N_L$", fontsize=7.5, labelpad=1.5)
axc.set_ylabel(r"Normalized area $a_{L,p}$", fontsize=7.5, labelpad=1.5)
axc.tick_params(labelsize=7, pad=1.5)
axc.tick_params(axis="x", labelsize=TICK_EXP)
axc.text(3.5e6, 1.62, "certified band\n(all apertures, all levels)", fontsize=7, color="#555555", ha="right",
         va="top", linespacing=1.1)
axc.text(25, float(pcf["b_inf_a4"]["lower"]) - 0.012, r"$b_\infty$", fontsize=7.5, ha="left", va="top")
add_level_axis(axc)

# shared legend for (b) and (c)
hb = [Line2D([], [], color=AP_COLOR[a], marker=AP_MARK[a], ms=3.6, mec="white", mew=0.3, lw=0.9,
             label=f"$a={a}$") for a in APERTURES]
hf = [Line2D([], [], color=BLACK, lw=0.8, ls="--", label=r"floor, $a=4$ (exact $b_L$)"),
      Line2D([], [], color="#555555", marker="o", mfc="none", mec="#555555", mew=0.6, ls="none", ms=3.6,
             label=r"floor, $a=3,7,13$ (measured $b_L$)")]
lg1 = axb.legend(handles=hb, loc="lower left", fontsize=7, ncol=4, handlelength=1.5, columnspacing=0.8,
                 handletextpad=0.3, borderaxespad=0.2)
axb.add_artist(lg1)
axb.legend(handles=hf, loc="lower left", bbox_to_anchor=(0.0, 0.11), fontsize=7.5, ncol=1, handlelength=1.8,
           handletextpad=0.4, labelspacing=0.2, borderaxespad=0.2)
hc = [Line2D([], [], color=BLACK, marker="s", ms=3.2, mfc=BLACK, mec="white", lw=0.0, label="max over zones"),
      Line2D([], [], color=BLACK, marker="s", ms=3.2, mfc="white", mec=BLACK, mew=0.6, lw=0.0, label="min over zones (pentagons)")]
# the dotted b_inf line is labeled in place (text at the left end) and explained in the caption
axc.legend(handles=hc, loc="upper right", bbox_to_anchor=(1.0, 0.74), fontsize=7, handlelength=1.6,
           labelspacing=0.25, borderaxespad=0.2, handletextpad=0.4)

for x, y, lab in ((0.0, FIG_H, "a"), (0.0, 42.0, "b"), (74.0, 42.0, "c")):
    fig.text(x / FIG_W, y / FIG_H, f"({lab})", fontsize=8, fontweight="bold", ha="left", va="top")

# ---- validation (Step 5.5): line/trend signal and panel sanity
cv4 = np.array([r["cv"] for r in series[4]])
assert (cv4.max() - cv4.min()) / cv4.mean() > 0.1
assert allmin >= LOW_BAND and allmax <= UP_BAND
print("zones hit", hit.sum(), "of", NZ); assert hit.all(), "every zone must be sampled by the raster"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps(derived, indent=2))
# fixed canvas (no tight crop): the layout is placed in mm at the 137 mm text width
with mpl.rc_context({"savefig.bbox": "standard"}):
    for ext in ("pdf", "png"):
        fig.savefig(str(FIG / f"fig4_area.{ext}"), dpi=300)
print(json.dumps({k: derived[k] for k in ("cv_over_floor_range_L_ge_1", "observed_normalized_area_range_all_22_configs",
                                           "a4_L8_map", "zoom")}, indent=1))
