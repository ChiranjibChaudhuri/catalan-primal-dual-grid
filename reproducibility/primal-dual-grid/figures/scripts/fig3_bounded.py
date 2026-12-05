# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) cap schematic on real A4 L3 cells  -> cross-type inherit (no matching asset; geometric schematic) -> param inherit
# (b) scalar field on a triangle (heatmap) -> cross-type inherit from Heatmap/CorrHeatmap (sequential colormap, colorbar) -> param inherit
# (c) certificate-regime schematic        -> cross-type inherit (no matching asset; geometric schematic) -> param inherit
# (d) Thales-circle section schematic     -> cross-type inherit (no matching asset; geometric schematic) -> param inherit
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.
"""Figure 3 (fig:bounded): why the area bounds hold at every level.

Data sources (every number drawn or printed comes from one of these):
  * data/analysis/recert/v2-delaunay-and-bounds.json   certified j, K, kappa, M_c
  * figures/data/fig3_box_enclosures.json               per-box certificate enclosures
                                                        (written by fig3_box_enclosures.py)
  * data/analysis/validation/verify.py                  independent seed, lattice sites and
                                                        60-step bisection map (panels a, b check)
  * closed-form map eq. (eq:map) + slice equation (app:map), evaluated here (panel b field)
Outputs: figures/fig3_bounded.{pdf,png}, figures/data/fig3_kappa_field_stats.json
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

# ----------------------------------------------------------------------------
# Math text in a sans-serif face that matches the Arial labels (added after the verbatim baselines).
mpl.rcParams.update({"mathtext.fontset": "stixsans"})

import json
import math
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.lines import Line2D
from scipy.spatial import SphericalVoronoi

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OUTDIR = PROJECT / "figures"
sys.path.insert(0, str(PROJECT / "data/analysis/validation"))
import verify  # noqa: E402  independent seed, lattice and bisection map

MM = 1 / 25.4
# Panel-specific emphasis colors drawn from the palette (semantic roles, used consistently):
C_CELL = CATEGORICAL[0]        # true geometry: cells, map field (blue)
C_BOUND = ACCENT_RED           # certified / bounding objects (red accent)
C_CONE = CATEGORICAL[3]        # inner cone regime (orange)
C_FINITE = CATEGORICAL[2]      # finite levels regime (green)
C_THALES = CATEGORICAL[4]      # Thales circle (purple)
TXT = 7.0                      # annotation size (pt), plain text
TXTM = 7.5                     # annotation size (pt) for labels with sub- or superscripts

# ----------------------------------------------------------------------------
# Data section
# ----------------------------------------------------------------------------
RECERT = json.loads((PROJECT / "data/analysis/recert/v2-delaunay-and-bounds.json").read_text())
TB = RECERT["tight_distortion_bounds"]
DP = RECERT["all_level_aperture4_delaunay_proof"]


def floor6(x):
    return float(Decimal(x).quantize(Decimal("0.000001"), rounding=ROUND_FLOOR))


def ceil6(x):
    return float(Decimal(x).quantize(Decimal("0.000001"), rounding=ROUND_CEILING))


def ceil7(x):
    return float(Decimal(x).quantize(Decimal("0.0000001"), rounding=ROUND_CEILING))


J_LOW = floor6(TB["metric_lower_j"]["lower"])          # 0.615627  (\jval)
K_UP = ceil7(TB["metric_upper_K"]["upper"])            # 0.7856702 (\Kval; 7 digits so 64K^2/24 <= U)
KAPPA_UP = ceil6(TB["max_anisotropy_kappa"]["upper"])  # 1.276212  (\kapval)
KAPPA_LO = floor6(TB["max_anisotropy_kappa"]["lower"]) # lower end of the enclosure of sup kappa
JAC = float(TB["area_jacobian_J"]["lower"])
K0 = int(DP["outer_zone_ring_cutoff_k0"])              # 5
N_CONE = int(DP["inner_cone_triangle_count"])          # 25
W0 = int(DP["deep_threshold_w0"])                      # 3
assert (J_LOW, K_UP, KAPPA_UP) == (0.615627, 0.7856702, 1.276212)
assert K0 == 5 and N_CONE == K0 ** 2 and W0 == 3

BOXES = json.loads((OUTDIR / "data/fig3_box_enclosures.json").read_text())
NS, NU = BOXES["grid"]["ns"], BOXES["grid"]["nu"]
assert (NS, NU) == (RECERT["subdivision_grid"]["ns"], RECERT["subdivision_grid"]["nu"]) == (32, 96)
assert all(BOXES["checks_vs_recert_json"].values()), "per-box enclosures do not reproduce the certificate"

# ---- closed-form slice-and-dice map on one root (apex B at the north pole) ----
A0 = math.pi / 15
T0 = math.sqrt((5 + math.sqrt(5)) / 10)     # cos(theta_0)
C0 = (1 + math.sqrt(5)) / 2                  # cot(theta_0)
SQ3 = math.sqrt(3)
AHAT = np.array([-0.5, SQ3 / 2])
CHAT = np.array([0.5, SQ3 / 2])


def u_of_m(m):
    """Solve the slice equation u - asin(t0 sin u) = (m - 1/2) A0 by Newton (works for complex m)."""
    target = (m - 0.5) * A0
    u = 2.0 * target
    for _ in range(40):
        ct = C0 * np.cos(u) / np.sqrt(1 + C0 ** 2 * np.cos(u) ** 2)
        u = u - (u - np.arcsin(T0 * np.sin(u)) - target) / (1 - ct)
    return u


def map_closed(y1, y2):
    """M(y) in R^3 for reference coordinates y (B at origin, A=(-1/2,sqrt3/2), C=(1/2,sqrt3/2))."""
    s = 2 * y2 / SQ3
    m = 0.5 + y1 / s
    u = u_of_m(m)
    ct = C0 * np.cos(u) / np.sqrt(1 + C0 ** 2 * np.cos(u) ** 2)
    sin_half = np.sqrt((1 - ct) / 2)                  # sin(theta/2)
    x = 2 * np.arcsin(s * sin_half)
    phi = u + math.pi / 5                              # azimuth measured from A
    return np.stack([np.sin(x) * np.cos(phi), np.sin(x) * np.sin(phi), np.cos(x)], axis=-1)


def jacobian_complex_step(y1, y2, h=1e-30):
    """3x2 differential of M by complex-step differentiation (no subtractive cancellation)."""
    d1 = np.imag(map_closed(y1 + 1j * h, y2 + 0j)) / h
    d2 = np.imag(map_closed(y1 + 0j, y2 + 1j * h)) / h
    return np.stack([d1, d2], axis=-1)


def singular_values(Jm):
    sv = np.linalg.svd(Jm, compute_uv=False)
    return sv[..., 0], sv[..., 1]


def kappa_field(ns=400, nm=401, s_min=1e-3):
    s = np.linspace(s_min, 1.0, ns)
    m = np.linspace(0.0, 1.0, nm)
    S, Mg = np.meshgrid(s, m, indexing="ij")
    Y1 = S * (Mg - 0.5)
    Y2 = S * SQ3 / 2
    s1, s2 = singular_values(jacobian_complex_step(Y1, Y2))
    return S, Mg, Y1, Y2, s1, s2


def bisection_crosscheck(n=24, delta=1e-6):
    """Compare the closed form with verify.py's independent 60-step bisection map.

    Positions: all lattice points of a 1/n grid on the root.  kappa: central differences of
    the bisection map at interior points (distance >= 4*delta from the boundary)."""
    pts, faces = verify.independent_seed()
    b, a, c = pts[faces[0]]
    # local frame at b: azimuth 0 toward a, positive toward c
    ea = a - (a @ b) * b
    ea /= np.linalg.norm(ea)
    ec = c - (c @ b) * b - ((c - (c @ b) * b) @ ea) * ea
    ec /= np.linalg.norm(ec)
    frame = np.stack([ea, ec, b])                      # rows: local x, y, z

    def bis(y1, y2):
        s = 2 * y2 / SQ3
        lam_c = (s + 2 * y1) / 2
        lam_a = (s - 2 * y1) / 2
        bary = np.stack([1 - s, lam_a, lam_c], axis=-1)
        return verify.inverse_by_area_bisection((b, a, c), bary) @ frame.T

    ii, kk = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = ii + kk <= n
    lam_a, lam_c = ii[keep] / n, kk[keep] / n
    y = lam_a[:, None] * AHAT + lam_c[:, None] * CHAT
    pos = y[:, 1] > 0
    p_bis = bis(y[pos, 0], y[pos, 1])
    p_cf = map_closed(y[pos, 0], y[pos, 1])
    pos_err = float(np.max(np.linalg.norm(p_bis - p_cf, axis=1)))
    # interior points for kappa
    inner = (lam_a > 0) & (lam_c > 0) & (lam_a + lam_c < 1)
    yi = y[inner]
    yi = yi + 0.0  # copy
    fd = []
    for e in (np.array([delta, 0.0]), np.array([0.0, delta])):
        fp = bis(yi[:, 0] + e[0], yi[:, 1] + e[1])
        fm = bis(yi[:, 0] - e[0], yi[:, 1] - e[1])
        fd.append((fp - fm) / (2 * delta))
    k_bis = np.divide(*singular_values(np.stack(fd, axis=-1)))
    k_cf = np.divide(*singular_values(jacobian_complex_step(yi[:, 0], yi[:, 1])))
    return pos_err, float(np.max(np.abs(k_bis - k_cf))), int(pos.sum()), int(inner.sum())


S_F, M_F, Y1_F, Y2_F, SIG1, SIG2 = kappa_field()
KAP = SIG1 / SIG2
imax = np.unravel_index(np.argmax(KAP), KAP.shape)
KAP_OBS = float(KAP[imax])
POS_ERR, KAP_XERR, N_POS, N_KAP = bisection_crosscheck()
STATS = {
    "kappa_sampled_max": KAP_OBS,
    "kappa_sampled_max_at": {"s": float(S_F[imax]), "m": float(M_F[imax])},
    "kappa_sampled_min": float(KAP.min()),
    "sigma1_sampled_max": float(SIG1.max()),
    "sigma2_sampled_min": float(SIG2.min()),
    "sigma1_sigma2_product_range": [float((SIG1 * SIG2).min()), float((SIG1 * SIG2).max())],
    "J_certified_lower": JAC,
    "grid": "s in linspace(1e-3,1,400) x m in linspace(0,1,401); complex-step derivative of eq:map",
    "certified": {"kappa_upper": KAPPA_UP, "kappa_lower_of_sup": KAPPA_LO, "K_upper": K_UP, "j_lower": J_LOW},
    "crosscheck_vs_verify_bisection": {"max_position_chord": POS_ERR, "n_points": N_POS,
                                        "max_abs_kappa_diff_fd": KAP_XERR, "n_interior_points": N_KAP},
}
# Step 5.5 data validation (fail loudly rather than draw a wrong field)
assert KAP_OBS <= KAPPA_UP, "sampled kappa exceeds the certified bound"
assert KAP_OBS >= KAPPA_LO - 1e-9, "sampled sup kappa below the certified lower end"
assert SIG1.max() <= K_UP and SIG2.min() >= J_LOW
assert np.allclose(SIG1 * SIG2, 4 * math.pi / (15 * SQ3), rtol=1e-9)
assert POS_ERR < 1e-12 and KAP_XERR < 1e-6
(OUTDIR / "data").mkdir(exist_ok=True)
(OUTDIR / "data/fig3_kappa_field_stats.json").write_text(json.dumps(STATS, indent=1))


# ---- panel (a): A4 level-3 sites and true cells ----
def cells_level(a=4, L=3):
    sites, _, _ = verify.independent_sites(a, L)
    sv = SphericalVoronoi(sites, radius=1.0, center=np.zeros(3))
    sv.sort_vertices_of_regions()
    return sites, sv


def tangent_frame(p, ref):
    e1 = ref - (ref @ p) * p
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(p, e1)
    return e1, e2


def arc_points(u, v, n=24):
    t = np.linspace(0, 1, n)
    return verify.slerp(np.broadcast_to(u, (n, 3)), np.broadcast_to(v, (n, 3)), t)


# ----------------------------------------------------------------------------
# Panel functions
# ----------------------------------------------------------------------------
def label_tri(ax, dy=0.05):
    ax.text(0.0, -dy, r"$B$", fontsize=7, ha="center", va="top")
    ax.text(AHAT[0] - 0.03, AHAT[1] + 0.01, r"$A$", fontsize=7, ha="right", va="bottom")
    ax.text(CHAT[0] + 0.03, CHAT[1] + 0.01, r"$C$", fontsize=7, ha="left", va="bottom")


def triangle_outline(ax, **kw):
    P = np.array([[0, 0], AHAT, CHAT])
    ax.add_patch(Polygon(P, closed=True, fill=False, **kw))


def draw_caps(ax):
    L = 3
    h = 2.0 ** (-L)
    sites, sv = cells_level(4, L)
    pts, faces = verify.independent_seed()
    b, a_, c_ = pts[faces[0]]
    centre = verify.normalize(b + a_ + c_)
    ip = int(np.argmax(sites @ centre))
    p = sites[ip]
    assert len(sv.regions[ip]) == 6
    e1, e2 = tangent_frame(p, b)

    def proj(X):
        X = np.atleast_2d(X)
        return np.stack([-(X @ e2), -(X @ e1)], axis=-1) / h

    dist = np.arccos(np.clip(sites @ p, -1, 1))
    near = np.flatnonzero(dist < 2.2 * h)
    # clip the drawing to its frame so that the key to the right stays clear
    frame = Rectangle((-1.15, -1.32), 2.30, 2.52, transform=ax.transData, fc="none", ec="none")
    ax.add_patch(frame)
    for k in near:
        reg = sv.vertices[sv.regions[k]]
        poly = np.concatenate([arc_points(reg[i], reg[(i + 1) % len(reg)]) for i in range(len(reg))])
        xy = proj(poly)
        if k == ip:
            ax.add_patch(Polygon(xy, closed=True, fc="#D1E5F0", ec=C_CELL, lw=1.2, zorder=2))
        else:
            pg = ax.add_patch(Polygon(xy, closed=True, fc="none", ec=GREY, lw=0.45, zorder=1))
            pg.set_clip_path(frame)
            pg.set_in_layout(False)
    nb = [k for k in near if k != ip]
    first = [k for _, k in sorted(zip(dist[nb], nb))[:6]]
    for k in first:
        q = proj(sites[k])[0]
        ax.plot([0, q[0]], [0, q[1]], color="#777777", lw=0.5, ls=(0, (2, 1.5)), zorder=3)
    xy_nb = proj(sites[nb])
    keep = (np.abs(xy_nb[:, 0]) < 1.12) & (np.abs(xy_nb[:, 1] + 0.06) < 1.22)
    ax.scatter(xy_nb[keep, 0], xy_nb[keep, 1], s=5, color=BLACK, lw=0, zorder=4)
    # caps: orthographic projection about p maps a cap of radius rho to a circle of radius sin(rho)
    r_in = math.sin(J_LOW * h / 2) / h
    r_out = math.sin(K_UP * h / SQ3) / h
    ax.add_patch(Circle((0, 0), r_in, fc=C_CELL, alpha=0.28, ec=C_CELL, lw=0.8, zorder=5))
    ax.add_patch(Circle((0, 0), r_out, fc="none", ec=C_BOUND, lw=1.0, ls=(0, (3, 1.5)), zorder=5))
    t_in, t_out = math.radians(200), math.radians(-35)
    ax.plot([0, r_in * math.cos(t_in)], [0, r_in * math.sin(t_in)], color=C_CELL, lw=0.8, zorder=6)
    ax.plot([0, r_out * math.cos(t_out)], [0, r_out * math.sin(t_out)], color=C_BOUND, lw=0.8, zorder=6)
    ax.scatter([0], [0], s=10, color=BLACK, lw=0, zorder=7)
    ax.text(0.04, 0.05, r"$p$", fontsize=7.5, ha="left", va="bottom", zorder=8)
    WB = dict(fc="white", ec="none", pad=0.6, alpha=0.9)
    ax.annotate(r"$c_-h_L/2$", xy=(0.6 * r_in * math.cos(t_in), 0.6 * r_in * math.sin(t_in)),
                xytext=(-0.80, -0.80), fontsize=TXTM, color=C_CELL, ha="center", va="center", bbox=WB,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=C_CELL, shrinkA=1, shrinkB=0), zorder=9)
    ax.annotate(r"$c_+h_L/\sqrt{3}$", xy=(0.75 * r_out * math.cos(t_out), 0.75 * r_out * math.sin(t_out)),
                xytext=(0.80, -0.80), fontsize=TXTM, color=C_BOUND, ha="center", va="center", bbox=WB,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=C_BOUND, shrinkA=1, shrinkB=0), zorder=9)
    q = proj(sites[first[0]])[0]
    for k in first:
        qq = proj(sites[k])[0]
        if qq[1] > 0.3 and qq[0] > 0:
            q = qq
    ax.text(q[0] * 0.62 + 0.06, q[1] * 0.62 + 0.02, r"$\geq c_-h_L$", fontsize=TXTM, color="#444444",
            ha="left", va="bottom", zorder=8, bbox=WB)
    # key outside the drawing: symbol and text, so the objects are not told apart by colour alone
    kx, ky, dy = 1.30, 0.80, 0.33
    ax.add_patch(Rectangle((kx, ky - 0.08), 0.22, 0.16, fc="#D1E5F0", ec=C_CELL, lw=1.2, zorder=9,
                           clip_on=False))
    ax.text(kx + 0.32, ky, r"true cell $V_{L,p}$", fontsize=TXTM, ha="left", va="center", clip_on=False)
    ax.add_patch(Circle((kx + 0.11, ky - dy), 0.09, fc=C_CELL, alpha=0.28, ec=C_CELL, lw=0.8, clip_on=False))
    ax.text(kx + 0.32, ky - dy, "inner cap", fontsize=TXT, ha="left", va="center", clip_on=False)
    ax.add_patch(Circle((kx + 0.11, ky - 2 * dy), 0.09, fc="none", ec=C_BOUND, lw=1.0, ls=(0, (2, 1)),
                        clip_on=False))
    ax.text(kx + 0.32, ky - 2 * dy, "outer cap", fontsize=TXT, ha="left", va="center", clip_on=False)
    ax.plot([kx, kx + 0.22], [ky - 3 * dy] * 2, color="#777777", lw=0.5, ls=(0, (2, 1.5)), clip_on=False)
    ax.text(kx + 0.32, ky - 3 * dy, "to the six\nnearest sites", fontsize=TXT, ha="left", va="center",
            clip_on=False, linespacing=1.1)
    ax.text(kx, 1.12, r"$a=4$, $L=3$", fontsize=TXT, ha="left", va="center", color="#444444")
    ax.plot([0.55, 1.05], [-1.10, -1.10], color=BLACK, lw=0.9, solid_capstyle="butt", zorder=9)
    ax.text(0.80, -1.14, r"$h_L/2$", fontsize=TXTM, ha="center", va="top", bbox=WB, zorder=9)
    ax.set_xlim(-1.15, 2.30)
    ax.set_ylim(-1.32, 1.20)
    ax.set_aspect("equal")
    ax.axis("off")
    reg = sv.vertices[sv.regions[ip]]
    circum = float(np.max(np.arccos(np.clip(reg @ p, -1, 1)))) / h
    inrad = float(dist[first[0]] / 2) / h      # half the nearest-neighbour distance
    assert r_in <= inrad and circum <= r_out
    return {"site_index": ip, "level": L, "aperture": 4, "cell_inradius_over_h": inrad,
            "cell_circumradius_over_h": circum, "inner_cap_over_h": r_in, "outer_cap_over_h": r_out}


def draw_kappa(ax, cax):
    cmap = LinearSegmentedColormap.from_list("seq", SEQUENTIAL)
    vmin, vmax = 1.05, 1.30
    pm = ax.pcolormesh(Y1_F, Y2_F, KAP, cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud",
                       rasterized=True, zorder=1)
    cs = ax.contour(Y1_F, Y2_F, KAP, levels=[1.10, 1.15, 1.20], colors="#333333",
                    linewidths=0.4, zorder=2)
    ax.clabel(cs, fmt="%.2f", fontsize=6.5, inline=True, inline_spacing=2,
              manual=[(-0.30, 0.78), (0.0, 0.58), (0.0, 0.16)])
    triangle_outline(ax, ec=BLACK, lw=0.7, zorder=3)
    ax.scatter([Y1_F[imax]], [Y2_F[imax]], marker="^", s=16, color=C_BOUND, ec="white", lw=0.3,
               zorder=4, clip_on=False)
    label_tri(ax)
    # horizontal colour bar under the triangle
    cb = plt.colorbar(pm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7, width=0.4, length=2, pad=1)
    cb.set_ticks([1.05, 1.10, 1.15, 1.20, 1.25, 1.30])
    cb.ax.axvline(KAPPA_UP, color=C_BOUND, lw=1.4)
    cb.ax.axvline(KAP_OBS, color=BLACK, lw=0.8)
    cb.set_label(r"anisotropy $\kappa=\sigma_1/\sigma_2$", fontsize=TXTM, labelpad=2)
    # annotations to the right of the triangle
    ax.text(0.60, 0.66, "certified\n" + r"$\kappa\leq$" + f"{KAPPA_UP:.6f}\n" + r"$(<\sqrt{3})$" +
            "\nred line on bar", fontsize=TXT, color=C_BOUND, ha="left", va="center", linespacing=1.15)
    ax.text(0.60, 0.20, "sampled max\n" + f"{KAP_OBS:.4f}\nblack line on bar", fontsize=TXT,
            color=BLACK, ha="left", va="center", linespacing=1.15)
    ax.annotate("", xy=(Y1_F[imax] + 0.02, Y2_F[imax] + 0.005), xytext=(0.58, 0.20),
                arrowprops=dict(arrowstyle="-", lw=0.5, color=BLACK, shrinkA=0, shrinkB=2))
    ax.set_xlim(-0.56, 1.25)
    ax.set_ylim(-0.10, 1.02)
    ax.set_aspect("equal")
    ax.axis("off")


def m_of_u(u):
    return 0.5 + (u - math.asin(T0 * math.sin(u))) / A0


def ref_point(s, m):
    return s * ((1 - m) * AHAT + m * CHAT)


def lattice_triangles(n):
    """Elementary triangles of the level with h = 1/n inside the root, as (row, vertices)."""
    def P(r, k):
        return ref_point(r / n, k / r if r else 0.0)
    out = []
    for r in range(n):
        for k in range(r + 1):
            out.append((r, [P(r, k), P(r + 1, k), P(r + 1, k + 1)]))
        for k in range(r):
            out.append((r, [P(r, k), P(r, k + 1), P(r + 1, k + 1)]))
    return out


BOX_STEP_S, BOX_STEP_U = 4, 8   # draw every 4th row (s) and every 8th column (u) of the 32 x 96 boxes


def draw_regimes(ax):
    L = 4
    n = 2 ** L
    tris = lattice_triangles(n)
    assert len(tris) == n * n
    n_cone = 0
    for r, tri in tris:
        cone = r < K0
        n_cone += cone
        ax.add_patch(Polygon(tri, closed=True, fc=C_CONE if cone else C_CELL,
                             alpha=0.55 if cone else 0.18, ec="none", zorder=1))
        ax.add_patch(Polygon(tri, closed=True, fill=False, ec="white", lw=0.4, zorder=2))
    assert n_cone == N_CONE
    ms = [m_of_u(j * (math.pi / 5) / NU) for j in range(NU + 1)]
    assert abs(ms[0] - 0.5) < 1e-15 and abs(ms[-1] - 1.0) < 1e-12
    box_col = "#4D4D4D"
    # subset of the box edges: s = i/NS, i = 4, 8, ..., 32, and u = j pi/(5 NU), j = 0, 8, ..., 96
    for i in range(BOX_STEP_S, NS + 1, BOX_STEP_S):
        P0, P1 = ref_point(i / NS, 0.5), ref_point(i / NS, 1.0)
        ax.plot([P0[0], P1[0]], [P0[1], P1[1]], color=box_col, lw=0.3, alpha=0.7, zorder=3)
    for mm in ms[::BOX_STEP_U]:
        D = ref_point(1.0, mm)
        ax.plot([0, D[0]], [0, D[1]], color=box_col, lw=0.3, alpha=0.7, zorder=3)
    P0, P1 = ref_point(K0 / n, 0.0), ref_point(K0 / n, 1.0)
    ax.plot([P0[0], P1[0]], [P0[1], P1[1]], color=BLACK, lw=0.8, zorder=4)
    ax.text(P0[0] - 0.02, P0[1] + 0.005, r"$s=5h$", fontsize=TXT, ha="right", va="center")
    triangle_outline(ax, ec=BLACK, lw=0.7, zorder=4)
    ax.plot([0, 0], [0, SQ3 / 2], color=BLACK, lw=0.4, ls=(0, (2, 2)), zorder=4)
    label_tri(ax)
    ax.text(-0.22, 0.58, "outer region\n" + f"rows $\\geq{K0}$, all $L$", fontsize=TXT, ha="center",
            va="center", color=C_CELL, zorder=6, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
    ax.text(-0.25, 0.92, f"triangles of $\\mathcal{{K}}_{L}$\n($h=1/{n}$)", fontsize=TXTM, ha="center", va="bottom",
            color="#333333", linespacing=1.1)
    ax.text(0.50, 0.80, f"{NS}" + r"$\times$" + f"{NU} interval\nboxes, half-root\n(every 4th row and\n8th column drawn)",
            fontsize=TXT, ha="left", va="top", color="#333333", linespacing=1.1)
    ax.annotate(f"inner cone\n{N_CONE} triangles,\n$L\\geq{W0}$", xy=(-0.06, 0.16), xytext=(-0.70, 0.07),
                fontsize=TXT, ha="left", va="center", color="#9A5B00", linespacing=1.1,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#9A5B00", shrinkA=1, shrinkB=0))
    sc = 0.15
    for idx, LL in enumerate(range(W0)):
        off = np.array([0.66 + idx * 0.19, 0.26])
        for _, tri in lattice_triangles(2 ** LL):
            ax.add_patch(Polygon(off + sc * np.asarray(tri), closed=True, fc=C_FINITE, alpha=0.28,
                                 ec=C_FINITE, lw=0.35, zorder=2))
        ax.text(off[0], off[1] - 0.025, f"$L={LL}$", fontsize=TXT, ha="center", va="top", color=C_FINITE)
    ax.text(0.85, 0.13, f"$L=0$–{W0 - 1}:\nchecked directly", fontsize=TXT,
            ha="center", va="top", color=C_FINITE, linespacing=1.1)
    ax.set_xlim(-0.70, 1.12)
    ax.set_ylim(-0.10, 1.10)
    ax.set_aspect("equal")
    ax.axis("off")


def thales_config():
    """A concrete pair of acute flat triangles pqr, qps with vertices on the unit sphere.

    The triangles are much larger than grid triangles so that the angles are visible; the
    construction in the proof of lem:acute does not depend on size."""
    al = 0.42
    p = np.array([0.0, -math.sin(al), math.cos(al)])
    q = np.array([0.0, math.sin(al), math.cos(al)])
    r = verify.normalize(np.array([0.95, 0.12, 0.62]))
    s = verify.normalize(np.array([-0.85, -0.10, 0.80]))

    def circumcentre(a, b, c):
        nrm = np.cross(b - a, c - a)
        return (nrm @ a) / (nrm @ nrm) * nrm

    def acute(a, b, c):
        return all((y - x) @ (z - x) > 0 for x, y, z in ((a, b, c), (b, c, a), (c, a, b)))

    f1, f2 = circumcentre(p, q, r), circumcentre(q, p, s)
    m = (p + q) / 2
    assert acute(p, q, r) and acute(q, p, s)
    assert np.linalg.det(np.stack([p, q, r])) * np.linalg.det(np.stack([q, p, s])) > 0
    for f in (f1, f2):
        assert abs(f @ (p - q)) < 1e-12                                          # in beta
        assert abs(np.linalg.norm(f - m / 2) - np.linalg.norm(m) / 2) < 1e-12   # on Gamma
    n1 = np.cross(q - p, r - p)
    assert (n1 @ s - n1 @ p) * (n1 @ np.zeros(3) - n1 @ p) > 0   # s on the O side of plane pqr
    return p, q, r, s, m, f1, f2


def section_exit(a, b, c, normal_beta):
    for u, v in ((a, c), (b, c)):
        du, dv = u @ normal_beta, v @ normal_beta
        if du * dv < 0:
            t = du / (du - dv)
            return u + t * (v - u)
    raise RuntimeError("no crossing")


def right_angle(ax, corner, d1, d2, size, **kw):
    d1 = d1 / np.linalg.norm(d1)
    d2 = d2 / np.linalg.norm(d2)
    P = np.array([corner + size * d1, corner + size * (d1 + d2), corner + size * d2])
    ax.plot(P[:, 0], P[:, 1], **kw)


def draw_thales(ax, ax_in):
    p, q, r, s, m, f1, f2 = thales_config()
    nb = (p - q) / np.linalg.norm(p - q)
    ez = m / np.linalg.norm(m)
    ex = np.cross(nb, ez)
    if (r @ ex) < 0:
        ex = -ex

    def B(X):
        return np.array([X @ ex, X @ ez])

    O2, m2, f12, f22 = B(np.zeros(3)), B(m), B(f1), B(f2)
    e1 = B(section_exit(p, q, r, nb))
    e2 = B(section_exit(q, p, s, nb))
    th = np.linspace(0.30 * math.pi, 0.70 * math.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color=GREY, lw=0.5, zorder=1)
    ax.text(math.cos(0.70 * math.pi) - 0.02, math.sin(0.70 * math.pi) + 0.02, r"$\mathbb{S}^2$",
            fontsize=TXTM, color="#777777", ha="right", va="bottom")
    rad = np.linalg.norm(m2) / 2
    ax.add_patch(Circle(m2 / 2, rad, fc="none", ec=C_THALES, lw=0.9, zorder=2))
    ax.plot([O2[0], m2[0]], [O2[1], m2[1]], color=C_THALES, lw=0.5, ls=(0, (2, 1.5)), zorder=2)
    ax.plot([m2[0], e1[0]], [m2[1], e1[1]], color=C_CELL, lw=1.5, solid_capstyle="round", zorder=3)
    ax.plot([m2[0], e2[0]], [m2[1], e2[1]], color=C_CELL, lw=1.5, solid_capstyle="round", zorder=3)
    d = (m2 - f12) / np.linalg.norm(m2 - f12)
    ext = m2 + 0.36 * d
    ax.plot([m2[0], ext[0]], [m2[1], ext[1]], color=C_CELL, lw=0.5, ls=(0, (3, 2)), zorder=3)
    ax.text(ext[0] - 0.02, ext[1], r"$\Pi_1$", fontsize=TXTM, color=C_CELL, ha="right", va="center")
    for f in (f12, f22):
        ax.plot([O2[0], f[0]], [O2[1], f[1]], color="#555555", lw=0.5, zorder=2)
        right_angle(ax, f, O2 - f, m2 - f, 0.05, color="#555555", lw=0.5, zorder=4)
    ax.scatter([O2[0], m2[0], f12[0], f22[0]], [O2[1], m2[1], f12[1], f22[1]], s=9, color=BLACK,
               lw=0, zorder=5)
    ax.text(O2[0], O2[1] - 0.04, r"$O$", fontsize=7, ha="center", va="top")
    ax.text(m2[0] + 0.02, m2[1] + 0.05, r"$m$", fontsize=7, ha="left", va="bottom")
    ax.text(f12[0] - 0.02, f12[1] - 0.06, r"$f_1$", fontsize=TXTM, ha="right", va="top")
    ax.text(f22[0] + 0.02, f22[1] - 0.06, r"$f_2$", fontsize=TXTM, ha="left", va="top")
    ax.text(e1[0] + 0.02, e1[1] - 0.03, r"$pqr$", fontsize=TXT, color=C_CELL, ha="left", va="top")
    ax.text(e2[0] - 0.02, e2[1] - 0.03, r"$qps$", fontsize=TXT, color=C_CELL, ha="right", va="top")
    ax.text(m2[0] / 2 + rad * 0.80, m2[1] / 2 - rad * 0.75, r"$\Gamma$", fontsize=7, color=C_THALES,
            ha="left", va="center")
    a0 = math.atan2((O2 - m2)[1], (O2 - m2)[0])
    for f, rr in ((f12, 0.13), (f22, 0.10)):
        a1 = math.atan2((f - m2)[1], (f - m2)[0])
        tt = np.linspace(a0, a1, 40)
        ax.plot(m2[0] + rr * np.cos(tt), m2[1] + rr * np.sin(tt), color=BLACK, lw=0.5, zorder=4)
    ax.text(0.0, -0.20, r"$\angle Omf_1+\angle Omf_2<\pi$", fontsize=TXTM, ha="center", va="top")
    ax.set_xlim(-0.78, 0.78)
    ax.set_ylim(-0.30, 1.02)
    ax.set_aspect("equal")
    ax.axis("off")

    n1 = np.cross(q - p, r - p)
    n1 /= np.linalg.norm(n1)
    gx = (q - p) / np.linalg.norm(q - p)
    gy = np.cross(n1, gx)

    def G(X):
        return np.array([(X - m) @ gx, (X - m) @ gy])
    P2, Q2, R2, F2 = G(p), G(q), G(r), G(f1)
    rc = np.linalg.norm(P2 - F2)
    ax_in.add_patch(Circle(F2, rc, fc="none", ec=GREY, lw=0.5, zorder=1))
    ax_in.add_patch(Polygon([P2, Q2, R2], closed=True, fc="#D1E5F0", ec=C_CELL, lw=0.8, zorder=2))
    ax_in.plot([0, F2[0]], [0, F2[1]], color="#555555", lw=0.5, zorder=3)
    right_angle(ax_in, np.zeros(2), Q2, F2, 0.06, color="#555555", lw=0.5, zorder=3)
    ax_in.scatter([0, F2[0]], [0, F2[1]], s=7, color=BLACK, lw=0, zorder=4)
    ax_in.text(P2[0] - 0.04, P2[1], r"$p$", fontsize=7, ha="right", va="center")
    ax_in.text(Q2[0] + 0.04, Q2[1], r"$q$", fontsize=7, ha="left", va="center")
    ax_in.text(R2[0], R2[1] + 0.05, r"$r$", fontsize=7, ha="center", va="bottom")
    ax_in.text(-0.04, -0.04, r"$m$", fontsize=7, ha="right", va="top")
    ax_in.text(F2[0] + 0.05, F2[1], r"$f_1$", fontsize=TXTM, ha="left", va="center")
    ax_in.text(F2[0], F2[1] - rc * 1.22, "acute, so $f_1$ is inside", fontsize=TXTM,
               ha="center", va="top", color="#444444")
    lim = rc * 1.08
    ax_in.set_xlim(F2[0] - lim, F2[0] + lim)
    ax_in.set_ylim(F2[1] - lim, F2[1] + lim)
    ax_in.set_aspect("equal")
    ax_in.axis("off")
    ang = [math.degrees(math.acos(((f - m2) @ (O2 - m2)) / np.linalg.norm(f - m2) / np.linalg.norm(O2 - m2)))
           for f in (f12, f22)]
    assert all(0 < x < 90 for x in ang)
    return {"angle_O_m_f1_deg": ang[0], "angle_O_m_f2_deg": ang[1],
            "note": "illustrative configuration, triangles exaggerated; checked acute, same orientation"}


# ----------------------------------------------------------------------------
# Compose: 2 x 2 at the CAGD text width (137 mm = 390 pt), included at 1:1
# ----------------------------------------------------------------------------
FIG_W, FIG_H = 137.0, 86.0     # mm


def add_ax(fig, x, y, w, h, anchor="C"):
    ax = fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])
    ax.set_anchor(anchor)
    return ax


def main():
    fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))
    ax_a = add_ax(fig, 0.5, 45.0, 66.0, 39.0, "W")
    ax_b = add_ax(fig, 70.0, 54.0, 67.0, 30.0, "W")
    cax = add_ax(fig, 71.5, 49.0, 36.0, 2.0)
    ax_c = add_ax(fig, 1.0, 1.0, 66.0, 39.0, "W")
    ax_di = add_ax(fig, 69.0, 15.0, 24.0, 23.0, "C")
    ax_d = add_ax(fig, 94.0, 0.0, 40.0, 39.0, "S")
    info_a = draw_caps(ax_a)
    draw_kappa(ax_b, cax)
    draw_regimes(ax_c)
    info_d = draw_thales(ax_d, ax_di)
    for x, y, lab in ((0.0, FIG_H, "a"), (68.0, FIG_H, "b"), (0.0, 42.5, "c"), (68.0, 42.5, "d")):
        fig.text(x / FIG_W, y / FIG_H, f"({lab})", fontsize=8, fontweight="bold", ha="left", va="top")
    # Fixed canvas (no tight crop): the layout is placed in mm, and clipped cells in (a)
    # would otherwise widen the tight box beyond the 137 mm text width.
    for ext in ("pdf", "png"):
        with mpl.rc_context({"savefig.bbox": "standard"}):
            fig.savefig(str(OUTDIR / f"fig3_bounded.{ext}"), dpi=300)
    STATS["panel_a"] = info_a
    STATS["panel_d"] = info_d
    STATS["panel_c_boxes_drawn"] = {"every_nth_s_line": BOX_STEP_S, "every_nth_u_line": BOX_STEP_U,
                                    "s_lines": NS // BOX_STEP_S, "u_lines": NU // BOX_STEP_U + 1}
    (OUTDIR / "data/fig3_kappa_field_stats.json").write_text(json.dumps(STATS, indent=1))
    print(json.dumps({k: STATS[k] for k in ("kappa_sampled_max", "panel_a", "panel_d")}, indent=1))


if __name__ == "__main__":
    main()
