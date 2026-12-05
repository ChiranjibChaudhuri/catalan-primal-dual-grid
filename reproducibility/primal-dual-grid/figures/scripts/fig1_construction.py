# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) orthographic seed globe        -> cross-type inherit (no spherical-mesh asset) -> param inherit
# (b) flat lattice charts (schematic) -> cross-type inherit (schematic, own drawing) -> param inherit
# (c) map schematic, flat -> sphere   -> cross-type inherit (schematic, own drawing) -> param inherit
# (d) orthographic primal/dual globe  -> cross-type inherit (no spherical-mesh asset) -> param inherit
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.
"""Figure 1 (fig:construction): how the Catalan grid is built.

(a) spherical pentakis seed, 12 degree-five and 20 degree-six vertices;
(b) one root face refined once for a = 3, 4, 7, 13 in its flat Eisenstein chart;
(c) the slice-and-dice map M on one root triangle (slices = constant m through
    the apex B, dice = constant s parallel to AC);
(d) great-circle triangulation T_2 and its nearest-site cells, a = 4, level 2.

All geometry: data/analysis/validation/verify.py (imported through geom.py).
Masks for (b): the manuscript's mask appendix (Appendix A), checked below.

Run:  python figures/scripts/fig1_construction.py
Out:  figures/fig1_construction.{pdf,png}, figures/scripts/fig1_construction_data.json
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
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, FancyArrowPatch, Arc
from scipy.spatial import cKDTree
import matplotlib.patheffects as pe

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geom as G  # noqa: E402

# Semantic colors (shared with Figure 2)
PENT = CATEGORICAL[3]          # orange: degree-five vertices / pentagons
HEXV = CATEGORICAL[0]          # blue: degree-six vertices
TRI = CATEGORICAL[0]           # blue: primal triangulation / slices
TRI_LIGHT = CATEGORICAL_EXTENDED[6]  # lighter blue for the triangulation edges in (d)
DICE = CATEGORICAL[4]          # purple: dice lines
CELL = BLACK                   # nearest-site cell boundaries
MASK_FILL = "#C6DBEF"          # own child triangles (tint between SEQUENTIAL[0] and [1])
LIGHT = "#D9D9D9"              # background lattice lines
ROOT_FILL = "#FDE6C4"          # highlighted root triangle (light orange tint)
HILITE = "#BDBDBD"
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]             # equal-area example cells in (c)

MM = 1 / 25.4
FIG_W = 137.0   # CAGD text width (elsarticle preprint, 390 pt); included at 1:1
FIG_H = 97.0
OMEGA = G.OMEGA

# ----------------------------------------------------------------------------
# Masks (manuscript Appendix A), barycentric columns (b0, b1, b2)
# ----------------------------------------------------------------------------
F = Fraction


def rho(b, e):
    """(rho_e b)_i = b_{i-e}."""
    return tuple(b[(i - e) % 3] for i in range(3))


def E(i):
    return tuple(F(int(i == k)) for k in range(3))


def v(*xs, d=1):
    return tuple(F(x, d) for x in xs)


def masks(a):
    out = []
    if a == 3:
        for e in range(3):
            out.append((E(e), rho(v(2, 2, -1, d=3), e), v(1, 1, 1, d=3)))
    elif a == 4:
        p01, p12, p20 = v(1, 1, 0, d=2), v(0, 1, 1, d=2), v(1, 0, 1, d=2)
        out = [(E(0), p01, p20), (p01, E(1), p12), (p20, p12, E(2)), (p01, p12, p20)]
    elif a == 7:
        for e in range(3):
            f, t, q = rho(v(4, 1, 2, d=7), e), rho(v(2, 4, 1, d=7), e), rho(v(5, 3, -1, d=7), e)
            out += [(E(e), q, f), (f, q, t)]
        out.append((v(1, 2, 4, d=7), v(4, 1, 2, d=7), v(2, 4, 1, d=7)))
    elif a == 13:
        w = [v(9, 1, 3, d=13), v(5, 2, 6, d=13), v(1, 3, 9, d=13),
             v(6, 5, 2, d=13), v(2, 6, 5, d=13), v(3, 9, 1, d=13)]
        out = [(w[4], w[1], w[3]), (w[2], w[1], w[4]), (w[5], w[4], w[3]), (w[0], w[3], w[1])]
        for e in range(3):
            f, m, t = rho(v(9, 1, 3, d=13), e), rho(v(6, 5, 2, d=13), e), rho(v(3, 9, 1, d=13), e)
            q, r = rho(v(10, 4, -1, d=13), e), rho(v(7, 8, -2, d=13), e)
            out += [(E(e), q, f), (f, q, m), (m, r, t)]
    assert len(out) == a
    return out


def zc(b):
    """Complex chart coordinate z(b) = b1 + omega b2 (eq. bary)."""
    return float(b[1]) + OMEGA * float(b[2])


def check_masks(a):
    """Similarity, orientation and lattice membership of every mask (as in app:masks)."""
    p, q = G.ALPHA[a]
    res = []
    for c in masks(a):
        assert all(sum(col) == 1 for col in c)
        d = (c[1][1] - c[0][1], c[1][2] - c[0][2])
        e = (c[2][1] - c[0][1], c[2][2] - c[0][2])
        sim = e == (-d[1], d[0] + d[1]) and d[0] ** 2 + d[0] * d[1] + d[1] ** 2 == F(1, a)
        # alpha * z(c) in Lambda: alpha=(p,q) acts on (x, y) in basis (1, omega) by [[p,-q],[q,p+q]]
        lat = all(((p * col[1] - q * col[2]).denominator == 1 and (q * col[1] + (p + q) * col[2]).denominator == 1)
                  for col in c)
        res.append(bool(sim and lat))
    return all(res)


# ----------------------------------------------------------------------------
# Panel helpers
# ----------------------------------------------------------------------------
def panel_label(fig, x_mm, y_mm, s):
    fig.text(x_mm / FIG_W, y_mm / FIG_H, s, fontsize=8, fontweight="bold", va="top", ha="left")


def add_ax(fig, x, y, w, h):
    return fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])


def draw_seed(ax, R, root_face, labels, data):
    pts, faces, edges = G.seed_edges()
    deg = np.bincount(faces.ravel(), minlength=32)
    G.draw_disk(ax, face="#F7F7F7")
    # highlighted root triangle (same face as panel c)
    tri = [pts[i] for i in root_face]
    polys, _ = G.visible_polygons([np.array(tri)], R, per_edge=24)
    for pl in polys:
        ax.add_patch(Polygon(pl, closed=True, facecolor=ROOT_FILL, edgecolor="none", zorder=1))
    lines = G.visible_arcs([(pts[i], pts[j]) for i, j in edges], R, n=24)
    ax.add_collection(LineCollection(lines, colors="#555555", linewidths=0.55, zorder=2))
    q = G.project(pts, R)
    vis = q[:, 2] > 0.02
    d5, d6 = vis & (deg == 5), vis & (deg == 6)
    ax.plot(q[d6, 0], q[d6, 1], ls="none", marker="h", ms=4.6, mfc=HEXV, mec="white", mew=0.4, zorder=4)
    ax.plot(q[d5, 0], q[d5, 1], ls="none", marker="p", ms=5.4, mfc=PENT, mec=BLACK, mew=0.4, zorder=5)
    for name, idx in labels.items():
        p = q[idx]
        cen = G.project(np.mean(tri, axis=0)[None], R)[0]
        dvec = p[:2] - cen[:2]
        dvec = dvec / np.linalg.norm(dvec)
        ax.text(p[0] + 0.11 * dvec[0], p[1] + 0.11 * dvec[1], name, fontsize=7, ha="center", va="center",
                fontstyle="italic", zorder=6, path_effects=HALO)
    G.globe_axes(ax)
    data["seed"] = {"vertices": int(len(pts)), "faces": int(len(faces)), "edges": int(len(edges)),
                    "degree5": int((deg == 5).sum()), "degree6": int((deg == 6).sum())}


def lattice_triangles(a, box):
    """Elementary triangles of alpha^{-1} Lambda whose centroids fall inside box (xmin,xmax,ymin,ymax)."""
    ainv = 1 / G.alpha_complex(a)
    e1, e2 = ainv, ainv * OMEGA
    tris = []
    for m in range(-12, 13):
        for n in range(-12, 13):
            p0 = m * e1 + n * e2
            for t in ((p0, p0 + e1, p0 + e2), (p0 + e1, p0 + e1 + e2, p0 + e2)):
                c = sum(t) / 3
                if box[0] <= c.real <= box[1] and box[2] <= c.imag <= box[3]:
                    tris.append([(z.real, z.imag) for z in t])
    return tris


def lattice_points(a, box):
    ainv = 1 / G.alpha_complex(a)
    out = []
    for m in range(-12, 13):
        for n in range(-12, 13):
            z = m * ainv + n * ainv * OMEGA
            if box[0] - 1e-9 <= z.real <= box[1] + 1e-9 and box[2] - 1e-9 <= z.imag <= box[3] + 1e-9:
                out.append(z)
    return np.array(out)


def in_triangle(z, tri, tol=1e-9):
    a, b, c = tri
    def cross(o, p, q):
        return (p - o).real * (q - o).imag - (p - o).imag * (q - o).real
    d1, d2, d3 = cross(a, b, z), cross(b, c, z), cross(c, a, z)
    return (d1 >= -tol) and (d2 >= -tol) and (d3 >= -tol)


def draw_chart(ax, a, data):
    parent = (0j, 1 + 0j, OMEGA)
    big = (1 - OMEGA, 1 + OMEGA, OMEGA - 1)  # parent + its three edge neighbours, developed flat
    neighbours = [(0j, 1 - OMEGA, 1 + 0j), (1 + 0j, 1 + OMEGA, OMEGA), (OMEGA, OMEGA - 1, 0j)]
    box = (-0.55, 1.55, -0.9, 0.9)
    clip = Polygon([(z.real, z.imag) for z in big], closed=True, transform=ax.transData)
    lc = LineCollection([np.array(t + [t[0]]) for t in lattice_triangles(a, (-0.8, 1.8, -1.1, 1.1))],
                        colors=LIGHT, linewidths=0.4, zorder=1)
    ax.add_collection(lc)
    lc.set_clip_path(clip)
    lc.set_in_layout(False)   # clipped to the developed faces; keep it out of the tight bbox
    for nb in neighbours:
        ax.add_patch(Polygon([(z.real, z.imag) for z in nb], closed=True, fill=False, edgecolor=GREY,
                             lw=0.5, zorder=2))
    mk = [[zc(col) for col in m] for m in masks(a)]
    ax.add_collection(PolyCollection([[(z.real, z.imag) for z in t] for t in mk], facecolors=MASK_FILL,
                                     edgecolors=TRI, linewidths=0.6, zorder=3))
    ax.add_patch(Polygon([(z.real, z.imag) for z in parent], closed=True, fill=False, edgecolor=BLACK,
                         lw=1.0, zorder=4, joinstyle="round"))
    # sites: Lambda (retained) and alpha^{-1}Lambda \ Lambda (born); born sites owned by the parent emphasised
    pts = lattice_points(a, (-0.6, 1.6, -0.95, 0.95))
    pts = np.array([z for z in pts if in_triangle(z, big)])
    yy = pts.imag / OMEGA.imag
    xx = pts.real - yy / 2  # z = xx + yy*omega
    old = (np.abs(yy - np.round(yy)) < 1e-9) & (np.abs(xx - np.round(xx)) < 1e-9)
    own = np.array([in_triangle(z, parent) for z in pts]) & ~old
    other = ~old & ~own
    ax.plot(pts[other].real, pts[other].imag, ls="none", marker="o", ms=1.5, mfc="white", mec=GREY, mew=0.45,
            zorder=5)
    ax.plot(pts[own].real, pts[own].imag, ls="none", marker="o", ms=2.2, mfc=TRI, mec="white", mew=0.3, zorder=6)
    ax.plot(pts[old].real, pts[old].imag, ls="none", marker="o", ms=2.8, mfc=BLACK, mec="white", mew=0.3,
            zorder=7)
    # rotation of the refined lattice: angle between parent edge 0->1 and child edge 0->alpha^{-1}
    ainv = 1 / G.alpha_complex(a)
    ang = np.degrees(np.angle(ainv))
    if abs(ang) > 1e-9:
        ax.add_patch(Arc((0, 0), 0.62, 0.62, theta1=ang, theta2=0, color=ACCENT_RED, lw=0.7, zorder=8))
        ax.annotate("", xy=(ainv.real, ainv.imag), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=ACCENT_RED, lw=0.8, mutation_scale=5,
                                    shrinkA=0, shrinkB=0), zorder=9)
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    chir = "chiral" if a in (7, 13) else "achiral"
    born = int(own.sum())
    ax.set_title(f"$a={a}$\n{ang:+.1f}°, {chir}".replace("+0.0°", "0°").replace("-", "−"),
                 fontsize=7, pad=1.5, linespacing=1.2)
    data.setdefault("charts", {})[str(a)] = {
        "masks_ok": check_masks(a), "rotation_deg": float(ang),
        "born_sites_owned_by_parent_closed_face": born,
        "mask_area_sum_over_parent": float(sum(abs(((t[1] - t[0]).conjugate() * (t[2] - t[0])).imag) / 2
                                               for t in mk) / (np.sqrt(3) / 4)),
    }


def flat_point(s, m):
    ah, ch = np.array([-0.5, np.sqrt(3) / 2]), np.array([0.5, np.sqrt(3) / 2])
    s, m = np.broadcast_arrays(np.asarray(s, float), np.asarray(m, float))
    return s[..., None] * ((1 - m)[..., None] * ah + m[..., None] * ch)


def sphere_point(BAC, s, m):
    s, m = np.broadcast_arrays(np.asarray(s, float).ravel(), np.asarray(m, float).ravel())
    bary = np.stack([1 - s, s * (1 - m), s * m], axis=1)
    return G.inverse_by_area_bisection(BAC, bary)


def polygon_area_sphere(ring):
    c = G.normalize(ring.mean(axis=0))
    nxt = np.roll(ring, -1, axis=0)
    return float(G.spherical_triangle_area(np.broadcast_to(c, ring.shape), ring, nxt).sum())


def draw_map(ax_flat, ax_sph, BAC, Rc, data, fig):
    M_LINES = np.arange(7) / 6           # slices of equal reference area
    S_LINES = np.sqrt(np.arange(1, 6) / 5)  # dice of equal area fraction (s^2 = k/5)
    t = np.linspace(0, 1, 121)
    # --- flat reference triangle ---
    for m in M_LINES:
        xy = flat_point(t, m)
        ax_flat.plot(xy[:, 0], xy[:, 1], color=TRI, lw=0.6 if 0 < m < 1 else 1.0, zorder=3)
    for s in S_LINES:
        xy = flat_point(s, t)
        ax_flat.plot(xy[:, 0], xy[:, 1], color=DICE if s < 1 else TRI, lw=0.6 if s < 1 else 1.0,
                     ls=(0, (3, 1.5)) if s < 1 else "-", zorder=3)
    # two example cells of equal area: slice i in [i/6,(i+1)/6], dice band [s_{j-1}, s_j]
    examples = [(1, 1), (4, 4)]
    s_edges = np.concatenate([[0], S_LINES])
    areas = []
    for (i, j) in examples:
        m0, m1 = M_LINES[i], M_LINES[i + 1]
        s0, s1 = s_edges[j], s_edges[j + 1]
        ss = np.linspace(s0, s1, 40)
        mm = np.linspace(m0, m1, 40)
        boundary = [(ss, np.full_like(ss, m0)), (np.full_like(mm, s1), mm), (ss[::-1], np.full_like(ss, m1)),
                    (np.full_like(mm, s0), mm[::-1])]
        flat = np.concatenate([flat_point(a, b) for a, b in boundary])
        ax_flat.add_patch(Polygon(flat, closed=True, facecolor=HILITE, edgecolor="none", zorder=1))
        sph = np.concatenate([sphere_point(BAC, a, b) for a, b in boundary])
        q = G.project(sph, Rc)
        ax_sph.add_patch(Polygon(q[:, :2], closed=True, facecolor=HILITE, edgecolor="none", zorder=1))
        areas.append(polygon_area_sphere(sph))
    for name, xy, off in (("B", (0, 0), (0, -0.07)), ("A", (-0.5, np.sqrt(3) / 2), (-0.06, 0.05)),
                          ("C", (0.5, np.sqrt(3) / 2), (0.06, 0.05))):
        ax_flat.text(xy[0] + off[0], xy[1] + off[1], name, fontsize=7, fontstyle="italic", ha="center",
                     va="center")
    # m and s direction hints
    ax_flat.annotate("", xy=(0.32, 0.975), xytext=(-0.32, 0.975),
                     arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.5, mutation_scale=5))
    ax_flat.text(0.36, 0.975, "$m$", fontsize=7, ha="left", va="center")
    ax_flat.annotate("", xy=(-0.56, 0.78), xytext=(-0.13, 0.03),
                     arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.5, mutation_scale=5))
    ax_flat.text(-0.41, 0.34, "$s$", fontsize=7, ha="center", va="center")
    ax_flat.set_xlim(-0.63, 0.61)
    ax_flat.set_ylim(-0.13, 1.08)
    ax_flat.set_aspect("equal", adjustable="box")
    ax_flat.axis("off")

    # --- spherical root triangle (orthographic, from outside) ---
    pts, faces, edges = G.seed_edges()
    ctx = G.visible_arcs([(pts[i], pts[j]) for i, j in edges], Rc, n=30)
    ax_sph.add_collection(LineCollection(ctx, colors=LIGHT, linewidths=0.6, zorder=0))
    for m in M_LINES:
        q = G.project(sphere_point(BAC, t, m), Rc)
        ax_sph.plot(q[:, 0], q[:, 1], color=TRI, lw=0.6 if 0 < m < 1 else 1.0, zorder=3)
    for s in S_LINES:
        q = G.project(sphere_point(BAC, s, t), Rc)
        ax_sph.plot(q[:, 0], q[:, 1], color=DICE if s < 1 else TRI, lw=0.6 if s < 1 else 1.0,
                    ls=(0, (3, 1.5)) if s < 1 else "-", zorder=3)
    qv = G.project(np.asarray(BAC), Rc)
    cen = qv[:, :2].mean(axis=0)
    for name, p in zip("BAC", qv):
        d = p[:2] - cen
        d = d / np.linalg.norm(d)
        ax_sph.text(p[0] + 0.045 * d[0], p[1] + 0.045 * d[1], name, fontsize=7, fontstyle="italic", path_effects=HALO,
                    ha="center", va="center")
    # frame: same scale as the triangle, centred
    ext = np.ptp(qv[:, 0])
    half = 0.64 * ext / 1.0
    ymid = (qv[:, 1].min() + qv[:, 1].max()) / 2
    ax_sph.set_xlim(cen[0] - half * 1.03, cen[0] + half * 0.97)
    ax_sph.set_ylim(ymid - half, ymid + half)
    ax_sph.set_aspect("equal", adjustable="box")
    ax_sph.axis("off")
    # slices (constant m) are great-circle arcs through B; dice (constant s < 1) are not
    off = {}
    for m in M_LINES:
        pm = sphere_point(BAC, t[1:], m)
        n = np.cross(BAC[0], pm[-1]); n /= np.linalg.norm(n)
        off[f"slice_m={m:.4f}"] = float(np.degrees(np.abs(np.arcsin(pm @ n)).max()))
    for sv in S_LINES:
        ps = sphere_point(BAC, sv, t)
        n = np.cross(ps[0], ps[-1]); n /= np.linalg.norm(n)
        off[f"dice_s={sv:.4f}"] = float(np.degrees(np.abs(np.arcsin(ps @ n)).max()))
    data["map_max_deviation_from_great_circle_deg"] = off
    data["map_equal_area_cells_sr"] = areas
    data["map_expected_cell_area_sr"] = float(np.pi / 15 / 30)
    data["root_area_sr"] = float(G.spherical_triangle_area(BAC[0], BAC[1], BAC[2]))


def lattice_triangulation(a, level, s):
    """Triangles of K_L (a = 4: all children inside their root) mapped and indexed into s."""
    assert a == 4
    pts, faces = G.independent_seed(False)
    n = 2 ** level
    tree = cKDTree(s)
    tris = []
    for f in faces:
        idx = {}
        ij = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
        bary = np.array([(n - i - j, i, j) for i, j in ij], float) / n
        mapped = G.inverse_by_area_bisection(pts[f], bary)
        d, k = tree.query(mapped)
        assert d.max() < 1e-9
        idx = {key: int(kk) for key, kk in zip(ij, k)}
        for i in range(n):
            for j in range(n - i):
                tris.append((idx[(i, j)], idx[(i + 1, j)], idx[(i, j + 1)]))
                if i + j <= n - 2:
                    tris.append((idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]))
    tris = np.array(tris)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    return tris, np.unique(np.sort(e, axis=1), axis=0)


def draw_dual(ax, R, data):
    a, L = 4, 2
    s = G.sites(a, L)
    tris, edges = lattice_triangulation(a, L, s)
    hull_e, _ = G.hull_edges(s)
    vor, regions = G.voronoi(s)
    deg = np.array([len(r) for r in regions])
    pent = deg == 5
    G.draw_disk(ax, face="#FFFFFF")
    polys, idx = G.visible_polygons(regions, R, per_edge=6)
    fc = np.where(pent[idx], PENT, "none")
    ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors=CELL, linewidths=0.5, zorder=3))
    tl = G.visible_arcs([(s[i], s[j]) for i, j in edges], R, n=6)
    ax.add_collection(LineCollection(tl, colors=TRI_LIGHT, linewidths=0.35, zorder=2))
    q = G.project(s, R)
    vis = q[:, 2] > 0.1  # skip markers on the limb
    ax.plot(q[vis, 0], q[vis, 1], ls="none", marker="o", ms=1.5, mec="none", mfc=TRI, zorder=4)
    G.globe_axes(ax)
    data["dual"] = {"aperture": a, "level": L, "sites": int(len(s)), "triangles": int(len(tris)),
                    "edges": int(len(edges)), "pentagons": int(pent.sum()), "hexagons": int((deg == 6).sum()),
                    "lattice_edges_equal_hull_edges": bool(len(edges) == len(hull_e)
                                                         and (edges == hull_e).all()),
                    "native_export_check": G.raw_check(a, L)}


def main():
    data = {}
    R = G.default_view()
    pts, faces = G.independent_seed(False)
    # Root face for (a) and (c): most front-facing face in the shared view.
    cen = G.normalize(pts[faces].sum(axis=1))
    fi = int(np.argmax(cen @ R[2]))
    f = faces[fi]
    B, X, Y = pts[f]
    Rc = G.view_matrix(cen[fi], up_hint=G.normalize(X + Y) - B)
    # Label A as the vertex on the left in the outside view (the root triangle is isosceles in B).
    if G.project(X[None], Rc)[0, 0] < G.project(Y[None], Rc)[0, 0]:
        iA, iC = f[1], f[2]
    else:
        iA, iC = f[2], f[1]
    BAC = np.array([pts[f[0]], pts[iA], pts[iC]])

    fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))
    # ---------- row 1: (a) seed globe, (b) four aperture charts ----------
    ga = 35.0
    ax_a = add_ax(fig, 2.5, FIG_H - 3.5 - ga, ga, ga)
    draw_seed(ax_a, R, f, {"B": f[0], "A": iA, "C": iC}, data)
    panel_label(fig, 0.0, FIG_H - 0.3, "(a)")
    leg_a = [Line2D([], [], ls="none", marker="p", ms=5.4, mfc=PENT, mec=BLACK, mew=0.4, label="degree 5 (12)"),
             Line2D([], [], ls="none", marker="h", ms=4.6, mfc=HEXV, mec="white", mew=0.4, label="degree 6 (20)")]
    fig.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(0.0, (FIG_H - 3.5 - ga - 0.3) / FIG_H), ncol=2,
               fontsize=7, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.0, borderpad=0.0)

    x0, wch, gap = 42.0, 22.6, 1.0
    hch = wch * 1.8 / 2.1
    ych = FIG_H - 7.5 - hch
    panel_label(fig, x0 - 2.5, FIG_H - 0.3, "(b)")
    for k, a in enumerate((3, 4, 7, 13)):
        ax = add_ax(fig, x0 + k * (wch + gap), ych, wch, hch)
        draw_chart(ax, a, data)
    leg_b = [Patch(facecolor=MASK_FILL, edgecolor=TRI, lw=0.6, label="child triangles of the parent face"),
             Line2D([], [], ls="none", marker="o", ms=2.8, mfc=BLACK, mec="white", label=r"site of $\Lambda$ (kept)"),
             Line2D([], [], ls="none", marker="o", ms=2.2, mfc=TRI, mec="white", label="new site owned by the face"),
             Line2D([], [], ls="none", marker="o", ms=1.5, mfc="white", mec=GREY, label="new site of a neighbor"),
             Line2D([], [], color=ACCENT_RED, lw=0.8, label=r"$0\to\alpha_a^{-1}$ (lattice rotation)")]
    lb = fig.legend(handles=leg_b, loc="upper left", bbox_to_anchor=((x0 - 1.0) / FIG_W, (ych - 0.8) / FIG_H),
                    ncol=2, fontsize=7, handlelength=1.3, handletextpad=0.4, columnspacing=1.0,
                    markerscale=1.4, labelspacing=0.3)
    lb.get_texts()[-1].set_fontsize(7.5)   # label with a superscript

    # ---------- row 2: (c) the map, (d) primal/dual globe ----------
    yrow = 52.0     # top of row 2 (mm)
    panel_label(fig, 0.0, yrow + 0.5, "(c)")
    ax_f = add_ax(fig, 0.5, 8.5, 39.0, 39.0)
    fig.text(20.0 / FIG_W, (yrow - 0.5) / FIG_H, "reference triangle", fontsize=7, ha="center", va="top")
    fig.text(66.0 / FIG_W, (yrow - 0.5) / FIG_H, "spherical root triangle", fontsize=7, ha="center", va="top")
    ax_s = add_ax(fig, 47.0, 8.5, 39.0, 39.0)
    draw_map(ax_f, ax_s, BAC, Rc, data, fig)
    arr = FancyArrowPatch((39.0 / FIG_W, 28.0 / FIG_H), (47.0 / FIG_W, 28.0 / FIG_H),
                          transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=BLACK)
    fig.patches.append(arr)
    fig.text(43.0 / FIG_W, 29.3 / FIG_H, "$M$", fontsize=8, ha="center", va="bottom")
    leg_c = [Line2D([], [], color=TRI, lw=0.6, label=r"slice: $m=k/6$"),
             Line2D([], [], color=DICE, lw=0.6, ls=(0, (3, 1.5)), label=r"dice: $s^2=k/5$"),
             Patch(facecolor=HILITE, edgecolor="none", label="two cells of equal area")]
    fig.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(1.0 / FIG_W, 0.0), ncol=3, fontsize=7.5,
               handlelength=1.5, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1)

    panel_label(fig, 90.0, yrow + 0.5, "(d)")
    gd = 39.0
    ax_d = add_ax(fig, 95.5, 12.0, gd, gd)
    draw_dual(ax_d, R, data)
    leg_d = [Line2D([], [], color=TRI_LIGHT, lw=0.6, marker="o", ms=2.0, mfc=TRI, mec="none",
                    label=r"sites and triangulation $T_2$"),
             Line2D([], [], color=CELL, lw=0.6, label="nearest-site cells"),
             Patch(facecolor=PENT, edgecolor=CELL, lw=0.45, label="pentagon")]
    ld = ax_d.legend(handles=leg_d, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=1, fontsize=7,
                     handlelength=1.4, handletextpad=0.4, labelspacing=0.3, borderaxespad=0.1)
    ld.get_texts()[0].set_fontsize(7.5)   # label with a subscript

    out = G.FIGDIR / "fig1_construction"
    save_cns_figure(fig, str(out))
    (Path(__file__).resolve().parent / "fig1_construction_data.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
