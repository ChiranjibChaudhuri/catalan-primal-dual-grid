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

import argparse
import hashlib
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "out/figures/paper-study-v1"
STYLE = {"intrinsic": (CATEGORICAL[0], "o", "-"),
         "legacy": (CATEGORICAL[3], "s", "--"), "h3": (CATEGORICAL[5], "^", ":")}
LABEL = {"intrinsic": "Catalan intrinsic", "legacy": "Catalan legacy", "h3": "H3 sites"}


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(ax, letter, title):
    ax.set_title(title, loc="left", pad=8)
    ax.text(-.15, 1.06, letter, transform=ax.transAxes, weight="bold", fontsize=9)


def save(fig, name, caption, counts, inputs):
    OUT.mkdir(parents=True, exist_ok=True)
    save_cns_figure(fig, OUT / name)
    plt.close(fig)
    return {"name": name, "caption": caption, "observations": counts,
            "inputs": {str(p.relative_to(ROOT)): digest(p) for p in inputs},
            "artifacts": {ext: {"path": str((OUT / (name + ext)).relative_to(ROOT)),
                                "sha256": digest(OUT / (name + ext))} for ext in (".pdf", ".png")}}


def defects(data):
    rows = data["populations"]
    assert len(rows) == 104 and all(r["failures"] == 0 and len(r["cells"]) == 12 for r in rows)
    fig, axs = plt.subplots(2, 2, figsize=(183/25.4, 126/25.4), sharex=True, sharey=True)
    for ax, aperture, letter in zip(axs.flat, (3, 4, 7, 13), "abcd"):
        for policy in ("intrinsic", "legacy"):
            r = sorted((r for r in rows if r["aperture"] == aperture and r["policy"] == policy), key=lambda r:r["level"])
            assert [v["level"] for v in r] == list(range(13))
            y = np.array([[c["ratio"] for c in row["cells"]] for row in r])
            assert y.shape == (13, 12) and np.isfinite(y).all() and (y > 0).all()
            color, marker, line = STYLE[policy]
            for j in range(12): ax.plot(range(13), y[:, j], color=color, alpha=.18, linewidth=.6)
            ax.plot(range(13), np.median(y, axis=1), color=color, marker=marker,
                    markersize=2.7, linestyle=line, linewidth=1.1, label=policy.capitalize())
        ax.axhline(1, color=GREY, linewidth=.55, zorder=0)
        ax.set_ylim(.13, 1.08); ax.set_xticks(range(0, 13, 2))
        panel(ax, letter, f"Aperture {aperture}")
    for ax in axs[-1]: ax.set_xlabel("Refinement level")
    for ax in axs[:, 0]: ax.set_ylabel("Pentagon area / mean cell area")
    axs[0, 0].legend(loc="lower left", fontsize=7)
    fig.tight_layout(pad=1.4, w_pad=2)
    return save(fig, "fig1_defect_stability",
        "All twelve pentagons at each level0–12 on paper base refinement4. Thin curves show every pentagon; "
        "bold curves are medians. Coincident curves are retained. Areas are native checked spherical-dual areas, "
        "normalized by4π/N; deep populations are selected defect queries, not complete-global validation. "
        "All104 requested aperture/policy/level populations and1248 pentagon records succeeded.",
        {"populations": 104, "pentagon_records": 1248}, [HERE / "defect-results.json"])


def matched(data):
    records = {r["grid"]:r for r in data["complete"]}
    fig, axs = plt.subplots(1, 2, figsize=(183/25.4, 76/25.4))
    paths = [HERE / "geometry-results.json"]
    for policy in ("intrinsic", "legacy", "h3"):
        name = "h3-r2" if policy == "h3" else f"catalan-a7-r2-{policy}"
        p = HERE / "grids" / (name + ".npz"); paths.append(p)
        with np.load(p, allow_pickle=False) as z: area = z["areas"].copy()
        assert len(area) == 5882 and np.isfinite(area).all() and (area > 0).all()
        color, marker, line = STYLE[policy]
        axs[0].plot(np.sort(area*len(area)/(4*np.pi)), np.arange(1,len(area)+1)/len(area),
                    color=color, linestyle=line, linewidth=1.1, label=LABEL[policy])
        rs = [records["h3-r"+str(r) if policy == "h3" else f"catalan-a7-r{r}-{policy}"] for r in (1,2,3)]
        axs[1].plot([r["N"] for r in rs], [100*r["true_site_voronoi"]["mean_normalized_area"]["cv"] for r in rs],
                    color=color, marker=marker, linestyle=line, linewidth=1.1, markersize=4)
    panel(axs[0], "a", "Complete distributions: N = 5,882")
    panel(axs[1], "b", "Matched counts at three scales")
    axs[0].set_xlabel("Nearest-site Voronoi area / mean"); axs[0].set_ylabel("Cumulative cell fraction")
    axs[0].legend(fontsize=7, loc="upper left")
    axs[1].set_xscale("log"); axs[1].set_xticks([842,5882,41162], ["842","5,882","41,162"])
    axs[1].set_xlabel("Number of cells"); axs[1].set_ylabel("Area coefficient of variation (%)")
    axs[1].set_ylim(bottom=0)
    fig.tight_layout(pad=1.4, w_pad=2)
    return save(fig, "fig2_matched_geometry",
        "Complete nearest-generator spherical Voronoi areas computed independently by SciPy for Catalan A7 "
        "(paper base refinement1) and H3 generator positions. Panel a includes all5882 cells per method. "
        "Panel b includes all three matched populations842/5882/41162. H3 official boundary-polygon areas "
        "are a different geometry and are reported separately in tables. No sampled cells or error bars.",
        {"ecdf_cells_per_method":5882,"cv_populations":9}, paths)


def gc(data):
    rows = data["direct_class_i"]["comparisons"]
    assert len(rows) == 10 and all(r["count_match"] for r in rows)
    keys = [(3,2),(3,4),(4,1),(4,2),(4,3)]
    fig, ax = plt.subplots(figsize=(183/25.4, 65/25.4))
    for policy, delta in (("intrinsic", -.07), ("legacy", .07)):
        y = [next(r["bidirectional_max_chord_distance"] for r in rows if (r["aperture"],r["level"]) == k and r["policy"] == policy) for k in keys]
        assert min(y) > 0
        color, marker, line = STYLE[policy]
        ax.plot(np.arange(5)+delta, y, color=color, marker=marker, linestyle=line,
                linewidth=1.0, markersize=4, label=policy.capitalize())
    ax.axhline(1e-12,color=GREY,linewidth=.7,linestyle=":", label="Declared agreement tolerance")
    ax.set_yscale("log"); ax.set_ylim(1e-17, 1)
    ax.set_xticks(range(5),["A3, level2\nf = 3","A3, level4\nf = 9","A4, level1\nf = 2","A4, level2\nf = 4","A4, level3\nf = 8"])
    ax.set_ylabel("Maximum bidirectional chord distance")
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout(pad=1.5)
    return save(fig, "fig3_direct_gc_equivalence",
        "Bidirectional nearest-point set distance against independently enumerated direct class-I barycentric "
        "lattices on exactly the same exported base. All five intrinsic cases agree within3.19×10⁻¹⁶ chord. "
        "The legacy A4 level1 case also agrees. This finite check supports established GC equivalence; "
        "it neither proves all-aperture equivalence nor establishes a new grid construction.",
        {"comparisons":10,"intrinsic_cases":5}, [HERE / "geometry-results.json"])


def application(data):
    runs = [r for r in data["runs"] if r["status"] == "complete"]
    assert len(runs) == 9 and len({(r["grid"],r["seed"]) for r in runs}) == 9, "application must finish before plotting"
    fig, ax = plt.subplots(figsize=(183/25.4, 73/25.4))
    summaries = {}
    for i, policy in enumerate(("intrinsic", "legacy", "h3")):
        name = "h3-r2" if policy == "h3" else f"catalan-a7-r2-{policy}"
        rs = sorted((r for r in runs if r["grid"] == name),key=lambda r:r["seed"])
        assert [r["seed"] for r in rs] == [11,29,47]
        y = np.array([r["test_hidden_source_rmse_K"] for r in rs])
        color, marker, _ = STYLE[policy]
        ax.scatter(i+np.array([-.09,0,.09]), y, color=color, marker=marker,s=22,zorder=3)
        ax.plot([i,i],[y.min(),y.max()],color=color,linewidth=1)
        ax.plot([i-.16,i+.16],[y.mean(),y.mean()],color=color,linewidth=1.6)
        summaries[name] = {"seeds":[11,29,47],"rmse_K":y.tolist(),"mean":float(y.mean()),"min":float(y.min()),"max":float(y.max())}
    # Baselines are read from the actual completed run artifact, never reconstructed from a figure.
    bases = data["baselines"]
    common = bases["catalan-a7-r2-intrinsic"]["nearest_observed_source"]["test_rmse_K"]
    assert all(b["nearest_observed_source"]["test_rmse_K"] == common for b in bases.values())
    ax.axhline(common,color=BLACK,linestyle=":",linewidth=1,label="Nearest observed source")
    for i, policy in enumerate(("intrinsic", "legacy", "h3")):
        name = "h3-r2" if policy == "h3" else f"catalan-a7-r2-{policy}"
        raw = bases[name]["raw_interpolated_input"]["test_rmse_K"]
        ax.scatter([i],[raw],s=32,marker="_",color=GREY,zorder=4,label="Raw node-input reconstruction" if i==0 else None)
    ax.set_xticks(range(3),[LABEL[p] for p in ("intrinsic","legacy","h3")])
    ax.set_ylabel("Hidden test-source RMSE (K)")
    ax.set_ylim(bottom=0); ax.legend(fontsize=7,loc="lower right")
    fig.tight_layout(pad=1.5)
    return save(fig,"fig4_application",
        "Controlled ERA5 reconstruction with the same457-parameter graph network,5882 sites and training "
        "protocol per grid. Every optimizer seed11/29/47 is shown; horizontal bars are means and vertical "
        "segments are ranges, not confidence intervals. Test years and region are held out, with validation "
        "epoch selection. The common nearest-observed-source baseline and each raw node-input baseline are "
        "retained. This small six-epoch study does not establish grid or model superiority.",
        {"completed_fits":9,"failed_attempts_retained":len(data["runs"])-9,"scores":summaries}, [HERE / "application-results.json"])


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--geometry-only",action="store_true"); args=parser.parse_args()
    geometry = read("geometry-results.json")
    assert not geometry["failures"]
    records=[defects(read("defect-results.json")),matched(geometry),gc(geometry)]
    if not args.geometry_only: records.append(application(read("application-results.json")))
    manifest={"schema":"paper-figures-v1",
              "generator":{"path":Path(__file__).relative_to(ROOT).as_posix(),"sha256":digest(Path(__file__))},
              "environment":{"matplotlib":mpl.__version__,"numpy":np.__version__},
              "style_source":"Academic Figure LineTrend/plot_sweep.py: paired lines and marker encoding; typography/palette/export baselines copied verbatim",
              "inference":"Descriptive complete populations and optimizer repetitions; no p values or confidence-interval claims", "figures":records}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"Exported {len(records)} vector PDFs and PNG previews to {OUT}")


if __name__ == "__main__": main()
