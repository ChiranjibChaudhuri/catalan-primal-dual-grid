"""Asset confirmation: LineTrend/plot_sweep.py (parameter inheritance).

Its production line/marker approach is inherited; all example data are
replaced by the complete measured default populations and timing samples.
Contract: default-v1 figure contract (manuscript material, not included in this repository).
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

from pathlib import Path
import argparse
import hashlib
import json
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/pdf/figures/default-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def panel(ax, letter, title):
    ax.set_title(title, loc="left", pad=9)
    ax.text(-.13, 1.07, letter, transform=ax.transAxes, weight="bold", fontsize=9)


def save(fig, name, caption, statistics, inputs):
    OUT.mkdir(parents=True, exist_ok=True)
    save_cns_figure(fig, OUT/name)
    plt.close(fig)
    return {"name":name, "caption":caption, "statistics":statistics,
        "inputs":{p.relative_to(ROOT).as_posix():digest(p) for p in inputs},
        "artifacts":{ext:{"path":(OUT/(name+ext)).relative_to(ROOT).as_posix(), "sha256":digest(OUT/(name+ext))} for ext in (".pdf", ".png")}}


def geometry():
    source = ROOT/"experiments/primal-dual-v0.9/reference-results.json"
    rows = sorted((r for r in read(source)["records"] if r["aperture"] == 4), key=lambda r:r["level"])
    assert [r["level"] for r in rows] == list(range(5))
    level = np.asarray([r["level"] for r in rows])
    values = np.asarray([[100*r["independent_areas_steradians"]["cv"],
        r["independent_areas_steradians"]["min"]/r["independent_areas_steradians"]["mean"],
        r["independent_areas_steradians"]["max"]/r["independent_areas_steradians"]["mean"]] for r in rows])
    assert np.isfinite(values).all() and (values > 0).all()
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 75/25.4))
    axes[0].plot(level, values[:,0], color=CATEGORICAL[0], marker="o", markersize=3.5, linewidth=1.1)
    axes[0].set_ylabel("Area CV (%)")
    axes[0].set_ylim(0, max(values[:,0])*1.15)
    axes[1].plot(level, values[:,1], color=CATEGORICAL[0], marker="v", markersize=3.5, linewidth=1.1, label="Minimum / mean")
    axes[1].plot(level, values[:,2], color=CATEGORICAL[3], marker="^", markersize=3.5, linewidth=1.1, linestyle="--", label="Maximum / mean")
    axes[1].axhline(1, color=GREY, linestyle=":", linewidth=.65, zorder=0)
    axes[1].set_ylabel("True Voronoi area / mean")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.27), ncol=2, handlelength=1.7, columnspacing=1)
    for ax, letter, title in zip(axes, "ab", ("All-cell variation", "Complete-population extrema")):
        panel(ax, letter, title)
        ax.set_xlabel("Public level")
        ax.set_xticks(level)
        ax.set_xlim(-.15, 4.15)
    fig.subplots_adjust(left=.09, right=.99, top=.84, bottom=.27, wspace=.39)
    caption = ("Default A4 geometry, complete independent true-Voronoi populations. "
        "(a) Population CV (standard deviation/mean, in percent) is not monotone at the first two levels. "
        "(b) The minimum and maximum normalized areas retain every cell, including all twelve pentagons per level. "
        "Levels 0--4 contain 32, 122, 482, 1,922 and 7,682 cells. Points are deterministic whole-population summaries; "
        "lines guide the eye. No error bars, inferential tests or confidence intervals apply. "
        "Source: preserved experiments/primal-dual-v0.9/reference-results.json; all five default records are shown.")
    return save(fig, "fig1_default_geometry", caption,
        {"n_definition":"All cells in each complete default level; no sampling", "cell_counts":[r["count"] for r in rows],
         "center":"Population mean in denominator", "spread":"Population SD for CV; all-cell extrema in panel b",
         "test":"None; deterministic complete populations", "multiple_comparison":"Not applicable",
         "columns":["independent_areas_steradians.cv", "min/mean", "max/mean"]}, [source])


def cpu():
    study = ROOT/"experiments/default-performance-v1"
    sources = []
    records = {}
    for session in ("baseline2", "optimized1"):
        for engine in ("native-a4", "native-a3", "dggal"):
            path = study/"raw"/f"measure-{session}-{engine}-whole.jsonl"
            sources.append(path)
            records[session,engine] = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 84/25.4), sharey=True)
    series = (("baseline2", "Full baseline", CATEGORICAL[0], "o", -.10),
              ("optimized1", "Full prepared", CATEGORICAL[3], "s", .10))
    total_samples = 0
    for ax, geometry_kind, letter in zip(axes, ("centers", "polygons"), "ab"):
        categories = (("native-a4", f"{geometry_kind}_wgs84_fresh_query", "A4\nfresh"),
            ("native-a4", f"{geometry_kind}_wgs84_reused_query", "A4\nreused"),
            ("native-a3", f"{geometry_kind}_wgs84_reused_query", "A3\nreused"),
            ("dggal", f"{geometry_kind}_wgs84_reused_grid", "IVEA\nwrapper"),
            ("dggal", f"{geometry_kind}_wgs84_direct_cffi_reused_buffers", "IVEA\nCFFI"))
        for session, label, color, marker, offset in series:
            for index, (engine, operation, _) in enumerate(categories):
                rows = [r for r in records[session,engine] if r.get("operation") == operation and not r.get("warmup")]
                assert len(rows) == 7 and all(r["status"] == "ok" for r in rows)
                y = np.asarray([r["elapsed_ns"]/r["count"] for r in rows])
                assert np.isfinite(y).all() and (y > 0).all()
                xpos = index+offset
                ax.scatter(xpos+np.linspace(-.035,.035,len(y)), y, s=9, marker=marker, color=color,
                           alpha=.7, linewidths=0, label=label if index == 0 else None)
                ax.plot([xpos-.065,xpos+.065], [np.median(y)]*2, color=color, linewidth=1.3)
                total_samples += len(rows)
        panel(ax, letter, geometry_kind.capitalize()+" in WGS84")
        ax.set_xticks(range(len(categories)), [c[2] for c in categories])
        ax.set_xlim(-.5,len(categories)-.5)
        ax.set_yscale("log")
        # Mathtext superscripts are 0.7x tick size; retain >=5pt after the
        # manuscript's width reduction as well as in the vector master.
        ax.tick_params(axis="both",which="major",labelsize=8)
        ax.tick_params(axis="y", which="minor", left=False)
    axes[0].set_ylabel("API time per cell (ns; log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.53,.005), ncol=2)
    fig.subplots_adjust(left=.09,right=.99,top=.84,bottom=.27,wspace=.14)
    caption = ("Whole-grid CPU center and polygon API scopes, with all seven retained samples in each of two full sessions "
        "(140 plotted observations; bars are sample medians). A4 is the 7,682-cell default; the A3 control and IVEA3H each have "
        "7,292 cells. Fresh/reused native queries, DGGAL public wrappers, and reused-buffer direct CFFI are explicitly distinct. "
        "Baseline and prepared-frame full sessions are not a randomized paired experiment; the separate same-window paired "
        "runs and every other operation remain in the complete CPU CSV. The ordinate divides each batch by its actual cell count. "
        "Different geometry, binding, cache state and OS-managed clocks remain. No points were removed and no inferential interval "
        "or universal speedup is claimed. Source: experiments/default-performance-v1/raw/measure-{baseline2,optimized1}-*.jsonl.")
    assert total_samples == 140
    return save(fig, "fig2_default_cpu_scopes", caption,
        {"n_definition":"Seven retained synchronized host batch timings per scope/session; two warmups excluded by protocol",
         "plotted_observations":total_samples, "center":"Sample median horizontal bars", "spread":"All individual samples shown",
         "test":"None; descriptive host timings", "multiple_comparison":"Not applicable; no significance claim",
         "columns":["elapsed_ns/count"], "scope":"Only whole WGS84 center/polygon scopes; all 444 groups remain in CSV"}, sources)


def gpu():
    study = ROOT/"experiments/gpu-matched-v1"
    source = study/"summary.json"
    summary = read(source)
    paths = sorted((study/"results").glob("*.json"))
    records = {}
    for path in paths:
        record = read(path)
        records[record["case"],record["op"],record["channels"],record["session"],record["engine"]] = record
    styles = {"mean":(CATEGORICAL[0],"o","Mean"),
              "neighbor":(CATEGORICAL[1],"s","Ordered neighbor"),
              "composition":(CATEGORICAL[2],"D","Composition"),
              "laplacian":(CATEGORICAL[3],"^","Laplacian FP32"),
              "laplacian64":(CATEGORICAL[4],"v","Laplacian FP64")}
    fig, axes = plt.subplots(1,3,figsize=(183/25.4,83/25.4))
    comparisons = 0
    retained_timings = 0
    for ax, scope, letter, title in zip(axes,("forward","vjp","update"),"abc",("Forward","Forward + VJP","SGD update only")):
        limits = []
        for row in summary["rows"]:
            if row["scope"] != scope:
                continue
            key = (row["case"],row["operator"],row["channels"],row["session"])
            tiny, torch = records[key+("tinygrad",)], records[key+("torch",)]
            tx = tiny["timings"][scope+"_tinyjit"]
            assert len(tx["samples_ms"]) == 20
            x = float(np.median(tx["samples_ms"]))
            retained_timings += len(tx["samples_ms"])
            color, marker, _ = styles[row["operator"]]
            for mode, filled in (("cuda_graph",True),("eager",False)):
                timing = torch.get("timings",{}).get(scope+"_"+mode)
                if timing is None:
                    continue
                assert len(timing["samples_ms"]) == 20
                y = float(np.median(timing["samples_ms"]))
                assert np.isfinite([x,y]).all() and x > 0 and y > 0
                ax.scatter(x,y,s=15,marker=marker,facecolors=color if filled else "none",
                           edgecolors=color,linewidths=.55,alpha=.8)
                limits.extend([x,y])
                comparisons += 1
                retained_timings += len(timing["samples_ms"])
        if not limits:
            panel(ax,letter,title)
            ax.set_axis_off()
            ax.text(.5,.5,"No valid matched timings\nFailures retained in source records",transform=ax.transAxes,
                    ha="center",va="center",fontsize=7,color=BLACK)
            continue
        lower,upper = min(limits)*.72,max(limits)*1.4
        ax.plot([lower,upper],[lower,upper],color=GREY,linestyle="--",linewidth=.65,zorder=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.tick_params(axis="both",which="major",labelsize=8)
        ax.set_xlim(lower,upper); ax.set_ylim(lower,upper)
        ax.set_xlabel("tinygrad TinyJit (ms)")
        ax.tick_params(axis="both",which="minor",bottom=False,left=False)
        panel(ax,letter,title)
    axes[0].set_ylabel("PyTorch latency (ms)")
    from matplotlib.lines import Line2D
    handles = [Line2D([],[],linestyle="none",marker=m,color=c,markersize=4,label=label) for c,m,label in styles.values()]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.53,.002),ncol=3,handlelength=1,columnspacing=1.2,fontsize=7)
    fig.text(.53,.97,"Filled: PyTorch CUDA graph     Open: PyTorch eager     Dashed: equal latency",ha="center",fontsize=7)
    fig.subplots_adjust(left=.085,right=.99,top=.82,bottom=.31,wspace=.36)
    caption = ("Matched default CUDA matrix, every valid paired operator/shape/session median. Each point summarizes all 20 retained "
        "synchronized host-wall samples; both sessions are shown without outlier removal. Colors/shapes identify operators; "
        "filled points compare PyTorch CUDA graph replay with tinygrad TinyJit and open points retain PyTorch eager separately. "
        "The dashed diagonal means equal measured latency. All points below/above it favor PyTorch/tinygrad respectively for "
        "that scope. Panels separate forward, forward plus the retained forward output and every VJP, and update-only SGD with "
        "precomputed gradients. Parameter-free operators have no update point. FP64 physical-units Laplacian is labeled separately. "
        "Whole levels 2/3/4 and the 128-output L4 patch, C16/C64 variants and both sessions use their actual defined support. "
        f"There are {comparisons} plotted backend comparisons. Missing/failed modes ({len(summary['failed_records'])} retained records) "
        "have no invented latency. Device-event samples, cold/halo costs and distinct memory counters remain in the raw records. "
        "No model-training or accuracy result follows. Revision-1 preliminary gradient-only timings are excluded by protocol. "
        "Source: experiments/gpu-matched-v1/summary.json and every final results/*.json.")
    return save(fig,"fig3_matched_gpu_matrix",caption,
        {"n_definition":"20 retained host-wall samples per engine/mode/scope/shape/session; five warmups excluded by protocol",
         "center":"Median of all 20 samples per point", "spread":"All raw samples/min/max retained in source files; no CI drawn",
         "plotted_backend_comparisons":comparisons,"timings_contributing_to_plotted_medians":retained_timings,
         "test":"None; descriptive repeated timings", "multiple_comparison":"Not applicable; no significance claim",
         "scope":"All successful final paired summary rows; failed/undefined modes are disclosed and not plotted"}, [source]+paths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-gpu", action="store_true",help="Use only after the final revision-2 matrix is complete")
    args = parser.parse_args()
    figures = [geometry(), cpu()]
    if args.include_gpu:
        figures.append(gpu())
    manifest = {"schema":"default-scientific-figures-v1", "figures":figures,
        "script":{"path":Path(__file__).relative_to(ROOT).as_posix(), "sha256":digest(Path(__file__))},
        "contract":"default-v1 figure contract (not included in this repository)",
        "style":{"width_mm":183, "font":"Arial", "preview_dpi":300, "master":"vector PDF"}}
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print("Exported", len(figures), "current default figures")


if __name__ == "__main__":
    main()
