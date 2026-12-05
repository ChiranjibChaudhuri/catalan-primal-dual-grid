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


# The mandated typography/color/export baseline is inserted above this comment.
# Asset scan: LineTrend/plot_sweep.py and BarComparison/plot_comparison_Trajectory.py.
# Their biology metric layouts are incompatible with these grid populations.
# Cross-type parameter inheritance: restrained lines/markers, spines, legends.
import hashlib,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.collections import PolyCollection
from scipy.spatial import SphericalVoronoi

HERE=Path(__file__).resolve().parent;FIG=HERE/'figures';FIG.mkdir(exist_ok=True)
read=lambda name:json.loads((HERE/name).read_text())
SUMMARY=read('summary.json');LEGACY=read('measurements.json');INTRINSIC=read('measurements-intrinsic.json')
COMPLETE=LEGACY['complete']+INTRINSIC['complete'];SAMPLES=LEGACY['samples']+INTRINSIC['samples']
POLICIES={'legacy':(CATEGORICAL[1],'Legacy interpolation','s'),'intrinsic':(CATEGORICAL[0],'Intrinsic charts','o')}
manifest=[]
def save(fig,name,caption):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();outside=[];undrawn=set()
    for ax in fig.axes:
        for axis in [ax.xaxis,ax.yaxis]:
            lo,hi=sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not ax.axison or not lo<=tick.get_loc()<=hi:undrawn.update([tick.label1,tick.label2])
            if not ax.axison:undrawn.update([axis.label,axis.offsetText])
    for text in fig.findobj(mpl.text.Text):
        if text not in undrawn and text.get_visible() and text.get_text():
            b=text.get_window_extent(renderer);w,h=fig.bbox.width,fig.bbox.height
            if b.x0<-.5 or b.y0<-.5 or b.x1>w+.5 or b.y1>h+.5:outside.append(text.get_text())
    assert not outside,(name,outside)
    bbox=mpl.transforms.Bbox.from_bounds(0,0,*fig.get_size_inches())
    for extension in ['pdf','svg','png']:fig.savefig(FIG/f'{name}.{extension}',bbox_inches=bbox,dpi=300)
    (FIG/f'{name}.caption.md').write_text(caption+'\n',encoding='utf-8')
    manifest.append({'name':name,'width_mm':183,'caption':caption,'pdf_sha256':hashlib.sha256((FIG/f'{name}.pdf').read_bytes()).hexdigest()})
    plt.close(fig)
def panels(height=110):
    fig,axes=plt.subplots(2,2,figsize=(183/25.4,height/25.4));fig.subplots_adjust(left=.10,right=.98,bottom=.12,top=.87,wspace=.27,hspace=.48)
    for i,ax in enumerate(axes.flat):ax.text(-.17,1.08,chr(97+i),transform=ax.transAxes,fontweight='bold',fontsize=9)
    return fig,list(axes.flat)
def figure1():
    fig,axes=panels();q5=SUMMARY['asymptotic_regular_pentagon_bound'];c=np.cos(2*np.pi/5)
    factors={3:q5['q5'],4:1,7:(5+4*c)/7,13:(10+6*c)/13}
    for aperture,ax in zip([3,4,7,13],axes):
        ax.axhspan(q5['lower'],q5['upper'],color=GREY,alpha=.17,lw=0)
        for policy,(color,label,marker) in POLICIES.items():
            selected=[x for x in read(f'{policy}-lineage-defects.json')['populations'] if x['aperture']==aperture]
            means=[np.mean([c['ratio'] for c in x['cells'] if c.get('degree')==5]) for x in selected]
            assert all(x.get('errors',0)==0 for x in selected)
            ax.plot([x['level'] for x in selected],means,color=color,label=label,marker=marker,ms=3,lw=1.2)
            if policy=='legacy':ax.plot(np.arange(9),means[0]*factors[aperture]**np.arange(9),color=BLACK,ls=':',lw=.8,label='Planar asymptote')
        ax.set(title=f'Aperture {aperture}',xlabel='Refinement level',ylabel='Pentagon area / ideal',ylim=(.2,1.02),xticks=[0,2,4,6,8])
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.53,.995),fontsize=7)
    save(fig,'fig1_defect_scaling','All twelve pentagons at every level on the paper R4 base. Legacy interpolation contracts relative pentagon area for apertures 3/7/13; intrinsic transport removes that exponential contraction. Dotted curves are planar asymptotic predictions from the measured level-zero ratio, not fitted curves. Gray shading is the conditional intrinsic asymptotic regular-star band; finite-level ratios need not lie inside it. Each marker averages all twelve symmetric pentagons.')
def figure2():
    fig,axes=panels();threshold=np.geomspace(1e-5,1,180)
    for (aperture,level),ax in zip([(3,3),(4,2),(7,2),(13,1)],axes):
        for policy,(color,label,_) in POLICIES.items():
            case=next(x for x in COMPLETE if x['base_refinements']==4 and x['aperture']==aperture and x['level']==level and x['policy']==policy)
            raw=np.loadtxt(HERE/'raw'/case['raw_csv'],delimiter=',',skiprows=1,usecols=2);assert len(raw)==case['all']['n']
            error=np.sort(np.abs(raw-1));survival=(len(error)-np.searchsorted(error,threshold,side='left'))/len(error)
            ax.plot(100*threshold,np.ma.masked_equal(survival,0),color=color,lw=1.3,label=label)
        ax.set(xscale='log',yscale='log',xlim=(.001,100),ylim=(1e-6,1),title=f'Aperture {aperture}, level {level}; N={len(raw):,}',xlabel='Absolute area error threshold (%)',ylabel='Fraction of cells')
        ax.tick_params(labelsize=8)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,bbox_to_anchor=(.53,.995),fontsize=7)
    save(fig,'fig2_complete_area_tails','Complete empirical tail functions of absolute relative area error on the R4 base, including pentagons. Every raw cell value contributes at each threshold; no cells are sampled or discarded. Zero tails cannot appear on a logarithmic axis. Counts are identical between policies within each panel, and differ between aperture families. These finite populations do not certify all deeper levels.')
def figure3():
    fig,axes=panels()
    for aperture,ax in zip([3,4,7,13],axes):
        for policy,(color,label,marker) in POLICIES.items():
            full=sorted([x for x in COMPLETE if x['base_refinements']==4 and x['aperture']==aperture and x['policy']==policy],key=lambda x:x['level'])
            ax.plot([x['level'] for x in full],[100*x['all']['cv'] for x in full],color=color,marker=marker,ms=3,lw=1,label=label)
            sampled=sorted([x for x in SAMPLES if x['aperture']==aperture and x['policy']==policy],key=lambda x:x['level'])
            means=np.array([100*x['statistics_conditional_on_success']['cv'] for x in sampled]);bounds=[]
            for x in sampled:
                row=next(r for r in SUMMARY['sample_seed_ranges'] if r['policy']==policy and r['aperture']==aperture and r['level']==x['level']);values=100*np.array(row['cv_by_seed']);bounds.append((values.min(),values.max()))
            bounds=np.array(bounds);levels=np.array([x['level'] for x in sampled])
            ax.vlines(levels,bounds[:,0],bounds[:,1],color=color,lw=.7)
            ax.hlines(bounds[:,0],levels-.08,levels+.08,color=color,lw=.7);ax.hlines(bounds[:,1],levels-.08,levels+.08,color=color,lw=.7)
            ax.plot(levels,means,ls='none',marker=marker,mfc='white',mec=color,color=color,ms=4)
        ax.set(title=f'Aperture {aperture}',xlabel='Refinement level',ylabel='Area CV (%)',xticks=[0,2,4,6,8],ylim=(.2,1.25))
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles[:2],labels[:2],loc='upper center',ncol=2,bbox_to_anchor=(.53,.995),fontsize=7)
    save(fig,'fig3_population_and_sample_cv','Filled markers and solid segments are complete-population CVs on R4. Open markers are pooled CVs for 6,000 sampled IDs (three independent fixed seeds × 2,000 IDs with replacement); bars give the range of the three per-seed CVs, not confidence intervals. Policies use exactly the same sampled IDs. Sample points are not connected and do not establish a full-population convergence trend. All requested sample queries succeeded.')
def figure4():
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,88/25.4));fig.subplots_adjust(left=.025,right=.88,bottom=.08,top=.90,wspace=.04)
    cmap=LinearSegmentedColormap.from_list('relative_area',[CATEGORICAL[1],'#F7F7F7',CATEGORICAL[0]]);norm=TwoSlopeNorm(vmin=.65,vcenter=1,vmax=1.2)
    for i,(policy,ax) in enumerate(zip(['legacy','intrinsic'],axes)):
        data=json.loads((HERE/'raw'/f'{policy}-k0-a3-w2-mesh.json').read_text());points=np.array(data['vertices']);ratios=np.array(data['area_ratios']);sv=SphericalVoronoi(points);sv.sort_vertices_of_regions()
        view=points[0];east=np.cross([0,0,1],view);east/=np.linalg.norm(east);north=np.cross(view,east)
        paths=[];colors=[]
        for p,ring,ratio in zip(points,sv.regions,ratios):
            corners=sv.vertices[ring]
            if p@view>np.cos(.7) and np.all(corners@view>0):
                xy=np.column_stack([corners@east/(corners@view),corners@north/(corners@view)]);paths.append(xy);colors.append(cmap(norm(ratio)))
        ax.add_collection(PolyCollection(paths,facecolors=colors,edgecolors=BLACK,linewidths=.45))
        ax.text(0,0,f'P\n{ratios[0]:.3f}',ha='center',va='center',fontsize=8)
        ax.set(xlim=(-.58,.58),ylim=(-.58,.58),aspect='equal',title=POLICIES[policy][1]);ax.axis('off');ax.text(.01,1.04,chr(97+i),transform=ax.transAxes,fontweight='bold',fontsize=9)
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.91,.15,.022,.65]));bar.set_label('Area / ideal');bar.solids.set_rasterized(False)
    save(fig,'fig4_defect_geometry','Actual spherical Voronoi polygons around one original pentagon, shown in a local gnomonic view, for the coarser P base at aperture 3, level 2. P marks the pentagon and its measured relative area. This geographic window is for geometric interpretation; all quantitative distributions use complete populations or explicitly declared samples. Colors use one shared scale, and the polygons are generated independently from the exported sites by SciPy.')
def main():
    figure1();figure2();figure3();figure4();(FIG/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'figures':len(manifest),'vector_width_mm':183,'dpi':300},indent=2))
if __name__=='__main__':main()
