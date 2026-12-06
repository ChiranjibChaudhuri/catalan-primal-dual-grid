"""Audit all final populations and write publication-oriented descriptive tables."""
from pathlib import Path
import json,hashlib,platform
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(name):return json.loads((HERE/name).read_text())
def main():
    sources=['measurements.json','measurements-intrinsic.json','measurements-holdout.json']
    runs=[read(p) for p in sources];complete=sum((r['complete'] for r in runs),[]);samples=sum((r['samples'] for r in runs),[])
    audit=[]
    for case in complete:
        path=HERE/'raw'/case['raw_csv'];raw=np.loadtxt(path,delimiter=',',skiprows=1)
        assert len(raw)==case['all']['n'];assert np.array_equal(raw[:,0],np.arange(len(raw)))
        degree=raw[:,1];area=raw[:,2];assert np.sum(degree==5)==12 and np.all((degree==5)|(degree==6))
        mean=area.mean();cv=area.std(ddof=0)/mean
        assert abs(mean-case['all']['mean'])<1e-10 and abs(cv-case['all']['cv'])<1e-10
        assert np.all(area>0) and case['invalid_or_nonstrict_directed_edges']==0
        assert abs(case['dual_area_residual'])<1e-10
        audit.append({'csv':path.name,'rows':len(raw),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'cv_abs_difference':abs(cv-case['all']['cv'])})
    seed_ranges=[]
    for case in samples:
        raw=np.loadtxt(HERE/'raw'/case['raw_csv'],delimiter=',',skiprows=1,usecols=(1,2))
        assert not case['errors'] and len(raw)==case['requested']==6000
        seed_cv=[float(x.std(ddof=0)/x.mean()) for x in raw[:,1].reshape(3,2000)]
        seed_ranges.append({'policy':case['policy'],'aperture':case['aperture'],'level':case['level'],'cv_by_seed':seed_cv})
    for case in samples:
        if case['policy']=='intrinsic':
            other=next(x for x in samples if x['policy']=='legacy' and x['aperture']==case['aperture'] and x['level']==case['level'])
            a=np.loadtxt(HERE/'raw'/case['raw_csv'],delimiter=',',skiprows=1,usecols=1,dtype=np.uint64)
            b=np.loadtxt(HERE/'raw'/other['raw_csv'],delimiter=',',skiprows=1,usecols=1,dtype=np.uint64)
            assert np.array_equal(a,b)
    lineage={name:read(name+'-lineage-defects.json') for name in ['legacy','balanced','intrinsic']}
    assert all(x['errors']==0 for x in lineage['intrinsic']['populations'])
    assert sum(x['errors'] for x in lineage['balanced']['populations'])>0
    snap=ROOT/'out/report-current/snapshot.json'
    if not snap.exists():raise SystemExit('missing '+str(snap)+'; create it with: cargo run --release --example report_current')
    base=json.loads(snap.read_text())['bases'][-1]['geometry']
    points=np.array(base['vertices']);faces=np.array(base['faces']);neighbors=set(faces[np.any(faces==0,axis=1)].ravel())-{0}
    p=points[0];q=points[min(neighbors)];r0=float(np.arctan2(np.linalg.norm(np.cross(p,q)),p@q));F=len(faces)
    B=float(5*F*np.tan(np.pi/5)*np.sin(r0)**2/(32*np.pi));q5=float(4*np.cos(np.pi/5)**2/3)
    independent=read('independent_geometry.json');assert independent['all_passed']
    summary={'kind':'exploratory deterministic geometry; no inferential significance tests','complete_configurations':len(complete),'complete_cell_observations':sum(x['all']['n'] for x in complete),'intrinsic_complete_configurations':sum(x['policy']=='intrinsic' for x in complete),'intrinsic_complete_cell_observations':sum(x['all']['n'] for x in complete if x['policy']=='intrinsic'),'sample_configurations':len(samples),'requested_sample_observations':sum(x['requested'] for x in samples),'lineage_queries_per_policy':{k:sum(len(x['cells']) for x in v['populations']) for k,v in lineage.items()},'lineage_errors':{k:sum('error' in c for x in v['populations'] for c in x['cells']) for k,v in lineage.items()},'maximum_complete_area_closure_error':max(abs(x['dual_area_residual']) for x in complete),'independent_meshes':len(independent['checks']),'independent_cell_observations':sum(x['vertices'] for x in independent['checks']),'maximum_independent_relative_area_difference':max(x['max_relative_area_difference'] for x in independent['checks']),'asymptotic_regular_pentagon_bound':{'conditional':True,'base_neighbor_angle':r0,'lower':B*q5,'upper':B,'q5':q5},'sample_seed_ranges':seed_ranges,'python':platform.python_version(),'numpy':np.__version__,'audit':audit}
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Current finite-level comparison','','All cells, including twelve pentagons. CV is population standard deviation divided by mean. Ratios use ideal area 4Ï€/N. Within each aperture and level, the two policies have identical counts.','','| Aperture | Level | Cells | Policy | CV (%) | Minimum / ideal | Maximum / ideal |','|---|---:|---:|---|---:|---:|---:|']
    for aperture,level in [(3,3),(4,2),(7,2),(13,1)]:
        for policy in ['legacy','intrinsic']:
            x=next(x for x in complete if x['base_refinements']==4 and x['aperture']==aperture and x['level']==level and x['policy']==policy);s=x['all']
            lines.append(f"| {aperture} | {level} | {s['n']:,} | {policy} | {100*s['cv']:.5f} | {s['quantiles'][0]:.7f} | {s['quantiles'][-1]:.7f} |")
    lines+=['','These levels are different between aperture families; the table is a paired policy comparison, not a claim of equal-resolution superiority between apertures.','','# Deep paired samples','','Three fixed seeds Ã— 2,000 IDs with replacement per population. These CVs and ranges are sample descriptions, not full-population bounds. Every query succeeded.','','| Aperture | Level | Legacy sample CV (%) | Intrinsic sample CV (%) |','|---|---:|---:|---:|']
    for aperture in [3,4,7,13]:
        for level in [4,6,8]:
            values=[next(x for x in samples if x['aperture']==aperture and x['level']==level and x['policy']==p)['statistics_conditional_on_success']['cv'] for p in ['legacy','intrinsic']]
            lines.append(f'| {aperture} | {level} | {100*values[0]:.5f} | {100*values[1]:.5f} |')
    lines+=['','# Validation coverage','',f"- {len(complete)} complete configurations; {summary['complete_cell_observations']:,} cell observations (including repeated level-zero grids).",f"- {summary['intrinsic_complete_configurations']} complete intrinsic configurations; {summary['intrinsic_complete_cell_observations']:,} intrinsic cell observations.",f"- {summary['requested_sample_observations']:,} deeper sample observations across all three methods.",f"- {summary['lineage_queries_per_policy']['intrinsic']:,} targeted inherited-lineage queries per method through level eight; final intrinsic errors: zero; rejected radius-calibration errors: {summary['lineage_errors']['balanced']:,}.",f"- {summary['independent_meshes']} independent SciPy/Qhull mesh matches; {summary['independent_cell_observations']:,} independent cell-area comparisons.",f"- Largest independent relative area difference: {summary['maximum_independent_relative_area_difference']:.3g}.",f"- Largest measured complete area closure error: {summary['maximum_complete_area_closure_error']:.3g} steradians.",'','The accepted intrinsic method is not uniformly best in sample CV for every aperture/level. Its main demonstrated improvement is removal of the legacy exponential pentagon contraction and improved tested defect tails, while retaining analytical sparse geometry.']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    benchmark=read('benchmark.json')
    timing=['# Local paired timing diagnostics','','Median of three repeats on this workstation; 256 cold area queries or 64 cold point lookups per repeat. The base lookup is warmed before timing, so preprocessing is excluded. No CPU affinity or workload isolation was imposed. These numbers are descriptive local diagnostics, not an external implementation comparison.','','| Aperture | Level | Policy | Area query (µs) | Point lookup (µs) | Mean evaluated sites / area |','|---|---:|---|---:|---:|---:|']
    for x in benchmark['records']:
        timing.append(f"| {x['aperture']} | {x['level']} | {x['geometry']} | {1e6*np.median(x['area_seconds_per_cold_query_repeats']):.2f} | {1e6*np.median(x['lookup_seconds_per_cold_query_repeats']):.2f} | {x['mean_sites_evaluated_per_area']:.1f} |")
    (HERE/'BENCHMARK.md').write_text('\n'.join(timing)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['audit','sample_seed_ranges']},indent=2))
if __name__=='__main__':main()
