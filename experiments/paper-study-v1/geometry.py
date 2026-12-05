"""Reproduce all prospective complete-grid geometry endpoints on the host.

Run ``python experiments/paper-study-v1/geometry.py --app-only`` for the three
application grids, or omit that option for every specified geometry grid.
Native executables are built separately with cargo build --release --example
paper_grid_export --example paper_defect_export. No GPU or synthetic data.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import h3
import numpy as np
import scipy
from scipy.spatial import SphericalVoronoi, cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRIDS = HERE / "grids"
PROBS = [0, .001, .01, .05, .25, .5, .75, .95, .99, .999, 1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0}
    mean = float(a.mean())
    return {"n":len(a), "mean":mean, "cv":float(a.std()/mean),
            "min":float(a.min()), "max":float(a.max()),
            "quantile_probabilities":PROBS,
            "quantiles":np.quantile(a, PROBS).tolist()}


def site_geometry(centers):
    """Independent nearest-generator Voronoi areas and all-site geometry."""
    p = np.asarray(centers, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or np.max(abs(np.linalg.norm(p,axis=1)-1))>1e-12:
        raise ValueError("centers must be finite unit 3-vectors")
    vor = SphericalVoronoi(p, radius=1, center=np.zeros(3), threshold=1e-10)
    vor.sort_vertices_of_regions()
    areas = vor.calculate_areas()
    tree = cKDTree(p)
    nearest = tree.query(p, k=2)[0][:,1]
    vertex_distances = tree.query(vor.vertices, k=1)[0]
    return {"areas":areas,
            "voronoi_degrees":np.asarray([len(r) for r in vor.regions],dtype=np.int32),
            "minimum_nearest_separation_radians":float(2*np.arcsin(nearest.min()/2)),
            "nearest_separation_radians":2*np.arcsin(np.clip(nearest/2,0,1)),
            "covering_radius_radians":float(2*np.arcsin(np.clip(vertex_distances.max()/2,0,1))),
            "voronoi_vertex_count":len(vor.vertices)}


def h3_grid(level):
    """Enumerate every external H3 cell; use native H3 adjacency and areas."""
    ids = sorted(c for root in h3.get_res0_cells() for c in h3.cell_to_children(root,level))
    lookup = {cell:i for i,cell in enumerate(ids)}
    latlng = np.radians(np.asarray([h3.cell_to_latlng(c) for c in ids]))
    lat,lon = latlng[:,0],latlng[:,1]
    p = np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))
    rows,degrees = [],[]
    for i,cell in enumerate(ids):
        neighbors = sorted(lookup[n] for n in h3.grid_disk(cell,1) if n!=cell)
        if len(neighbors) not in (5,6):
            raise ValueError(f"unexpected H3 degree {cell}: {len(neighbors)}")
        degrees.append(len(neighbors))
        rows.append([i]+neighbors+[i]*(6-len(neighbors)))
    if len(ids)!=h3.get_num_cells(level):
        raise ValueError("H3 complete-population enumeration failed")
    return {"metadata":{"family":"h3", "level":level, "count":len(ids),
                        "implementation":"external installed h3-py", "h3_versions":h3.versions(),
                        "native_area_semantics":"official H3 cell_area(unit='rads^2'); H3 boundary polygons, distinct from site Voronoi"},
            "centers":p.tolist(), "indices":rows, "degrees":degrees,
            "cell_ids":ids,"native_areas":[h3.cell_area(c,unit="rads^2") for c in ids],
            "native_area_errors":[None]*len(ids)}


def base_constants(vertices, faces):
    """Floating estimates of the paper's conservative per-base c and C."""
    p = np.asarray(vertices,dtype=float)[np.asarray(faces,dtype=int)]
    a,b,c = p[:,0],p[:,1],p[:,2]
    normal = np.cross(b-a,c-a)
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    offsets = np.einsum("ij,ij->i",normal,a)
    maps = np.stack((b-a,(2*c-a-b)/np.sqrt(3)),axis=2)
    singular = np.linalg.svd(maps,compute_uv=False)
    if np.min(offsets)<=0:
        raise ValueError("base supporting plane orientation is not positive")
    low = offsets*singular[:,1]
    high = singular[:,0]/offsets
    nf = len(faces)
    lower = float(np.min(low)); upper = float(np.max(high))
    return {"semantics":"numeric floating estimates of conservative equation (1); not interval-certified bounds",
            "face_count":nf,"c":lower,"C":upper,"C_over_c":upper/lower,
            "min_plane_offset":float(offsets.min()),"max_plane_offset":float(offsets.max()),
            "min_singular_value":float(singular[:,1].min()),"max_singular_value":float(singular[:,0].max()),
            "normalized_area_lower_L":float(nf/4*(1-np.cos(lower/2))),
            "normalized_area_upper_U":float((nf+4)*upper**2/24),
            "facewise_c":low.tolist(),"facewise_C":high.tolist()}


def direct_class_i_sites(vertices, faces, frequency):
    """Independent integer barycentric enumeration, with exact seam keys."""
    if not isinstance(frequency,int) or frequency<1:
        raise ValueError("frequency must be a positive integer")
    vertices = np.asarray(vertices,dtype=float)
    unique = {}
    for face in faces:
        for i in range(frequency+1):
            for j in range(frequency-i+1):
                weights = (i,j,frequency-i-j)
                key = tuple(sorted((int(v),int(w)) for v,w in zip(face,weights) if w))
                if key not in unique:
                    point = sum(w*vertices[v] for v,w in key)
                    unique[key] = point/np.linalg.norm(point)
    points = np.asarray(list(unique.values()))
    if len(points)!=len(faces)*frequency**2//2+2:
        raise ValueError("direct complete-population identity failed")
    if cKDTree(points).query(points,k=2)[0][:,1].min()<1e-12:
        raise ValueError("direct enumeration contains duplicate generator coordinates")
    return points


def direct_comparisons(exe):
    addendum = HERE/"protocol-addendum-direct-gc.md"
    if not addendum.exists():
        raise ValueError("direct comparison requires prospective addendum")
    reference = json.loads((GRIDS/"catalan-a3-r4-intrinsic-native.json").read_text())
    records=[]
    for aperture,levels in ((3,(2,4)),(4,(1,2,3))):
        for level in levels:
            frequency = 3**(level//2) if aperture==3 else 2**level
            direct = direct_class_i_sites(reference["base_vertices"],reference["base_faces"],frequency)
            direct_geometry=site_geometry(direct)
            direct_path = GRIDS/f"direct-class-i-catalan-k0-f{frequency}-sites.json"
            direct_path.write_text(json.dumps({"metadata":{"construction":"independently coded direct integer-barycentric class-I construction; not an independent package","frequency":frequency,"base_family":"catalan","base_refinement":0,"count":len(direct),"protocol_addendum_sha256":sha256(addendum),"area_semantics":"nearest-generator spherical Voronoi steradians"},"centers":direct.tolist(),"areas":direct_geometry["areas"].tolist()},separators=(",",":")))
            for policy in ("intrinsic","legacy"):
                stem=f"catalan-a{aperture}-r{level}-{policy}"
                rawpath=GRIDS/f"{stem}-native.json"
                if not rawpath.exists():
                    subprocess.run([str(exe),str(rawpath),"catalan","0",str(aperture),str(level),policy],cwd=ROOT,check=True)
                raw=json.loads(rawpath.read_text())
                native=np.asarray(raw["centers"])
                native_geometry=analyze_and_save(raw,GRIDS/f"{stem}.npz")
                direct_to_native = cKDTree(native).query(direct,k=1)[0]
                native_to_direct = cKDTree(direct).query(native,k=1)[0]
                hausdorff=max(float(direct_to_native.max()),float(native_to_direct.max()))
                records.append({"grid":stem,"aperture":aperture,"level":level,"policy":policy,"frequency":frequency,
                    "direct_count":len(direct),"native_count":len(native),"count_match":len(direct)==len(native),
                    "direct_to_native_chord":stats(direct_to_native),"native_to_direct_chord":stats(native_to_direct),
                    "bidirectional_max_chord_distance":hausdorff,
                    "bidirectional_max_angular_distance_radians":float(2*np.arcsin(np.clip(hausdorff/2,0,1))),
                    "point_sets_agree_at_1e_minus_12_chord":bool(len(direct)==len(native) and hausdorff<1e-12),
                    "direct_sites":direct_path.name,"direct_sites_sha256":sha256(direct_path),
                    "native_export":rawpath.name,"native_export_sha256":sha256(rawpath),
                    "native_geometry":native_geometry,
                    "direct_true_voronoi_area_steradians":stats(direct_geometry["areas"]),
                    "direct_area_closure_residual_steradians":float(direct_geometry["areas"].sum()-4*np.pi),
                    "direct_minimum_nearest_separation_radians":direct_geometry["minimum_nearest_separation_radians"],
                    "direct_covering_radius_radians":direct_geometry["covering_radius_radians"],
                    "scope":"finite complete point sets, independent direct code sharing the exported native base; no all-level certificate or independent external GC package"})
                print(f"direct class-I {stem} f={frequency}: max bidirectional chord={hausdorff:.6g}",flush=True)
    return {"addendum_sha256":sha256(addendum),"comparisons":records}


def analyze_and_save(raw, path):
    started = time.perf_counter()
    path = Path(path)
    p = np.asarray(raw["centers"],dtype=float)
    n = len(p)
    indices = np.asarray(raw["indices"],dtype=np.int64)
    degree = np.asarray(raw["degrees"],dtype=np.uint8)
    if indices.shape!=(n,7) or not np.array_equal(indices[:,0],np.arange(n)):
        raise ValueError("graph must have N center-first seven-slot rows")
    if np.any((degree!=5)&(degree!=6)) or np.sum(degree==5)!=12:
        raise ValueError("native graph does not have twelve pentagons and remaining hexagons")
    if not np.array_equal(indices[degree==5,6],np.flatnonzero(degree==5)):
        raise ValueError("pentagon padding must point to the center")
    edge_pairs = set()
    for i,d in enumerate(degree):
        for j in indices[i,1:int(d)+1]:
            if i not in indices[j,1:int(degree[j])+1]:
                raise ValueError(f"nonreciprocal graph edge {i},{j}")
            edge_pairs.add((min(i,int(j)),max(i,int(j))))
    edges = np.asarray(sorted(edge_pairs))
    edge_chords = np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1)
    edge_angles = 2*np.arcsin(np.clip(edge_chords/2,0,1))
    independently = site_geometry(p)
    areas = independently["areas"]
    native = np.asarray([np.nan if a is None else a for a in raw["native_areas"]],dtype=float)
    valid = np.isfinite(native)
    ids = np.asarray(raw["cell_ids"],dtype=str)
    metadata = dict(raw["metadata"], area_semantics="nearest-generator spherical Voronoi steradians",
                    graph_semantics="native adjacency; seven slots, center first, pentagon pad=center",
                    scipy_version=scipy.__version__, numpy_version=np.__version__,
                    native_area_array="native_areas contains official/native geometry; NaN means retained query error")
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,centers=p,areas=areas,indices=indices,degrees=degree,
                        metadata=np.asarray(json.dumps(metadata,sort_keys=True)),cell_ids=ids,
                        native_areas=native,voronoi_degrees=independently["voronoi_degrees"])
    ideal = 4*np.pi/n
    difference = native[valid]-areas[valid]
    result = {"grid":path.stem,"metadata":metadata,"N":n,"npz":path.name,
              "npz_sha256":sha256(path),"population":"complete, every generator",
              "true_site_voronoi":{"area_steradians":stats(areas),"mean_normalized_area":stats(areas/ideal),
                 "area_closure_residual_steradians":float(areas.sum()-4*np.pi),
                 "vertex_count":independently["voronoi_vertex_count"],
                 "degree_counts":{str(d):int(np.sum(independently["voronoi_degrees"]==d)) for d in np.unique(independently["voronoi_degrees"])},
                 "minimum_nearest_separation_radians":independently["minimum_nearest_separation_radians"],
                 "nearest_separation_radians":stats(independently["nearest_separation_radians"]),
                 "covering_radius_radians":independently["covering_radius_radians"]},
              "native_graph":{"undirected_edges":len(edges),"edge_lengths_radians":stats(edge_angles),
                              "degree_counts":{"5":int(np.sum(degree==5)),"6":int(np.sum(degree==6))}},
              "native_or_official_cells":{"semantics":metadata["native_area_semantics"],"successful":int(valid.sum()),
                  "failures":int((~valid).sum()),"area_steradians_conditional_on_success":stats(native),
                  "mean_normalized_area_conditional_on_success":stats(native/ideal),
                  "area_closure_residual_steradians":float(native.sum()-4*np.pi) if valid.all() else None,
                  "errors":[{"index":i,"cell_id":str(ids[i]),"error":e} for i,e in enumerate(raw["native_area_errors"]) if e is not None]},
              "native_true_area_agreement":{"successful_native_queries":int(valid.sum()),
                  "max_absolute_difference_steradians":float(np.max(abs(difference))) if len(difference) else None,
                  "max_absolute_relative_difference":float(np.max(abs(difference/areas[valid]))) if len(difference) else None,
                  "rms_absolute_difference_steradians":float(np.sqrt(np.mean(difference**2))) if len(difference) else None},
              "defects":[{"index":int(i),"cell_id":str(ids[i]),"native_degree":5,
                    "true_voronoi_degree":int(independently["voronoi_degrees"][i]),
                    "true_area_steradians":float(areas[i]),"true_area_ratio":float(areas[i]/ideal),
                    "native_area_steradians":float(native[i]) if valid[i] else None,
                    "native_area_ratio":float(native[i]/ideal) if valid[i] else None,
                    "native_error":raw["native_area_errors"][i]} for i in np.flatnonzero(degree==5)],
              "analysis_seconds":time.perf_counter()-started}
    if "base_vertices" in raw:
        result["base_constants"] = base_constants(raw["base_vertices"],raw["base_faces"])
    print(f"{path.stem}: N={n}, Voronoi CV={areas.std()/areas.mean():.7f}, native failures={(~valid).sum()}",flush=True)
    return result


def run(app_only=False):
    lock = json.loads((HERE/"protocol-lock.json").read_text())
    if sha256(HERE/"PROTOCOL.md")!=lock["protocol_sha256"]:
        raise ValueError("prospective protocol hash mismatch")
    GRIDS.mkdir(parents=True,exist_ok=True)
    exe = ROOT/"target/release/examples/paper_grid_export.exe"
    defect_path=HERE/"defect-results.json"
    if not app_only:
        subprocess.run([str(ROOT/"target/release/examples/paper_defect_export.exe"),str(defect_path)],cwd=ROOT,check=True)
    configs = [("catalan",1,7,2,p) for p in ("intrinsic","legacy")]
    if not app_only:
        configs += [("catalan",1,7,r,p) for r in (1,3) for p in ("intrinsic","legacy")]
        configs += [(base,0,3,r,p) for base,levels in (("catalan",(3,4,5)),("icosahedron",(4,5,6))) for r in levels for p in ("intrinsic","legacy")]
    complete=[]; failures=[]
    for base,k,a,r,policy in configs:
        stem = f"{base}-a{a}-r{r}-{policy}"
        rawpath = GRIDS/f"{stem}-native.json"
        try:
            if not rawpath.exists():
                subprocess.run([str(exe),str(rawpath),base,str(k),str(a),str(r),policy],cwd=ROOT,check=True)
            raw = json.loads(rawpath.read_text())
            record = analyze_and_save(raw,GRIDS/f"{stem}.npz")
            record.update(native_export=rawpath.name,native_export_sha256=sha256(rawpath))
            complete.append(record)
        except Exception as error:
            failures.append({"grid":stem,"stage":"native export or independent analysis","error":repr(error)})
            print(f"FAILED {stem}: {error!r}",flush=True)
    for r in ((2,) if app_only else (2,1,3)):
        stem = f"h3-r{r}"
        rawpath = GRIDS/f"{stem}-official.json"
        try:
            if not rawpath.exists():
                rawpath.write_text(json.dumps(h3_grid(r),separators=(",",":")))
            raw = json.loads(rawpath.read_text())
            record = analyze_and_save(raw,GRIDS/f"{stem}.npz")
            record.update(native_export=rawpath.name,native_export_sha256=sha256(rawpath))
            complete.append(record)
        except Exception as error:
            failures.append({"grid":stem,"stage":"H3 export or independent analysis","error":repr(error)})
    result={"schema":"paper-study-geometry-v1","recorded_utc":datetime.now(timezone.utc).isoformat(),
            "protocol_sha256":lock["protocol_sha256"],"scope":"application grids only" if app_only else "all predeclared complete grids",
            "complete":complete,"failures":failures,
            "comparison_semantics":"H3 is an independent external implementation; conventional icosahedral grids use this repository's native refinement; native/official polygons and nearest-site Voronoi are separate endpoints"}
    if not app_only:
        result["direct_class_i"]=direct_comparisons(exe)
    if defect_path.exists():
        defect_report=json.loads(defect_path.read_text())
        result["sparse_defects"]={"file":defect_path.name,"sha256":sha256(defect_path),
            "populations":len(defect_report["populations"]),"requested_cells":sum(p["requested_cells"] for p in defect_report["populations"]),
            "failures":sum(p["failures"] for p in defect_report["populations"])}
        if "base_vertices" in defect_report:
            result["defect_base_constants"]=base_constants(defect_report["base_vertices"],defect_report["base_faces"])
    (HERE/"geometry-results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    manifest={"schema":"paper-study-geometry-sources-v1","generated_utc":datetime.now(timezone.utc).isoformat(),
              "python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"scipy":scipy.__version__,"h3":h3.versions(),
              "protocol_lock":lock,"h3_source":"https://github.com/uber/h3-py", "scipy_source":"https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.SphericalVoronoi.html",
              "rustc":subprocess.run(["rustc","--version"],capture_output=True,text=True,check=True).stdout.strip(),
              "git_head":subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip(),
              "native_build":"cargo build --release --example paper_grid_export --example paper_defect_export",
              "cache_semantics":"native and H3 JSON exports are reused when present; remove the corresponding cached JSON to regenerate with a changed implementation; the archived current-study files were initially generated by the recorded sources",
              "tdd":{"python_red":"3 assertion failures: geometry helper missing before implementation",
                     "rust_red":"both exporter tests observed failing population/count assertions before implementation",
                     "rust_green":"cargo test --example paper_grid_export --example paper_defect_export: 2 passed",
                     "python_green":"3 initial geometry tests passed; direct enumerator RED observed as missing-function assertion, then 5 tests passed"},
              "files":{str(path.relative_to(ROOT)).replace("\\","/"):sha256(path) for path in [HERE/"PROTOCOL.md",HERE/"protocol-lock.json",HERE/"protocol-addendum-direct-gc.md",HERE/"geometry.py",HERE/"test_geometry.py",HERE/"geometry-results.json",ROOT/"examples/paper_grid_export.rs",ROOT/"examples/paper_defect_export.rs",ROOT/"Cargo.toml",ROOT/"Cargo.lock",exe,ROOT/"target/release/examples/paper_defect_export.exe",*[ROOT/"src"/name for name in ("analytic_base.rs","hex_a3.rs","hex_geometry.rs","hex_metric.rs","mesh.rs","polyhedra.rs")],*([defect_path] if defect_path.exists() else []),*sorted(GRIDS.glob("*.json")),*sorted(GRIDS.glob("*.npz"))]}}
    (HERE/"geometry-source-manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--app-only",action="store_true")
    args=parser.parse_args()
    run(args.app_only)
