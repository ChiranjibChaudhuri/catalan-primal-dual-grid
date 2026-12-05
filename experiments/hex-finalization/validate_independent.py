"""Independent SciPy/Qhull comparison of every exported finite mesh."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import scipy
from scipy.spatial import ConvexHull,SphericalVoronoi

HERE=Path(__file__).resolve().parent
def canonical(faces):
    ordered=np.sort(np.asarray(faces,dtype=np.int64),axis=1)
    return ordered[np.lexsort((ordered[:,2],ordered[:,1],ordered[:,0]))]

def main():
    results=[]
    for path in sorted((HERE/'raw').glob('*-mesh.json')):
        started=time.perf_counter();data=json.loads(path.read_text())
        points=np.array(data['vertices']);faces=np.array(data['faces']);hull=ConvexHull(points)
        assert np.array_equal(canonical(faces),canonical(hull.simplices)),path.name
        assert len(hull.coplanar)==0,path.name
        voronoi=SphericalVoronoi(points);areas=voronoi.calculate_areas()
        reference=areas*len(points)/(4*np.pi);actual=np.array(data['area_ratios'])
        relative=np.max(np.abs(reference/actual-1));absolute=np.max(np.abs(reference-actual))
        assert relative<1e-8,(path.name,relative)
        result={'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'vertices':len(points),'faces':len(faces),'convex_hull_faces_match':True,'coplanar':0,'max_area_ratio_abs_difference':float(absolute),'max_relative_area_difference':float(relative),'independent_area_closure_residual':float(areas.sum()-4*np.pi),'elapsed_seconds':time.perf_counter()-started}
        results.append(result);print(path.name,'match',f'area relative {relative:.3g}',flush=True)
    result={'numpy':np.__version__,'scipy':scipy.__version__,'checks':results,'all_passed':True}
    (HERE/'independent_geometry.json').write_text(json.dumps(result,indent=2)+'\n')
    print('validated',len(results),'meshes',sum(r['vertices'] for r in results),'cell measurements')
if __name__=='__main__':main()
