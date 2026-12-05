"""320-digit independent sphere integrals for captured f64 polygon directions."""
from pathlib import Path
import json,hashlib
import mpmath as mp
HERE=Path(__file__).resolve().parent
mp.mp.dps=320
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def norm(a):return mp.sqrt(dot(a,a))
def unit(a):return [x/norm(a) for x in a]
def main():
    source=HERE/'snapshot.json';data=json.loads(source.read_text());results=[]
    for case in data['polygon_cases']:
        points=[unit([mp.mpf(x) for x in p]) for p in case['vertices']]
        perimeter=mp.mpf(0);moment=[mp.mpf(0)]*3
        for a,b in zip(points,points[1:]+points[:1]):
            normal=cross(a,b);sine=norm(normal);theta=mp.atan2(sine,dot(a,b));perimeter+=theta
            moment=[m+theta*x/(2*sine) for m,x in zip(moment,normal)]
        centroid=unit(moment);actual=[mp.mpf(x) for x in case['moment']]
        centroid_error=norm([mp.mpf(x)-y for x,y in zip(case['area_centroid'],centroid)])
        relative=norm([x-y for x,y in zip(actual,moment)])/norm(moment)
        perimeter_error=abs(mp.mpf(case['perimeter'])/perimeter-1)
        assert centroid_error<mp.mpf('2e-14'),(case['label'],float(centroid_error))
        assert relative<mp.mpf('1e-6'),(case['label'],float(relative))
        assert perimeter_error<mp.mpf('1e-6'),(case['label'],float(perimeter_error))
        results.append({'label':case['label'],'centroid_chord_error':float(centroid_error),'relative_moment_error':float(relative),'relative_perimeter_error':float(perimeter_error)})
    report={'all_passed':True,'precision_digits':mp.mp.dps,'cases':results,'snapshot_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'maximum_centroid_chord_error':max(r['centroid_chord_error'] for r in results),'maximum_relative_moment_error':max(r['relative_moment_error'] for r in results),'maximum_relative_perimeter_error':max(r['relative_perimeter_error'] for r in results)}
    (HERE/'moment_oracle.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))
if __name__=='__main__':main()
