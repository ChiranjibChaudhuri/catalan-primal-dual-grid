"""Independent local planar clipping sanity check of exported tiny polygons.

This approximates curved geographic edges by their vertex chords in lat/lon;
it is a selector/coverage sanity check, not replacement spherical validation.
"""
import json
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent


def area(poly):
    if len(poly)<3:
        return 0.0
    ox,oy=poly[0]
    return abs(sum((a[0]-ox)*(b[1]-oy)-(a[1]-oy)*(b[0]-ox)
                   for a,b in zip(poly,poly[1:]+poly[:1])))/2


def clip(poly,axis,bound,lower):
    output=[]
    for start,end in zip(poly[-1:]+poly[:-1],poly):
        sin=start[axis]>=bound if lower else start[axis]<=bound
        ein=end[axis]>=bound if lower else end[axis]<=bound
        if sin!=ein:
            fraction=(bound-start[axis])/(end[axis]-start[axis])
            output.append([start[i]+fraction*(end[i]-start[i]) for i in [0,1]])
        if ein:
            output.append(end)
    return output


results=[]
for line in (HERE/"raw/native-final-diagnostic.jsonl").read_text().splitlines():
    record=json.loads(line)
    south,west,north,east=record["bbox_south_west_north_east"]
    clipped=[]
    center_inside=0
    for row in record["rows"]:
        poly=[[lon,lat] for lat,lon in row["vertices"]]
        for axis,bound,lower in [(0,west,True),(0,east,False),(1,south,True),(1,north,False)]:
            if not poly:
                break
            poly=clip(poly,axis,bound,lower)
        clipped.append(area(poly))
        lat,lon=row["center"]
        center_inside+=south<=lat<=north and west<=lon<=east
    cell_areas=[row["area_m2"] for row in record["rows"]]
    results.append(dict(case=record["case"],geometry=record["geometry"],level=record["level"],
                        bbox_south_west_north_east=record["bbox_south_west_north_east"],
                        returned_cells=len(clipped),independent_positive_clips=sum(a>0 for a in clipped),
                        centers_inside_bbox=center_inside,degree5_cells=sum(row["degree"]==5 for row in record["rows"]),
                        summed_planar_clips_fraction_of_rectangle=sum(clipped)/((north-south)*(east-west)),
                        min_cell_area_m2=min(cell_areas),max_cell_area_m2=max(cell_areas),
                        mean_cell_area_m2=statistics.mean(cell_areas),sum_full_cell_area_m2=sum(cell_areas),
                        caveat="Independent lat/lon straight-edge approximation of tiny polygons; positive clip count and summed fraction check gross selector errors, not exact spherical proof."))
(HERE/"patch-geometry-check.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
print(json.dumps(results,indent=2))
