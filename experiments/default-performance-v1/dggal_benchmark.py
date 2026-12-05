"""Locked-protocol IVEA3H measurements; run with the selected isolated Python."""
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

from dggal import Application, GeoExtent, GeoPoint, IVEA3H, pydggal_setup
from dggal.dggal import ffi, lib

ROOT = Path(__file__).resolve().parents[2]
app = Application(appGlobals=globals())
pydggal_setup(app)


def emit(value):
    print(json.dumps(value, separators=(",", ":")), flush=True)


def measure(case, level, count, operation, fn):
    for sample in range(-2, 7):
        start = perf_counter_ns()
        try:
            result = fn()
            elapsed = perf_counter_ns() - start
            row = dict(status="ok", result=result)
        except Exception as exc:
            elapsed = perf_counter_ns() - start
            row = dict(status="error", error=f"{type(exc).__name__}: {exc}")
        emit(dict(engine="dggal-ivea3h-python-cffi", case=case, level=level,
                  count=count, operation=operation, sample=sample,
                  warmup=sample < 0, elapsed_ns=elapsed, **row))


def points():
    state = 20261030
    def uniform():
        nonlocal state
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        return state / 4294967296
    return [[-70 + 140 * uniform(), -180 + 360 * uniform()] for _ in range(64)]


def suite(g, case, level, zones):
    n = len(zones)
    emit(dict(engine="dggal-ivea3h-python-cffi", kind="case", case=case,
              level=level, count=n, population=g.countZones(level),
              mean_reference_area_m2=g.getRefZoneArea(level),
              zone_ids=[g.getZoneTextID(z) for z in zones]))
    for operation, method in [("neighbors", g.getZoneNeighbors),
                              ("parents", g.getZoneParents),
                              ("children", g.getZoneChildren)]:
        def relation(method=method):
            rows = [method(z) for z in zones]
            return dict(edges=sum(row.count for row in rows))
        measure(case, level, n, operation, relation)

    def centers():
        values = [g.getZoneWGS84Centroid(z) for z in zones]
        return dict(checksum=sum(float(p.lat) + float(p.lon) for p in values))
    measure(case, level, n, "centers_wgs84_reused_grid", centers)

    def polygons():
        values = [g.getZoneWGS84Vertices(z) for z in zones]
        return dict(vertices=sum(row.count for row in values),
                    checksum=sum(float(p.lat) + float(p.lon) for row in values for p in row))
    measure(case, level, n, "polygons_wgs84_reused_grid", polygons)

    # API exported by the installed package; reusable buffers remove public
    # wrapper allocations. Python loop/CFFI cost remains included.
    center_buffer = ffi.new("eC_GeoPoint *")
    polygon_buffer = ffi.new("eC_GeoPoint[6]")
    neighbor_buffer = ffi.new("eC_DGGRSZone[6]")
    neighbor_types = ffi.new("int[6]")
    def direct_centers():
        checksum = 0.0
        for z in zones:
            lib.DGGRS_getZoneWGS84Centroid(g.impl, z, center_buffer)
            checksum += math.degrees(center_buffer.lat + center_buffer.lon)
        return dict(checksum=checksum)
    def direct_polygons():
        vertices = 0
        checksum = 0.0
        for z in zones:
            count = lib.DGGRS_getZoneWGS84Vertices(g.impl, z, polygon_buffer)
            vertices += count
            for i in range(count):
                checksum += math.degrees(polygon_buffer[i].lat + polygon_buffer[i].lon)
        return dict(vertices=vertices, checksum=checksum)
    def direct_neighbors():
        edges = 0
        for z in zones:
            edges += lib.DGGRS_getZoneNeighbors(g.impl, z, neighbor_buffer, neighbor_types)
        return dict(edges=edges)
    measure(case, level, n, "centers_wgs84_direct_cffi_reused_buffers", direct_centers)
    measure(case, level, n, "polygons_wgs84_direct_cffi_reused_buffers", direct_polygons)
    measure(case, level, n, "neighbors_direct_cffi_reused_buffers", direct_neighbors)
    measure(case, level, n, "edge_count_binding_reference", lambda: dict(edges=sum(g.countZoneEdges(z) for z in zones)))
    coords = [GeoPoint(*p) for p in points()]
    measure(case, level, len(coords), "point_lookup_reused_query",
            lambda: dict(checksum=str(sum(g.getZoneFromWGS84Centroid(level, p) for p in coords))))
    polygons_data = [[[float(p.lat), float(p.lon)] for p in g.getZoneWGS84Vertices(z)] for z in zones]
    measure(case, level, n, "polygons_json_serialization", lambda: dict(bytes=len(json.dumps(polygons_data, separators=(",", ":")))))
    emit(dict(engine="dggal-ivea3h-python-cffi", kind="area", case=case, level=level,
              count=n, actual_mean_area_m2=sum(g.getZoneArea(z) for z in zones) / n if n else None))


def bounded_disk(g, coordinates):
    seed=g.getZoneFromWGS84Centroid(16,GeoPoint(*coordinates))
    seen={int(seed)}
    frontier=[int(seed)]
    for _ in range(3):
        following=[]
        for zone in frontier:
            for neighbor in g.getZoneNeighbors(zone):
                neighbor=int(neighbor)
                if neighbor not in seen:
                    if len(seen)>=256: raise RuntimeError("visited cap exceeded")
                    seen.add(neighbor)
                    following.append(neighbor)
        frontier=following
    return sorted(seen)


def main():
    mode=sys.argv[1] if len(sys.argv)>1 else "whole"
    emit(dict(kind="runtime", python=sys.version, executable=sys.executable,
              dggal_version=importlib.metadata.version("dggal"), platform=platform.platform(),
              pid=os.getpid(), protocol_sha256=hashlib.sha256((Path(__file__).parent / "PROTOCOL.md").read_bytes()).hexdigest()))
    if mode=="whole": measure("construction",0,1,"grid_construction",lambda:dict(count=IVEA3H().countZones(0)))
    g=IVEA3H()
    if mode in {"whole","correctness"}:
        zones=list(g.listZones(6,None))
        if mode=="whole":
            measure("whole",6,len(zones),"enumeration",lambda:dict(count=g.listZones(6,None).count))
            suite(g,"whole",6,zones)
        else:
            rows=[]
            for z in zones:
                center=g.getZoneWGS84Centroid(z)
                rows.append(dict(id=g.getZoneTextID(z),center=[float(center.lat),float(center.lon)],
                    polygon=[[float(x.lat),float(x.lon)] for x in g.getZoneWGS84Vertices(z)],
                    neighbors=list(map(int,g.getZoneNeighbors(z))),area=float(g.getZoneArea(z))))
            payload=json.dumps(rows,separators=(",",":"),sort_keys=True).encode()
            emit(dict(kind="correctness",case="whole",count=len(zones),population=g.countZones(6),
                 sha256=hashlib.sha256(payload).hexdigest(),actual_mean_area_m2=sum(x["area"] for x in rows)/len(rows)))
        return
    if mode.startswith("fine-"):
        name=mode[5:]
        if name=="ordinary": coordinates=[43.65,-79.38]
        elif name=="seam": coordinates=[0.,180.]
        elif name=="ivea-pentagon": coordinates=[58.39714590743127,-168.79999999999993]
        elif name=="own-pentagon":
            z=next(z for z in g.listZones(0,None) if g.countZoneEdges(z)==5)
            c=g.getZoneWGS84Centroid(z)
            coordinates=[float(c.lat),float(c.lon)]
        else: raise ValueError("unknown fine case")
        emit(dict(kind="bounded_disk",case=name,seed_lat_lon=coordinates,radius=3,visited_cap=256))
        zones=bounded_disk(g,coordinates)
        measure(name,16,len(zones),"bounded_disk_enumeration",lambda:dict(count=len(bounded_disk(g,coordinates))))
        suite(g,name,16,zones)
        return
    raise ValueError("unknown mode")


if __name__ == "__main__":
    main()
