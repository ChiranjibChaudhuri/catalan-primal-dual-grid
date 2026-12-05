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
    if len(sys.argv)>1 and sys.argv[1]=="quiet" and operation not in {"neighbors","centers_wgs84_reused_grid","polygons_wgs84_reused_grid","centers_wgs84_direct_cffi_reused_buffers","polygons_wgs84_direct_cffi_reused_buffers","neighbors_direct_cffi_reused_buffers"}:
        return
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


def main():
    emit(dict(kind="runtime", python=sys.version, executable=sys.executable,
              dggal_version=importlib.metadata.version("dggal"), platform=platform.platform(),
              pid=os.getpid(), protocol_sha256=hashlib.sha256((Path(__file__).parent / "PROTOCOL.md").read_bytes()).hexdigest()))
    measure("construction", 0, 1, "grid_construction", lambda: dict(count=IVEA3H().countZones(0)))
    g = IVEA3H()
    if len(sys.argv)>1 and sys.argv[1]=="quiet":
        suite(g,"whole",6,list(g.listZones(6,None)))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "supplement":
        seeds = [("disk_ordinary", [43.65, -79.38]), ("disk_seam", [0.0, 180.0]),
                 ("disk_ivea3h_pentagon", [58.39714590743127, -168.79999999999993])]
        for name, coordinates in seeds:
            def bounded_disk():
                seed = g.getZoneFromWGS84Centroid(16, GeoPoint(*coordinates))
                seen = {seed}
                frontier = [seed]
                for _ in range(3):
                    following = []
                    for zone in frontier:
                        for neighbor in g.getZoneNeighbors(zone):
                            neighbor = int(neighbor)
                            if neighbor not in seen:
                                if len(seen) >= 256:
                                    raise RuntimeError("supplementary visited cap exceeded")
                                seen.add(neighbor)
                                following.append(neighbor)
                    frontier = following
                return sorted(seen)
            emit(dict(kind="bounded_disk", engine="dggal-ivea3h-python-cffi", case=name,
                      seed_lat_lon=coordinates, radius=3, visited_cap=256))
            measure(name, 16, 0, "bounded_disk_enumeration", lambda: dict(count=len(bounded_disk())))
            suite(g, name, 16, bounded_disk())
        return
    for level in [4, 5, 6]:
        measure("whole", level, g.countZones(level), "enumeration", lambda: dict(count=g.listZones(level, None).count))
        suite(g, "whole", level, list(g.listZones(level, None)))
    patches = [("ordinary", [43.625, -79.405, 43.675, -79.355]),
               ("seam", [-0.025, 179.975, 0.025, -179.975])]
    for name, b in patches:
        bbox = GeoExtent((b[0], b[1]), (b[2], b[3]))
        emit(dict(engine="dggal-ivea3h-python-cffi", kind="patch", case=name, bbox_south_west_north_east=b))
        measure(name, 16, 0, "patch_enumeration", lambda: dict(count=g.listZones(16, bbox).count))
        suite(g, name, 16, list(g.listZones(16, bbox)))
    emit(dict(kind="skipped", case="ivea3h_pentagon", reason="Original failed attempt retained; use bounded supplement instead of unbounded fine bbox enumeration"))


if __name__ == "__main__":
    main()
