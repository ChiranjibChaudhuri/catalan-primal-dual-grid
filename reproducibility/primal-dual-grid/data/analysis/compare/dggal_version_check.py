"""Dump everything the comparison reads from DGGAL, so two DGGAL versions can be diffed.

Usage:  python dggal_version_check.py OUT.npz        (run once per DGGAL install)
        python dggal_version_check.py --diff A.npz B.npz

Dumped per grid (ISEA3H L6, IVEA3H L6, rHEALPix L3, complete zone lists):
zone ids, WGS84 centroids, edge counts, nominal areas, the default refined ring
(edgeRefinement 0), refined rings at r = 8 (all zones) and r = 128 (every 10th
zone; the 0.0.4 spike regime), and for rHEALPix the planar CRS corners mapped
through HEALPixProjection_inverse (the comparison's densification workaround).
"""
import sys

import numpy as np


def dump(out):
    import dggal
    import ecrt.ecrt as E
    from dggal import Application, pydggal_setup
    from dggal.dggal import ffi, lib

    app = Application(appGlobals=vars(dggal))
    pydggal_setup(app)
    off = E.lib.class_Array.offset

    def arr(ptr, dtype, width):
        s = E.ffi.cast("struct class_members_Array *", E.ffi.cast("char *", ptr) + off)
        return np.frombuffer(E.ffi.buffer(s.array, s.count * width), dtype=dtype).copy()

    def ring(g, z, r):
        a = lib.DGGRS_getZoneRefinedWGS84Vertices(g.impl, z, r)
        ll = arr(a, np.float64, 16).reshape(-1, 2)
        E.lib.Instance_delete(a)
        return ll

    res = {}
    for name, level in [("isea3h", 6), ("ivea3h", 6), ("rhealpix", 3)]:
        g = {"isea3h": dggal.ISEA3H, "ivea3h": dggal.IVEA3H, "rhealpix": dggal.rHEALPix}[name]()
        a = g.listZones(level, None)
        zones = arr(a.impl, np.uint64, 8)
        lib.Instance_delete(a.impl)
        c = ffi.new("eC_GeoPoint *")
        cen, ec, na = [], [], []
        rings = {0: [], 8: [], 128: []}
        for k, z in enumerate(zones.tolist()):
            lib.DGGRS_getZoneWGS84Centroid(g.impl, z, c)
            cen.append((c.lat, c.lon))
            ec.append(lib.DGGRS_countZoneEdges(g.impl, z))
            na.append(lib.DGGRS_getZoneArea(g.impl, z))
            rings[0].append(ring(g, z, 0))
            rings[8].append(ring(g, z, 8))
            if k % 10 == 0:
                rings[128].append(ring(g, z, 128))
        res[f"{name}_zones"] = zones
        res[f"{name}_centroids"] = np.array(cen)
        res[f"{name}_edges"] = np.array(ec)
        res[f"{name}_areas"] = np.array(na)
        for r, lst in rings.items():
            res[f"{name}_ring{r}_counts"] = np.array([len(x) for x in lst])
            res[f"{name}_ring{r}"] = np.concatenate(lst)
        if name == "rhealpix":
            proj = dggal.rHEALPixProjection()
            buf = ffi.new("eC_Pointd[16]")
            vin = ffi.new("eC_Pointd *")
            o = ffi.new("eC_GeoPoint *")
            pts = []
            for z in zones.tolist():
                n = lib.DGGRS_getZoneCRSVertices(g.impl, z, 0, buf)
                for k in range(n):
                    vin.x, vin.y = buf[k].x, buf[k].y
                    lib.HEALPixProjection_inverse(proj.impl, vin, o, False)
                    pts.append((buf[k].x, buf[k].y, o.lat, o.lon))
            res["rhealpix_crs_inverse"] = np.array(pts)
        print(name, level, len(zones), "zones", flush=True)
    import importlib.metadata as md
    res["version"] = np.array([md.version("dggal"), md.version("ecrt")])
    np.savez_compressed(out, **res)


def diff(a, b):
    A, B = np.load(a), np.load(b)
    print("versions:", list(A["version"]), "vs", list(B["version"]))
    same = True
    for k in sorted(A.files):
        if k == "version":
            continue
        x, y = A[k], B[k]
        if x.shape != y.shape:
            print(f"{k:32s} SHAPE {x.shape} vs {y.shape}")
            same = False
            continue
        if x.dtype.kind in "iu":
            nd = int(np.count_nonzero(x != y))
            print(f"{k:32s} {'identical' if nd == 0 else f'{nd} differ'}")
        else:
            d = np.nanmax(np.abs(x - y)) if x.size else 0.0
            print(f"{k:32s} max |diff| = {d:.3e}")
            nd = d > 0
        same &= not nd
    print("ALL IDENTICAL" if same else "DIFFERENCES FOUND")


if __name__ == "__main__":
    if sys.argv[1] == "--diff":
        diff(sys.argv[2], sys.argv[3])
    else:
        dump(sys.argv[1])
