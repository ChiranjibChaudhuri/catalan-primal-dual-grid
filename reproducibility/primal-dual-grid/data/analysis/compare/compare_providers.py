"""Zone ring providers: every grid delivered as unit-sphere rings (great-arc
chords), published centres and topological edge counts.

Grids
-----
cpdg-a4         CPDG aperture 4, Rust export (rust_export/), great-arc polygons
mbd-analytic16  triangular MBD on the frequency-16 analytic pentakis base
mbd-paper4      triangular MBD on the P R^4 M_s base
h3              h3-py cell_to_boundary (gnomonic great-arc polygons)
isea3h, ivea3h  DGGAL getZoneRefinedWGS84Vertices(zone, r): r points per edge
rhealpix        DGGAL native-plane corners, r points per edge interpolated
                linearly in the rHEALPix plane, DGGAL inverse projection
                (workaround: dggal 0.0.6 still ignores edgeRefinement for rHEALPix)
DGGAL output is WGS84 geodetic; it is mapped back to the authalic sphere
(the sphere on which these grids are defined) with compare_common.geodetic_to_authalic.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from compare_common import authalic_to_geodetic, geodetic_to_authalic, latlon_to_xyz

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("COMPARE_CACHE", HERE / "cache"))
EXPORTER = HERE / "rust_export" / "target" / "release" / (
    "compare-export.exe" if os.name == "nt" else "compare-export")

CURVED = {"isea3h", "ivea3h", "rhealpix"}


# ---------------------------------------------------------------- Rust grids
def rust_export_dir(grid, level):
    d = CACHE / f"{grid}-L{level}"
    if not (d / "meta.json").exists():
        subprocess.run([str(EXPORTER), "export", grid, str(level), str(d)], check=True)
    return d


class RustGrid:
    def __init__(self, grid, level):
        d = rust_export_dir(grid, level)
        self.meta = json.loads((d / "meta.json").read_text())
        self.centers = np.array(np.memmap(d / "centers.f64", dtype="<f8", mode="r").reshape(-1, 3))
        self.counts = np.fromfile(d / "counts.u32", dtype="<u4").astype(np.int64)
        self.verts = np.memmap(d / "vertices.f64", dtype="<f8", mode="r").reshape(-1, 3)
        self.lib_area = np.fromfile(d / "lib_area.f64", dtype="<f8")
        self.native_area = self.lib_area
        self.n = len(self.counts)
        self.edge_class = self.counts.copy()
        self.off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.counts, out=self.off[1:])

    def rings(self, idx, r=None):
        idx = np.asarray(idx)
        cnt = self.counts[idx]
        if len(idx) and np.all(np.diff(idx) == 1):
            return np.array(self.verts[self.off[idx[0]]:self.off[idx[-1] + 1]]), cnt
        parts = [self.verts[self.off[i]:self.off[i + 1]] for i in idx]
        return np.concatenate(parts), cnt


# ---------------------------------------------------------------- H3
class H3Grid:
    def __init__(self, level, light=False):
        import h3
        self.h3 = h3
        cells = sorted(c for root in h3.get_res0_cells() for c in h3.cell_to_children(root, level))
        if len(cells) != h3.get_num_cells(level) or len(set(cells)) != len(cells):
            raise ValueError("H3 complete enumeration failed")
        self.cells = cells
        self.n = len(cells)
        if light:
            return
        ll = np.radians(np.array([h3.cell_to_latlng(c) for c in cells]))
        self.centers = latlon_to_xyz(ll[:, 0], ll[:, 1])
        self.edge_class = np.array([5 if h3.is_pentagon(c) else 6 for c in cells])
        self.native_area = np.array([h3.cell_area(c, unit="rads^2") for c in cells])

    def rings(self, idx, r=None):
        parts, cnt = [], []
        for i in idx:
            b = np.radians(np.array(self.h3.cell_to_boundary(self.cells[i])))
            parts.append(latlon_to_xyz(b[:, 0], b[:, 1]))
            cnt.append(len(b))
        return np.concatenate(parts), np.array(cnt, dtype=np.int64)


# ---------------------------------------------------------------- DGGAL
_DG = {}


def _dggal():
    if not _DG:
        import dggal
        from dggal import Application, pydggal_setup
        import ecrt.ecrt as E
        app = Application(appGlobals=vars(dggal))
        pydggal_setup(app)
        _DG.update(dggal=dggal, app=app, E=E, OFF=E.lib.class_Array.offset)
    return _DG


def _array(ptr, dtype, width):
    d = _dggal()
    E = d["E"]
    s = E.ffi.cast("struct class_members_Array *", E.ffi.cast("char *", ptr) + d["OFF"])
    out = np.frombuffer(E.ffi.buffer(s.array, s.count * width), dtype=dtype).copy()
    return out


class DggalGrid:
    def __init__(self, name, level, light=False):
        d = _dggal()
        dg = d["dggal"]
        from dggal.dggal import ffi, lib
        self.ffi, self.lib, self.E = ffi, lib, d["E"]
        self.name, self.level = name, level
        self.g = {"isea3h": dg.ISEA3H, "ivea3h": dg.IVEA3H, "rhealpix": dg.rHEALPix}[name]()
        g = self.g
        if name == "rhealpix":
            self.proj = dg.rHEALPixProjection()
        a = g.listZones(level, None)
        self.zones = _array(a.impl, np.uint64, 8)
        lib.Instance_delete(a.impl)
        self.n = len(self.zones)
        if self.n != g.countZones(level) or len(np.unique(self.zones)) != self.n:
            raise ValueError(f"{name} L{level}: complete enumeration failed")
        if light:
            return
        c = ffi.new("eC_GeoPoint *")
        lat = np.empty(self.n)
        lon = np.empty(self.n)
        ec = np.empty(self.n, dtype=np.int64)
        na = np.empty(self.n)
        for k, z in enumerate(self.zones.tolist()):
            lib.DGGRS_getZoneWGS84Centroid(g.impl, z, c)
            lat[k], lon[k] = c.lat, c.lon
            ec[k] = lib.DGGRS_countZoneEdges(g.impl, z)
            na[k] = lib.DGGRS_getZoneArea(g.impl, z)
        self.centers = latlon_to_xyz(geodetic_to_authalic(lat), lon)
        self.edge_class = ec
        # DGGAL's own zone areas (m^2 on the WGS84 authalic sphere), rescaled
        # so that they sum to 4 pi, for comparison with the measured areas.
        self.native_area = na * (4.0 * np.pi / math.fsum(na.tolist()))

    def _geo(self, ll):
        return latlon_to_xyz(geodetic_to_authalic(ll[:, 0]), ll[:, 1])

    def rings(self, idx, r):
        lib, g = self.lib, self.g
        parts, cnt = [], []
        if self.name == "rhealpix":
            buf = self.ffi.new("eC_Pointd[16]")
            vin = self.ffi.new("eC_Pointd *")
            out = self.ffi.new("eC_GeoPoint *")
            t = np.arange(r) / r
            for i in idx:
                n = lib.DGGRS_getZoneCRSVertices(g.impl, int(self.zones[i]), 0, buf)
                P = np.array([(buf[k].x, buf[k].y) for k in range(n)])
                Q = np.roll(P, -1, axis=0)
                pts = (P[:, None, :] + t[None, :, None] * (Q - P)[:, None, :]).reshape(-1, 2)
                ll = np.empty((len(pts), 2))
                for k, (x, y) in enumerate(pts.tolist()):
                    vin.x, vin.y = x, y
                    if not lib.HEALPixProjection_inverse(self.proj.impl, vin, out, False):
                        raise ValueError("rHEALPix inverse projection failed")
                    ll[k] = out.lat, out.lon
                parts.append(ll)
                cnt.append(len(ll))
        else:
            E = self.E
            off = _dggal()["OFF"]
            for i in idx:
                a = lib.DGGRS_getZoneRefinedWGS84Vertices(g.impl, int(self.zones[i]), r)
                s = E.ffi.cast("struct class_members_Array *", E.ffi.cast("char *", a) + off)
                m = s.count
                ll = np.frombuffer(E.ffi.buffer(s.array, m * 16), dtype=np.float64).reshape(m, 2).copy()
                E.lib.Instance_delete(a)
                if m > 1 and np.array_equal(ll[0], ll[-1]):
                    ll = ll[:-1]
                parts.append(ll)
                cnt.append(len(ll))
        ll = np.concatenate(parts)
        return self._geo(ll), np.array(cnt, dtype=np.int64)

    def native_ring(self, i):
        """DGGAL's default refined WGS84 ring (edgeRefinement 0), for cross-checks."""
        a = self.lib.DGGRS_getZoneRefinedWGS84Vertices(self.g.impl, int(self.zones[i]), 0)
        ll = _array(a, np.float64, 16).reshape(-1, 2)
        self.E.lib.Instance_delete(a)
        return self._geo(ll)


def make_grid(name, level, light=False):
    if name in ("cpdg-a4", "mbd-analytic16", "mbd-paper4"):
        return RustGrid(name, level)
    if name == "h3":
        return H3Grid(level, light)
    if name in CURVED:
        return DggalGrid(name, level, light)
    raise ValueError(name)
