"""Independent optional GIS QA; requires shapely and geographiclib.

Run after building mbd. Sphere mode isolates export from the authalic mapping.
Checks validity, orientation, global coverage and independent geodesic area.
Use --matrix --max-level 2 --segments 1 3 16 31 for export regressions
across the default Catalan grid and legacy apertures on both surfaces.
"""
import argparse
import json
import math
import os
import subprocess
from itertools import product
from pathlib import Path

from geographiclib.geodesic import Geodesic
from shapely.geometry import shape
from shapely import union_all
from shapely.validation import explain_validity


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=root / "target" / "release" / ("mbd.exe" if os.name == "nt" else "mbd"))
    parser.add_argument("--max-level", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--matrix", action="store_true", help="include legacy apertures, both geometry policies and both surfaces")
    parser.add_argument("--segments", type=int, nargs="+", default=[16])
    args = parser.parse_args()
    configurations = [("triangle", ["--family", "triangle"]), ("catalan-a4", [])]
    if args.matrix:
        configurations += [
            (f"icosahedron-a{aperture}-{geometry}",
             ["--base", "icosahedron", "--family", "hex", "--aperture", str(aperture), "--hex-geometry", geometry])
            for aperture in (3, 4, 7, 13) for geometry in ("interpolating", "intrinsic")
        ]
    results = []
    for (family, options), surface, segments, level in product(
        configurations, ("sphere", "authalic") if args.matrix else ("sphere",),
        args.segments, range(args.max_level + 1)
    ):
        context = (family, surface, segments, level)
        geodesic = Geodesic(1, 0) if surface == "sphere" else Geodesic.WGS84
        sphere_area = 4 * math.pi * (1 if surface == "sphere" else 6371007.180918474 ** 2)
        command = [str(args.binary), *options, "--surface", surface, "grid", str(level), "--segments", str(segments), "--max-visits", "20000000"]
        document = json.loads(subprocess.check_output(command))
        areas = []
        geometries = []
        polygon_count = 0
        for feature in document["features"]:
            geometry = feature["geometry"]
            polygon = shape(geometry)
            assert polygon.is_valid, (*context, feature["id"], explain_validity(polygon))
            assert not polygon.is_empty and polygon.area > 0
            geometries.append(polygon)
            for part in ([polygon] if polygon.geom_type == "Polygon" else polygon.geoms):
                assert part.exterior.is_ccw, (*context, feature["id"], "clockwise exterior")
            parts = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
            for rings in parts:
                assert len(rings) == 1
                ring = rings[0]
                assert ring[0] == ring[-1]
                accumulator = geodesic.Polygon()
                for longitude, latitude in ring:
                    assert -180 <= longitude <= 180 and -90 <= latitude <= 90
                    accumulator.AddPoint(latitude, longitude)
                _, _, area = accumulator.Compute(False, True)
                assert area > 0, (*context, feature["id"], area)
                areas.append(area)
                polygon_count += 1
        area = math.fsum(areas)
        error = abs(area / sphere_area - 1)
        assert error < 1e-9, (*context, area, error)
        # GEOS floating overlay can invent whole-cell holes for almost shared
        # edges, even with individually valid polygons and exact area closure.
        # Use a 1e-12-degree lattice for the overlay only;
        # validity, orientation and geodesic area above use untouched exports.
        union = union_all(geometries, grid_size=1e-12)
        planar_area = math.fsum(p.area for p in geometries)
        gap = abs(union.area / 64800 - 1)
        overlap = abs(planar_area - union.area) / 64800
        assert gap < 1e-12 and overlap < 1e-12, (*context, gap, overlap)
        record = dict(family=family, surface=surface, segments=segments, level=level, features=len(document["features"]), polygons=polygon_count, area_steradians=area * (4 * math.pi) / sphere_area, relative_closure_error=error, geographic_gap_fraction=gap, geographic_overlap_fraction=overlap, overlay_grid_degrees=1e-12)
        results.append(record)
        print(json.dumps(record), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
