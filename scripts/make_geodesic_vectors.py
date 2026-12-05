"""Generate `tests/fixtures/geodesic-wgs84-vectors.json` from the reference
`geographiclib` package (a generation-time tool only, not a dependency).

    python scripts/make_geodesic_vectors.py [--output PATH] [--seed N]

The output is deterministic for a given seed and `geographiclib` version.
Every number is written as a JSON string holding 17 significant digits, so a
reader can parse it with correct rounding and recover the exact f64 the
reference was evaluated on (`f64::from_str` in Rust, `float` in Python).

Inverse cases (`inverse`, fields `category lat1 lon1 lat2 lon2 s12 azi1 azi2`):
  random       1000  uniform on the sphere
  sub_metre     200  separation under 1 m
  sub_km        200  separation under 1 km
  antipodal     300  lon12 in [179, 180], lat2 within 1 deg of -lat1; 60 of
                     them within 1e-3 deg or less of exactly antipodal
  equatorial    100  both points on the equator, including lon12 = 180
  meridional    100  lon12 = 0 or 180 (across a pole)
  pole          100  one or both endpoints at a pole
  coincident     12  identical points, including longitudes 360 apart

Direct cases (`direct`, fields `lat1 lon1 azi1 s12 lat2 lon2 azi2`): 200
random starts with distances up to 30,000 km (past the antipode), checked
against the reference's direct solution rather than against an inverse case.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from geographiclib import __version__ as geographiclib_version
from geographiclib.geodesic import Geodesic

A = 6378137.0
F = 1.0 / 298.257223563
G = Geodesic(A, F)
INVERSE_FIELDS = ["category", "lat1", "lon1", "lat2", "lon2", "s12", "azi1", "azi2"]
DIRECT_FIELDS = ["lat1", "lon1", "azi1", "s12", "lat2", "lon2", "azi2"]


def num(x: float) -> str:
    text = "%.17g" % x
    assert float(text) == x, (x, text)
    return text


def random_lat(rng: random.Random) -> float:
    return math.degrees(math.asin(2.0 * rng.random() - 1.0))


def random_lon(rng: random.Random) -> float:
    return rng.uniform(-180.0, 180.0)


def inverse_record(category: str, lat1: float, lon1: float, lat2: float, lon2: float) -> list[str]:
    r = G.Inverse(lat1, lon1, lat2, lon2)
    return [category] + [num(v) for v in (lat1, lon1, lat2, lon2, r["s12"], r["azi1"], r["azi2"])]


def wrap(lon: float) -> float:
    lon = math.remainder(lon, 360.0)
    return 180.0 if lon == -180.0 else lon


def clamp_lat(lat: float) -> float:
    return max(-90.0, min(90.0, lat))


def short_pairs(rng: random.Random, n: int, max_s: float, category: str) -> list[list[str]]:
    out = []
    for _ in range(n):
        lat1, lon1 = random_lat(rng), random_lon(rng)
        # Log-uniform separations from 1 mm (sub-metre) or 1 m (sub-km).
        lo = 1e-3 if max_s <= 1.0 else 1.0
        s = math.exp(rng.uniform(math.log(lo), math.log(max_s)))
        d = G.Direct(lat1, lon1, rng.uniform(-180.0, 180.0), s)
        out.append(inverse_record(category, lat1, lon1, d["lat2"], d["lon2"]))
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=root / "tests" / "fixtures" / "geodesic-wgs84-vectors.json")
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    inverse: list[list[str]] = []

    for _ in range(1000):
        inverse.append(inverse_record("random", random_lat(rng), random_lon(rng), random_lat(rng), random_lon(rng)))
    inverse += short_pairs(rng, 200, 1.0, "sub_metre")
    inverse += short_pairs(rng, 200, 1000.0, "sub_km")

    for i in range(300):
        lat1, lon1 = rng.uniform(-90.0, 90.0), random_lon(rng)
        sign = rng.choice((-1.0, 1.0))
        if i < 240:
            dlat, dlon = rng.uniform(-1.0, 1.0), rng.uniform(179.0, 180.0)
        else:
            # Within 1e-3 deg of exactly antipodal, down to 1e-12 deg.
            dlat = rng.choice((-1.0, 1.0, 0.0)) * 10.0 ** rng.uniform(-12.0, -3.0)
            dlon = 180.0 - rng.choice((1.0, 0.0)) * 10.0 ** rng.uniform(-12.0, -3.0)
        inverse.append(inverse_record("antipodal", lat1, lon1, clamp_lat(-lat1 + dlat), wrap(lon1 + sign * dlon)))

    equatorial_lon12 = [180.0, 179.9, 179.5, 179.4, 179.39, 179.0, 90.0, 0.0, 1e-9, 1e-3]
    for i in range(100):
        lon1 = random_lon(rng)
        lon12 = equatorial_lon12[i] if i < len(equatorial_lon12) else rng.uniform(0.0, 180.0)
        lon12 *= rng.choice((-1.0, 1.0))
        inverse.append(inverse_record("equatorial", 0.0, lon1, 0.0, wrap(lon1 + lon12)))

    for i in range(100):
        lon1 = random_lon(rng)
        lon2 = lon1 if i % 2 == 0 else wrap(lon1 + 180.0)
        inverse.append(inverse_record("meridional", random_lat(rng), lon1, random_lat(rng), lon2))

    for i in range(100):
        pole = rng.choice((-90.0, 90.0))
        if i < 10:
            other_lat = rng.choice((-90.0, 90.0))
        elif i < 20:
            other_lat = pole - math.copysign(10.0 ** rng.uniform(-9.0, -1.0), pole)
        else:
            other_lat = random_lat(rng)
        lon1, lon2 = random_lon(rng), random_lon(rng)
        if i % 2 == 0:
            inverse.append(inverse_record("pole", pole, lon1, other_lat, lon2))
        else:
            inverse.append(inverse_record("pole", other_lat, lon1, pole, lon2))

    for i in range(12):
        lat, lon = (random_lat(rng), random_lon(rng)) if i >= 4 else ([0.0, 90.0, -90.0, 45.0][i], 10.0)
        lon2 = lon + 360.0 if i % 3 == 1 and lon <= 0.0 else lon
        inverse.append(inverse_record("coincident", lat, lon, lat, lon2))

    direct = []
    for _ in range(200):
        lat1, lon1, azi1 = random_lat(rng), random_lon(rng), rng.uniform(-180.0, 180.0)
        s12 = rng.uniform(0.0, 3.0e7)
        d = G.Direct(lat1, lon1, azi1, s12)
        direct.append([num(v) for v in (lat1, lon1, azi1, s12, d["lat2"], d["lon2"], d["azi2"])])

    lines = [
        "{",
        '  "description": "WGS84 geodesic reference vectors; numbers are decimal strings with 17 significant digits",',
        f'  "generator": "scripts/make_geodesic_vectors.py --seed {args.seed}",',
        f'  "reference": "geographiclib {geographiclib_version} (Python)",',
        f'  "a": "{num(A)}",',
        f'  "f": "{num(F)}",',
        f'  "inverse_fields": {json.dumps(INVERSE_FIELDS)},',
        '  "inverse": [',
    ]
    lines += ["    " + json.dumps(r) + ("," if i + 1 < len(inverse) else "") for i, r in enumerate(inverse)]
    lines += ["  ],", f'  "direct_fields": {json.dumps(DIRECT_FIELDS)},', '  "direct": [']
    lines += ["    " + json.dumps(r) + ("," if i + 1 < len(direct) else "") for i, r in enumerate(direct)]
    lines += ["  ]", "}", ""]
    args.output.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {len(inverse)} inverse and {len(direct)} direct cases to {args.output}")


if __name__ == "__main__":
    main()
