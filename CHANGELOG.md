# Changelog

## 0.5.1 - 2026-12-10

Faster point lookup and boundary polygons; every answer is unchanged.

- Point to zone lookup on the default grid (aperture 4, slice-and-dice) is
  about 1.5x faster at levels 4-6, 3-6x faster at levels 7-14 and about 2x
  faster above level 14 on one thread (for example level 9: 11.6 to 2.2
  microseconds per point; level 14: 11 to 2.2).
- Every face of that grid up to level 14 was checked exhaustively against the
  strict local Delaunay test (minimum relative margin 0.468, the same at every
  level from 10 to 14), so lookup and boundaries no longer repeat the check up
  to that level (`VERIFIED_A4_SLICE_DICE_LEVEL`,
  `HexA3::verified_delaunay_level`). Above level 14 it still runs, on the
  sites the lookup has already evaluated. The check can be re-run with the
  ignored test `exhaustive_a4_slice_dice_delaunay` or
  `examples/verify_delaunay_levels.rs` (optional start level).
- Boundary polygons are computed from integer lattice coordinates once a level
  has more cells than a quarter of the site budget (level 7 and above by
  default), with bit-identical vertices: about 2x faster at levels 7-9.
- Aperture-4 sites are computed from exact integer lattice coordinates
  (bit-identical to before), and, where a level does not fit in the site
  cache, lookup first tries a lattice fast path that evaluates the seven
  candidate sites directly and falls back to the full nearest-site walk when
  the answer is not clear-cut.
- A full site cache is cleared and reused instead of rebuilt; the base-face
  search precomputes its edge planes; neighbour walks no longer allocate.
- New example `lookup_profile` (timing plus an answer checksum).

## 0.5.0 - 2026-12-06

Initial public release.

- Rust core library `catalan_dggs` (package `catalan-dggs`): pentakis-dodecahedron
  primal–dual grid with apertures 3, 4, 7 and 13, slice-and-dice and
  C<sup>1</sup>-smooth maps, Voronoi zones with twelve pentagons, native grid API
  (lookup, polygons, neighbours, hierarchy, GeoJSON export, region covering,
  multi-threaded bulk queries), conservative overlap-area transfer, WGS84
  geodesics, and the `amr`, `dec`, `codec`, `remap`, `spatiotemporal` and
  `orbital` modules.
- `mbd` command-line tool.
- `catalan-dggs-ffi` C-ABI crate.
- `catalan-dggs-gpu` Python package: tinygrad hexagon/pentagon operators,
  hierarchy transfer, finite-volume operators, and PyTorch/host modules.
- Examples, integration and property tests, documentation, experiment bundles
  (theory certificates, benchmarks, equivalence studies).
- `reproducibility/primal-dual-grid/`: scripts, recorded results and figures
  that reproduce the accompanying CAGD paper.
