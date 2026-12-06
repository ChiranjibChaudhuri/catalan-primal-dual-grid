# Changelog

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
