# Catalan primal–dual grid

A software package for a predominantly hexagonal discrete global grid system
(DGGS) on the sphere. The grid is built on the pentakis dodecahedron (a
Catalan solid), refined with aperture 3, 4, 7 or 13, and mapped onto the
sphere; its zones are the spherical Voronoi cells of the mapped lattice sites
(the dual of the mapped triangulation), with exactly twelve pentagons and
certified level-independent area bounds. The package provides conservative
transfer between non-nested levels and optional GPU operators.

It consists of a native Rust core library, the `mbd` command-line tool, a C-ABI
FFI crate, an optional Python/tinygrad operator package, examples, tests,
documentation and the experiments behind the published numbers.

**Status:** Research software. Interfaces and identifiers may still change
before an archived release. The construction and its theory are described in
the paper "A Catalan primal–dual grid on the sphere: Voronoi zones with
certified level-independent area bounds" (Chaudhuri; preprint on arXiv, link
to be added; submitted to *Computer Aided Geometric Design*). The numbers,
tables and figures of that paper are reproduced by
[`reproducibility/primal-dual-grid/`](reproducibility/primal-dual-grid); see
[Reproducing the CAGD paper results](#reproducing-the-cagd-paper-results).

<p align="center">
  <img src="docs/figures/hero_levels.png" width="100%"
       alt="Aperture-4 Catalan DGGS at levels 0 to 3 on the globe; the twelve pentagons are orange">
</p>
<p align="center">
  <img src="docs/figures/hero_regions.png" width="70%"
       alt="Level 4 tinted by level-0 region, and a level-6 GeoJSON export over Europe">
</p>

*Default aperture-4 grid. Top: levels 0–3 (32, 122, 482 and 1,922 zones);
the twelve pentagons (orange) stay at the seed's degree-five vertices. Bottom:
level 4 (7,682 zones) tinted by nearest level-0 zone, and a level-6 GeoJSON
export over Europe (2,551 zones, CRS84; the colour is an illustrative kernel
field, not observed data).*

## Overview

The pentakis dodecahedron is refined with aperture 3, 4, 7 or 13; the refined
vertices are mapped once onto the sphere by the vertex-oriented
slice-and-dice projection; and the zones are their spherical nearest-site
(Voronoi) cells, i.e. the dual of the mapped triangulation. Every intrinsic
level is a conforming triangulation with exactly twelve degree-five vertices
and N<sub>L</sub> = 30·a<sup>L</sup> + 2 sites, so each level has exactly
twelve pentagons and the rest hexagons. True nearest-site cell areas are
bounded above and below independently of level, and for aperture 4 the
area coefficient of variation (CV) tends to zero.

The implementation provides native polygons, point lookup, GeoJSON export,
conservative transfer between non-nested levels and GPU operators. Native
polygons match an independent Voronoi reference on all 17,848 zones of 14
low-level configurations. Over all 1,966,082 level-8 native polygons the area
CV is 0.029%, against 13.3% for H3 resolution 5 at similar cell area. Four
open global datasets illustrate the workflow. Population and
seismic-moment-proxy totals are conserved to rounding, but overlap restriction
differs from direct quantization by a minimum net redistribution of
8.8–11.0% of the population. Point lookup is slower than IVEA3H and H3.

The construction extends the triangular mesh-based DGGS of Wecker, Hall and
Samavati (2024), whose slice-and-dice base this repository also reproduces.

## Features

- **Grid construction.** Aperture 3, 4, 7 and 13 primal lattices on the
  pentakis dodecahedron; vertex-oriented slice-and-dice map (and an
  I<sub>h</sub>-symmetric C<sup>1</sup>-smooth variant); hexagon/pentagon
  Voronoi zones; exact integer indexing and stable text IDs.
- **Native grid API** (`catalan_dggs::native`). Point to zone lookup, zone
  centres, polygons, neighbours with reciprocal slots, areas and metrics,
  hierarchy relations, compaction, GeoJSON export, polygon/path/disk covering
  and multi-threaded bulk queries.
- **Conservative transfer.** Exact spherical overlap-area weights between
  non-nested levels; universal polygon-overlay remapping from latitude–longitude
  rasters (`remap`).
- **Further modules.** Conforming adaptive refinement (`amr`), mimetic discrete
  exterior calculus and a shallow-water solver (`dec`), a conservation-guaranteed
  wavelet shard codec (`codec`), space-time and satellite-swath indexing
  (`spatiotemporal`, `orbital`) and WGS84 geodesics (`geodesic`).
- **`mbd` command-line tool.** Zone lookup, GeoJSON export, regions, hierarchy,
  stencils, validation, remapping and more (`mbd --help` lists all commands).
- **C-ABI FFI crate** ([`crates/catalan-dggs-ffi/`](crates/catalan-dggs-ffi)).
  Bulk zero-copy lookup, spatiotemporal encoding and conservative remapping.
- **Optional GPU operators** (Python package `catalan_dggs_gpu`). Hexagon and
  pentagon convolution stencils, multiscale restriction/prolongation, finite-volume
  operators and PyTorch interoperability on tinygrad/CUDA.
- **Validation material.** Interval-arithmetic certificates, an independent
  Voronoi reference, comparisons with H3, ISEA3H, IVEA3H and rHEALPix, and
  recorded benchmark bundles under [`experiments/`](experiments/).

## Installation

Requirements: Rust 1.85 or later (the paper used 1.98.0; `Cargo.lock` is
committed). Python 3.11 or later is needed only for the GPU package and the
reproducibility scripts.

From the package registries (the PyPI package is published; the crates.io release is pending, so build mbd from source as below until then):

```text
cargo install catalan-dggs            # installs the mbd command-line tool
cargo add catalan-dggs                # use the Rust library in a project
pip install catalan-dggs-gpu          # optional GPU package (Python 3.11+)
```

From source:

```text
git clone https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid
cd catalan-primal-dual-grid
cargo build --release --locked --bin mbd
cargo run --release --bin mbd -- --help
```

There is no DGGAL runtime dependency. The C-ABI library
(`crates/catalan-dggs-ffi`) is built from source only.

The optional GPU package pins tinygrad 0.14.0 and NumPy 2.2.6; PyTorch is an
optional extra used only for interoperability and reference benchmarks. For an
editable install from a clone, in an isolated environment:

```text
python -m venv target/tinygrad-venv
target/tinygrad-venv/Scripts/python -m pip install -e gpu     # Windows
target/tinygrad-venv/bin/python -m pip install -e gpu         # Linux, macOS
```

The tinygrad operators default to the CUDA device; no GPU driver is installed
by the package. The Python package reads grid topology from the `mbd` binary,
so build it first. See [`gpu/README.md`](gpu/README.md).

## Quick start

### Command line

The default grid is the aperture-4 Catalan primal–dual grid on the WGS84
authalic sphere. Level 0 has 20 hexagons and 12 pentagons. There is no
base-refinement offset. Level 12 has a mean area of about 1 km².

```text
mbd info
mbd level 12                                  # counts, mean area, scale
mbd zone 43.65,-79.38 8                       # locate (EPSG:4326 lat,lon) at level 8
mbd validate 3
mbd grid 6 --bbox 34,-12,62,32 -o europe.geojson
mbd configuration-snapshot -o configuration.json
mbd --snapshot configuration.json stencil 12 --zones core-ids.json
```

Regions, distances and the data modules have commands too:

```text
mbd cover region.geojson 8 --mode center      # polygon -> cells (also intersects, within)
mbd trace route.geojson 8                     # line -> cells in path order
mbd buffer 48.85,2.35 100000 8                # cells within 100 km of a point
mbd geodesic 45.5,-73.6 48.85,2.35            # WGS84 distance and azimuths
mbd remap-latlon field.json 5 --nlon 360 --nlat 180
mbd codec-encode field.json -o field.shard --level 5 --coarse-level 2 --tolerance 1e-3
mbd dec-complex 3 -o dec.json                 # also amr-mesh, st-encode, st-decode, swath
```

`cover` reads a GeoJSON polygon (longitude, latitude). Edges are great-circle
arcs unless `--edges lonlat` asks for straight lines in longitude–latitude.
The interior is the smaller side of the ring unless `--orientation right-hand`
is given, so a wrongly wound ring still means the region it encloses.

The explicit equivalent of the default is
`--family hex4 --base catalan --hex-geometry slice-dice` (and
`--hex-geometry smooth-catalan` selects the $I_h$-symmetric $C^1$-smoothed
`SmoothCatalan` geometry, also exposed via `NativeGrid::smooth_catalan_grid()`).
`--aperture 3|4|7|13` selects another primal lattice. Historical recipes and
IDs remain available through explicit options and snapshots. See
[docs/PRIMAL_DUAL_DEFAULT.md](docs/PRIMAL_DUAL_DEFAULT.md) and
[docs/NATIVE_API.md](docs/NATIVE_API.md).

### Rust

```rust
use catalan_dggs::{geographic::Crs, native::NativeGrid};
let grid = NativeGrid::default_grid()?;
assert_eq!(grid.count_zones(0)?, 32);
assert_eq!(grid.count_zones(12)?, 503_316_482);
let zone = grid.zone_from_crs(8, Crs::Crs84, [-79.38, 43.65])?; // lon, lat
let ring = grid.zone_vertices_crs(zone, Crs::Crs84)?;
let neighbours = grid.neighbors(zone)?;
let area_m2 = grid.area(zone)?;
let id = grid.text_id(zone)?;
assert_eq!(grid.parse_id(&id)?, zone);
# Ok::<(), Box<dyn std::error::Error>>(())
```

The lower-level APIs (`BimCell`, `Mbd`, `HexCell`, `HexA3`, `HexLevel`) remain
available, including the triangular MBD reference and exact rational indexing:

```rust
use catalan_dggs::{bim::BimCell, dggs::Mbd, hex_a3::HexA3,
                   polyhedra::icosahedron, Vec3};
let base = icosahedron();
let triangles = Mbd::new(base.clone())?;
let point = Vec3::new(1.0, 2.0, 3.0).normalize();
let cell = triangles.point_to_cell(point, 12)?;
let corners = triangles.vertices(cell)?;
let neighbors = triangles.neighbors(cell)?;
let children = cell.children()?;
// Exact rational input; no floating point in ID generation.
let exact = BimCell::from_rational(0, 12, [1, 2, 3], 6)?;
let hexes = HexA3::new(base)?;
// Explicit cell budget, checked before allocating the realization.
let level = hexes.materialize(4, 1000)?;
let hex = level.point_to_cell(point)?;
let polygon = level.boundary(hex)?;
let shared_parents = hexes.parents(hex)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`cargo run --release --example inspect` runs a short demonstration.

Region covering, multi-threaded bulk queries and ellipsoidal geodesics:

```rust
use catalan_dggs::{
    geodesic::Ellipsoid,
    geographic::Crs,
    native::{
        NativeGrid,
        bulk::Threads,
        region::{CoverMode, EdgeKind, RingOrientation, SphericalRegion},
    },
};
let grid = NativeGrid::default_grid()?;
// A polygon in longitude, latitude. Edges are great-circle arcs.
let ring = [[-5.0, 42.3], [8.2, 42.3], [8.2, 51.1], [-5.0, 51.1]];
let region = SphericalRegion::from_crs(
    grid.surface(),
    Crs::Crs84,
    &ring,
    &[],
    EdgeKind::GreatCircle,
    RingOrientation::SmallerSide,
    10_000,
)?;
let cells = grid.cover_region(6, &region, CoverMode::Center)?;
assert_eq!(cells.len(), 236);
// Bulk queries use several threads for large batches and return exactly what
// a serial loop would, in input order.
let centres = grid.centers_bulk(&cells, Threads::Auto)?;
assert_eq!(grid.points_to_zones_bulk(6, &centres, Threads::Auto)?, cells);
// Distance on the WGS84 ellipsoid, Montreal to Paris.
let line = Ellipsoid::WGS84.inverse(45.5, -73.6, 48.85, 2.35)?;
assert!((line.distance_m - 5_523_552.05).abs() < 0.01);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Bulk calls read the thread count from `CATALAN_NUM_THREADS`, or from
`native::bulk::set_default_threads`; batches under 2,048 items stay on the
calling thread.

### Python

The Python package builds on the topology exported by `mbd` (here a 1,922-zone
level-3 grid) and runs on any tinygrad device; the CPU device is used below, and
the tested path is CUDA.

```python
from catalan_dggs_gpu import Stencil, HexConv
from tinygrad import Tensor

s = Stencil.from_native("target/release/mbd", 3)   # target/release/mbd.exe on Windows
x = Tensor.randn(1, s.input_count, 4, device="CPU")
conv = HexConv(s, 4, 8, mode="isotropic", dtype="float32", device="CPU")
y = conv(x)                                         # shape (1, 1922, 8)
```

See [`gpu/README.md`](gpu/README.md) for training, inference replay,
hierarchy operators, finite-volume operators and the extended modules.

### Numerical conventions

- Index combinatorics and rational encoding are exact. Spherical coordinates,
  distances and areas use f64.
- A point near a numerical boundary may be assigned to an incident cell.
  Ties are broken deterministically (lowest face or vertex ID).
- Resolutions 0–30 are supported, subject to checked u64 domain sizes. Fine
  levels support bounded, budgeted queries, not whole-globe materialization.
  Requests that exceed the limits fail with an error.

## Repository layout

| Path | Contents |
|---|---|
| [`src/`](src/) | Rust crate `catalan_dggs`: meshes, slice-and-dice map, hexagonal duals, native grid API, lookup, export, plus `amr` (2:1 red-green conforming primal-Delaunay / dual-Voronoi AMR), `spatiotemporal` (CFL-coupled 128-bit 4D indexing), `dec` (mimetic DEC, spherical HHD, and TRiSK shallow-water solver), `smooth_map` ($I_h$-symmetric $C^1$-smooth analytic map), `codec` (conservation-guaranteed spherical wavelet Zarr-V3 shard codec), `remap` (universal spherical polygon-overlay conservative remapper), `orbital` (4D LEO satellite swath & 3D+1D UAV corridor indexing), `native::region` (polygon, path and metric-disk covering), `native::bulk` (multi-threaded bulk queries), and `geodesic` (WGS84 geodesics) |
| [`crates/catalan-dggs-ffi/`](crates/catalan-dggs-ffi) | Zero-external-dependency C-ABI `cdylib` exposing bulk zero-copy lookup, spatiotemporal encoding, and conservative remapping |
| [`src/bin/`](src/bin) | `mbd` command-line tool |
| [`examples/`](examples/) | Executable examples and exporters (`inspect`, `case_study_export`, `lookup_site_count`, …) |
| [`tests/`](tests/) | Integration and property tests |
| [`gpu/`](gpu/README.md) | Optional Python package `catalan_dggs_gpu` (tinygrad operators, plus host/PyTorch `multigrid`, `torch_ops`, `amr`, `dec`, `optimal_transport`, `attention`, `codec`, `interop`, and `privacy` modules) |
| [`experiments/`](experiments/) | Versioned evidence bundles (theory certificates, CPU/GPU benchmarks, equivalence studies); [`experiments/proofs/`](experiments/proofs) holds the shared interval-arithmetic and exact-mask utilities used by the certificates |
| [`reproducibility/primal-dual-grid/`](reproducibility/primal-dual-grid) | Scripts, recorded results and rendered figures that reproduce the CAGD paper (re-certification, complete-population validation, cross-grid comparison, figures, tables) |
| [`docs/`](docs/) | Design, mathematics, API, validation and literature notes |
| [`.github/workflows/`](.github/workflows) | Continuous integration (Rust build and tests on Linux and Windows, Python import check) |
| [`scripts/`](scripts/) | Validation and mutation-testing scripts |

The Cargo package is `catalan-dggs`; Rust imports use `catalan_dggs`. The
original v1 fingerprint domain separator and the `urn:samavati-mbd:1:` data
namespace are kept so that existing zone IDs and scalar data documents remain
valid. The name credits the original MBD authors.

## Key properties

Proved in the accompanying analysis (exact real arithmetic, unit sphere), with
constants certified by outward-rounded interval arithmetic
(`reproducibility/primal-dual-grid/data/analysis/recert/`):

- **Intrinsic triangulation.** For a ∈ {3, 4, 7, 13} every level is a
  simplicial, conforming triangulation with twelve degree-five vertices and
  N<sub>L</sub> = 30·a<sup>L</sup> + 2 sites.
- **Level-independent area bounds.** For any bi-Lipschitz realization, the
  normalized true nearest-site cell areas N<sub>L</sub>·|cell|/4π are bounded
  above and below independently of level. For the slice-and-dice map the
  certified constants give 0.705025 ≤ normalized area ≤ 1.646074 for every
  aperture and level, including the pentagons. These are worst-case bounds,
  much wider than the measured spread.
- **Vanishing area CV.** CV<sub>L</sub> → 0 as L → ∞ for every aperture. For
  aperture 4 the twelve pentagons set a floor: liminf 2<sup>L</sup>·CV<sub>L</sub>
  ≥ 0.0693, and the pentagon area tends to about 0.890.
- **Delaunay at every level (aperture 4).** The site triangulation is strictly
  spherical Delaunay at every level, so the zones are its dual nearest-site
  cells (the primal–dual pair).
- **Conservative transfer.** Restriction and prolongation weights are
  exact spherical overlap areas between non-nested levels. They are
  non-negative, preserve constants and conserve totals.

Measured (finite domains; protocols are in the experiment and reproducibility folders):

- Native polygons coincide with the independent Voronoi reference on 21
  complete configurations (A4 levels 0–6, A3 levels 0–5, A7 and A13 levels
  0–3; 258,192 zones). At aperture 4, level 8 (1,966,082 zones) the
  nearest-site residual of every zone is at most 1.9e-10 (rounding level).
- Area CV of native aperture-4 polygons halves per level: 0.46% at L4,
  0.029% at L8 (max/min area ratio 1.128), against 13.3% (max/min 2.39) for
  H3 resolution 5.

Limitations:

- **Not equal-area.** Equal-area designs such as ISEA and HEALPix make a
  different trade-off. No optimality claim is made.
- **Non-nested.** Zone boundaries do not nest across levels. Hierarchy
  transfer uses overlap weights, which differ from direct re-quantization.
- **Slower lookup.** Point lookup (12–181 µs per point, one thread, L2–L8) is
  much slower than IVEA3H and H3. Against IVEA3H the native implementation is
  faster only for zone centres. Those were the original measurements. Since
  then the lookup path has been optimized without changing any result
  (`examples/lookup_benchmark.rs`: about 1.4 to 2.4 times faster per point),
  and bulk lookups run on several threads; lookup remains slower than H3.
- **Spherical model.** WGS84 coordinates are handled through the authalic
  sphere. This preserves area but not distances or angles, so a zone is not
  the ellipsoidal Voronoi cell of its site. Ellipsoidal distances and
  azimuths are available separately (`geodesic`, `mbd geodesic`). The
  floating-point implementation is not formally proved.

## Selected results

Numbers are from the evaluation that accompanies this software; the
CAGD-paper subset is regenerated from [`reproducibility/primal-dual-grid/`](reproducibility/primal-dual-grid).
Timings are for one machine and are expected to reproduce in order of
magnitude and ordering, not in exact medians.

| Quantity | Catalan DGGS (A4) | Reference |
|---|---|---|
| Zones at level L | 30·4<sup>L</sup> + 2 (12 pentagons) | — |
| Level 8: zones, mean area | 1,966,082; 259.4 km² | H3 r5: 2,016,842; 252.9 km² |
| Area CV, native polygons | L4 0.46%; L8 0.029% | H3 r5 13.3% |
| Max/min area ratio | L8 1.128 | H3 r5 2.388 |
| Native polygon vs independent Voronoi reference | 17,848 / 17,848 zones (14 configurations) | — |
| Relative mass error of transfers (population) | ≤ 9.7 × 10<sup>−16</sup> | — |
| Minimum net redistribution vs direct quantization, adjacent levels | 8.79–10.98% (overlap restriction, area ratio ≈ 4) | H3 logical parent 2.56–3.34% (area ratio ≈ 7) |
| Point lookup per point | 12–181 µs (native, L2–L8, 1 thread) | H3 via Python 1.9–3.3 µs |
| IVEA3H time / native time | centres 2.44; polygons 0.75; neighbours 0.24; lookups 0.03 | DGGAL IVEA3H |
| Wecker et al. base, 15,360 triangles | area CV 0.663269%, range 0.93272–1.03364 | matches published values |
| GPU: PyTorch CUDA graph vs tinygrad TinyJit | PyTorch faster in 106 of 110 paired rows (median PyTorch/tinygrad time ratio 0.218) | gpu-matched-v1 |

## Figures

<p align="center">
  <img src="docs/figures/construction.png" width="85%"
       alt="Refined primal triangulation and dual at level 2; triangle-area range of slice-and-dice versus gnomonic projection">
</p>

*Construction. Left: refined primal triangulation T<sub>2</sub> and its
spherical circumcentric dual H<sub>2</sub>. Right: slice-and-dice versus naive
central projection, comparing the spherical areas of geodesic triangles at
level 4 and the max/min ratio across levels.*

<p align="center">
  <img src="docs/figures/geometric_quality.png" width="100%"
       alt="Cell-area departure maps at aperture 4 level 4, and area CV against level for four apertures">
</p>

*Area quality. Left: departure of cell area from the mean at A4 L4
(CV 0.46%; 99.06% of cells within ±0.5%). The deficits form star patterns
around the pentagons and along the seed-triangle edges. Right: population
area CV against level for apertures 3, 4, 7 and 13.*

<p align="center">
  <img src="docs/figures/case_studies.png" width="100%"
       alt="Relief, population and earthquake fields on level-5 globes and level-8 maps of central Japan">
</p>

*Three open datasets on the same zones. Columns: ETOPO 2022 zone-mean
elevation, GHS-POP 2020 population density, and USGS M≥4.5 events in 2024.
Top: level 5 (30,722 zones). Bottom: level 8 over central Japan
(10,358 zones), with Natural Earth coastline.*

<p align="center">
  <img src="docs/figures/h3_comparison.png" width="100%"
       alt="Rhine–Meuse delta population on Catalan level 8 and H3 resolution 5; histogram of normalized cell areas">
</p>

*Comparison with H3 (h3-py 4.4.2). Left: population density over the
Rhine–Meuse delta on Catalan L8 (617 zones) and on H3 resolution 5. Right:
normalized cell areas. Catalan L8 native polygons have a CV of 0.029%
(all 1,966,082 zones); H3 resolution 5 has 13.3%.*

<table>
  <tr>
    <td width="38%" valign="top">
      <img src="docs/figures/architecture.png" width="100%"
           alt="System architecture from construction to GIS and deep-learning outputs">
    </td>
    <td width="62%" valign="top">
      <img src="docs/figures/gpu_operators.png" width="100%"
           alt="Hexagon and pentagon convolution stencils and a multiscale restriction/prolongation hierarchy">
      <p><em>Left: architecture, from construction through the Rust core,
      interfaces and stencils to GIS and deep-learning outputs (the figure
      shows the original 29 CLI commands; `mbd --help` lists the current 42;
      58 DGGAL reference methods mapped). Right: 7-tap hexagon and
      6-tap pentagon stencils in native neighbour-slot order, and L4 → L3 → L2
      restriction and prolongation used by the multiscale GPU operators.</em></p>
    </td>
  </tr>
</table>

## Testing

Full release test suite:

```text
cargo test --release --locked
```

The complete maintenance set:

```text
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo test --doc
cargo test --release --all-targets -- --include-ignored
python scripts/mutation_check.py
```

The separately marked stress test constructs 65,612 dual cells over 131,220
triangles and checks every cell centre, the total area and a
higher-resolution MBD base. The mutation script introduces selected faults,
checks that the tests detect them and restores the source in a `finally`
block. Run it with no other builds or edits in progress. The GPU package
tests run on actual CUDA:
`target/tinygrad-venv/Scripts/python -m unittest discover -s gpu/tests`.
See [docs/TESTING.md](docs/TESTING.md).

## Further documentation

| Topic | Document |
|---|---|
| Default primal–dual grid | [docs/PRIMAL_DUAL_DEFAULT.md](docs/PRIMAL_DUAL_DEFAULT.md) |
| Native API, CLI, resource limits | [docs/NATIVE_API.md](docs/NATIVE_API.md), [docs/NATIVE_ANALYSIS.md](docs/NATIVE_ANALYSIS.md) |
| Mathematics and design | [docs/MATHEMATICS.md](docs/MATHEMATICS.md), [docs/DESIGN.md](docs/DESIGN.md), [docs/ANALYTIC_MULTIPLE_APERTURES.md](docs/ANALYTIC_MULTIPLE_APERTURES.md) |
| Stable identifiers | [docs/STABLE_IDS.md](docs/STABLE_IDS.md) |
| DGGAL capability mapping (58 methods) | [docs/DGGAL_PARITY_0_4.md](docs/DGGAL_PARITY_0_4.md) |
| Geometric hierarchy transfer, finite volumes | [docs/GEOMETRIC_HIERARCHY.md](docs/GEOMETRIC_HIERARCHY.md), [docs/FINITE_VOLUME.md](docs/FINITE_VOLUME.md) |
| GPU operators, embedding provider | [docs/GPU_HIERARCHY_OPERATORS.md](docs/GPU_HIERARCHY_OPERATORS.md), [docs/OPTIONAL_GPU_OPERATORS.md](docs/OPTIONAL_GPU_OPERATORS.md), [docs/EMBEDDING_PROVIDER.md](docs/EMBEDDING_PROVIDER.md) |
| Wecker–Hall–Samavati reproduction | [docs/PAPER_REPRODUCTION.md](docs/PAPER_REPRODUCTION.md), [docs/QUALITY_ASSESSMENT.md](docs/QUALITY_ASSESSMENT.md) |
| Historical intrinsic hexagonal reference | [docs/HEX_INTRINSIC.md](docs/HEX_INTRINSIC.md), [docs/HEX_A3.md](docs/HEX_A3.md), [experiments/hex-finalization](experiments/hex-finalization/README.md) |
| Literature review | [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md) |

Earlier evidence bundles (for example
[IVEA3H v0.8](experiments/ivea3h-performance-v0.8/SUMMARY.md),
[model equivalence v0.7](experiments/model-equivalence-v0.7/NOTES.md),
[hierarchy GPU v0.6](experiments/hierarchy-gpu-v0.6/README.md) and
[native capabilities v0.3](experiments/native-capabilities-v0.3/README.md))
are kept unchanged.

## Reproducing the CAGD paper results

Everything needed to regenerate the numbers, tables and figures of the
Computer Aided Geometric Design manuscript is in
[`reproducibility/primal-dual-grid/`](reproducibility/primal-dual-grid).
Commands are run from the repository root unless stated otherwise. Recorded
outputs are committed next to the scripts; bulk intermediates (`raw/`,
`cache/`, `target/`) are regenerable and git-ignored.

**Re-certification** of the exact-real constants and the all-level A4
Delaunay certificate (80-digit interval arithmetic; see
[`recert/SUMMARY.md`](reproducibility/primal-dual-grid/data/analysis/recert/SUMMARY.md)):

```text
python -B experiments/default-theory-v2/certify_delaunay.py --test-only
python -B experiments/default-theory-v2/check_masks_v2.py
python -B experiments/default-theory-v2/certify_delaunay.py --output reproducibility/primal-dual-grid/data/analysis/recert/v2-delaunay-and-bounds.json
python -B experiments/default-theory-v1/certify.py --output reproducibility/primal-dual-grid/data/analysis/recert/v1-map-constants.json
```

**Complete-population validation** against an independent reference that
shares no code with the Rust implementation (21 configurations, 258,192
zones; see
[`validation/SUMMARY.md`](reproducibility/primal-dual-grid/data/analysis/validation/SUMMARY.md)):

```text
cargo build --release --manifest-path reproducibility/primal-dual-grid/data/analysis/validation/Cargo.toml --target-dir target/primal-reference-check
./target/primal-reference-check/release/catalan-primal-dual-reference reproducibility/primal-dual-grid/data/analysis/validation/raw
python -I reproducibility/primal-dual-grid/data/analysis/validation/verify.py
```

**Zone-geometry comparison** with H3, ISEA3H, IVEA3H, rHEALPix and MBD at
matched cell counts (needs h3-py, and dggal 0.0.6 with ecrt 0.0.6; see
[`compare/README.md`](reproducibility/primal-dual-grid/data/analysis/compare/README.md)
for versions, runtimes and caveats):

```text
cd reproducibility/primal-dual-grid/data/analysis/compare
cd rust_export && cargo build --release && cd ..
python compare_all.py S          # scale S, ~25 min
python compare_all.py L          # scale L, ~2 h
python compare_all.py report     # rebuild results.json / results.md only
```

**Tables.** `make_table_rows.py` and `check_compare_claims.py` read only
committed results. `make_validation_tables.py` regenerates
`validation_aggregates.json`; its level-8 hexagon-only fields need the
`compare/cache/cpdg-a4-L8` export from the comparison step, so run it only
after that step (otherwise keep the committed file).

```text
cd reproducibility/primal-dual-grid
python -I tables/make_table_rows.py
python -I tables/check_compare_claims.py
python -I tables/make_validation_tables.py   # after the comparison step
```

**Figures** (the rendered PDFs and PNGs are committed in
[`figures/`](reproducibility/primal-dual-grid/figures); run
`fig3_box_enclosures.py` before `fig3_bounded.py`; Figure 4 needs the
`compare/cache/cpdg-a4-L8` export produced by the comparison step):

```text
cd reproducibility/primal-dual-grid
python figures/scripts/fig1_construction.py
python figures/scripts/fig2_hierarchy.py
python -B figures/scripts/fig3_box_enclosures.py
python figures/scripts/fig3_bounded.py
python figures/scripts/fig4_area.py
python figures/scripts/fig5_compare.py
```

Other theory certificates and evidence bundles have their commands in their
own `README.md` or `PROTOCOL.md` under [`experiments/`](experiments/), for
example the $C^1$-smooth map certificate
(`python -B experiments/default-theory-v3/certify_smooth_catalan.py`), the CPU
comparison with DGGAL IVEA3H
([`experiments/default-performance-v1`](experiments/default-performance-v1))
and the matched GPU study, which needs an exclusive GPU window
([`experiments/gpu-matched-v1`](experiments/gpu-matched-v1)).

`case_study_export` writes binary grids (`grid OUTDIR LMIN LMAX VERTMAX`),
overlap stencils (`stencil OUTDIR L`) and bulk point-to-zone lookups
(`lookup POINTS LEVEL OUT THREADS`). See the header of
[examples/case_study_export.rs](examples/case_study_export.rs).

## Datasets

The illustrative case-study figures in [`docs/figures/`](docs/figures) use the
following open datasets. The raw data are not redistributed, and the scripts
that fetch, aggregate and plot them are not part of this repository (only the
exporter `examples/case_study_export.rs` is).

| Dataset | Version | Licence |
|---|---|---|
| NOAA ETOPO 2022 global relief, 60″ surface elevation (3′ block mean) | v1 (2022) | US Government work, public domain |
| GHS-POP residential population, epoch 2020, 1 km Mollweide (5 km block sums) | GHS_POP_GLOBE_R2023A V1-0 | CC BY 4.0 (European Commission, JRC) |
| USGS ANSS ComCat, M ≥ 4.5, 2024 (6,397 events) | FDSN event service 2.8.2 | US Government work, public domain |
| Natural Earth admin-0 countries 1:50m, coastline 1:10m | v5.1.1 / v5.0.0-pre9 | Public domain |

## Citation

If you use this software, please cite it via [`CITATION.cff`](CITATION.cff)
(GitHub's "Cite this repository" button) and, once available, the paper cited
there (arXiv link to be added). This work builds on the following prior work:

- L. Wecker, J. Hall and F. F. Samavati (2024). Constructing efficient
  mesh-based global grid systems with reduced distortions. *ISPRS
  International Journal of Geo-Information* 13(11), 373.
  <https://doi.org/10.3390/ijgi13110373>
- D. van Leeuwen and D. Strebe (2006). A "slice-and-dice" approach to area
  equivalence in polyhedral map projections. *Cartography and Geographic
  Information Science* 33(4), 269–286. <https://doi.org/10.1559/152304006779500687>

Further background, including the hexagonal prior art behind the
multi-aperture extensions, is in [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md)
and [docs/HEX_A3.md](docs/HEX_A3.md).

## License

The code is released under the [MIT License](./LICENSE). The datasets keep their own
licences (see [Datasets](#datasets)).
