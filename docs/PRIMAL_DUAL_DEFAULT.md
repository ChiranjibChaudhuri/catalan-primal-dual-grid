# Default Catalan primal/dual hierarchy

The default is aperture 4 on the WGS84 authalic sphere:

    T_L = M_s(R_4^L(P)),     H_L = Dual(T_L).

P is the original pentakis dodecahedral seed: 32 vertices and 60 triangles.
Level L refines the original triangular lattice, maps its vertices through
vertex-oriented slice-and-dice, and derives the spherical circumcentric dual
with strict local Delaunay checks. There is one public level and no separate
base-resolution offset. Individual hexagons are never subdivided to construct
the next grid.

| Public level | All dual cells | Hexagons | Pentagons |
|---:|---:|---:|---:|
| 0 | 32 | 20 | 12 |
| 1 | 122 | 110 | 12 |
| 2 | 482 | 470 | 12 |
| 3 | 1,922 | 1,910 | 12 |
| 10 | 31,457,282 | 31,457,270 | 12 |
| 12 | 503,316,482 | 503,316,470 | 12 |

Counts follow `30*4^L+2`. Level 12 has mean area 1.0134093358 km²; individual
cell areas vary. Fine levels support bounded queries, not unrestricted
whole-globe materialization.

## Use

```powershell
cargo build --release --bin mbd
target/release/mbd.exe info
target/release/mbd.exe level 12
target/release/mbd.exe validate 3
target/release/mbd.exe configuration-snapshot -o configuration.json
target/release/mbd.exe --snapshot configuration.json stencil 12 --zones core-ids.json
```

The explicit equivalent is `--family hex4 --base catalan --hex-geometry slice-dice`.
`--family hex` selects generic hex mode and defaults to aperture 4 on this base.
An explicit `--aperture 3|4|7|13` chooses another supported primal lattice.
Grouped aperture powers retain their existing meaning. Geometry is accepted
only where existing Delaunay and resolution checks succeed; no all-level
validity theorem is claimed.

```rust
use catalan_dggs::native::NativeGrid;
let grid = NativeGrid::default_grid()?;
assert_eq!(grid.count_zones(0)?, 32);
assert_eq!(grid.count_zones(12)?, 503_316_482);
# Ok::<(), Box<dyn std::error::Error>>(())
```

`NativeGrid::primal_dual(family,surface,limits)` selects another hex family,
surface or budget. Low-level constructors explicitly accepting a mesh retain
their historical defaults. `--base catalan` rejects a `--refinements` or
`--frequency` offset; select the public level instead.

Each sparse address is folded through the triangular charts, then evaluated
once through the original root's slice-and-dice map. A fine patch never
requires building all fine vertices. Previously born sites keep their
coordinates. Dual polygons generally overlap across levels rather than
nesting; hierarchy transfer still uses complete geometric intersection areas.

## Identity and compatibility

The policy is `HexGeometry::SliceDice`, snapshot name `slice-dice-primal-v1`,
with identity separator `catalan-dggs/slice-dice-primal/1`. Its IDs are distinct
from interpolating or intrinsic gnomonic geometry. Persist the exact snapshot
beside caches and checkpoints.

Explicit historical recipes remain available:

```text
mbd --family hex --base paper --refinements 4 --aperture 4 --hex-geometry intrinsic info
mbd --family hex --base icosahedron --aperture 3 --hex-geometry interpolating info
mbd --family triangle --base paper --refinements 4 info
```

An explicitly selected legacy base/mesh preserves its historical omitted-family,
aperture and geometry defaults. Bare commands and the new Catalan recipe use
the new default. Old ID fixtures and archived reports remain unchanged and
describe their recorded configurations.

This map requires the unrefined congruent pentakis metric. Validation checks
32 vertices, 60 faces, the five/six valences, the unique degree-five apex in
each triangle and its apex-oriented Gram data against the canonical seed with
a `4096*epsilon64` dot-product tolerance. Rigid rotations and reindexings are
accepted. Arbitrary meshes and pre-refined bases are rejected. This is a
numerical domain check, not symbolic congruence testing.

## Evidence and attribution

The [independent experiment](../experiments/primal-dual-v0.9/README.md) checks
aperture-four levels 0–4 against the paper's mapped meshes and a separate
convex-hull seed plus numerical area-bisection inverse. SciPy Voronoi geometry
independently checks all native areas and adjacency at the declared complete
levels. Level-4 CV is about 0.463%, including every pentagon. CV is not monotone
at every early level and no optimum is claimed. Finite sparse and seam checks
are not a global theorem.

The [2024 Wecker–Hall–Samavati paper](https://doi.org/10.3390/ijgi13110373)
provides the MBD architecture and refined Catalan base construction and proposes
hexagonal extension as future work. The vertex-oriented slice-and-dice map is
from [Hall et al. (2020), sections 3.3–3.4](https://doi.org/10.3390/ijgi9050315).
This specific single-level hexagonal hierarchy is our extension. The paper
does not specify its full algorithm or prove hexagonal CV optimality; triangle
area properties do not automatically transfer to spherical Voronoi duals.
