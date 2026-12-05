# Intrinsic multi-aperture hexagonal research reference

Version 0.2 adds `HexGeometry::Intrinsic` for apertures 3, 4, 7 and 13 and
their existing grouped powers. It retains the Catalan-derived paper base,
integer topology, twelve pentagons, native capabilities and persistent site
IDs. Geometry is evaluated analytically on demand. It does not require a
global optimizer or a DGGAL runtime.

The historical `Interpolating` policy remains the default for explicit legacy bases.
Bare CLI commands now use the [direct primal/dual default](PRIMAL_DUAL_DEFAULT.md).
Select `Intrinsic` explicitly for this research reference; geometry has its
own configuration fingerprint. It is approximately equal-area, not an
exact equal-area hexagonal DGGS. No all-level Delaunay theorem is claimed.

## Use

```text
cargo run --release --bin mbd -- --family hex --base paper --refinements 4 --aperture 3 --hex-geometry intrinsic info
cargo run --release --bin mbd -- --family hex --base paper --refinements 4 --aperture 7 --hex-geometry intrinsic zone 43.65,-79.38 6
```

```rust
use catalan_dggs::{
    geographic::Surface, hex_a3::HexGeometry,
    native::{Family, Limits, NativeGrid},
};
let grid = NativeGrid::paper_with_family(
    Family::Hexagon, 4, Surface::Wgs84Authalic, Limits::default(), 16_000,
)?.with_hex_geometry(HexGeometry::Intrinsic)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Why change the metric?

In a regular planar n-valent star, the normalized face-center stencil has
radial contraction `lambda = 2*cos(pi/n)/3`. For n=5, the asymptotic ratio
between successive mean-normalized pentagon areas is
`3*lambda^2 = 0.87267799625`, rather than one. Thus the original aperture-3
rule concentrates a shrinking defect even when the original base has good
triangle areas. Finite-level counts satisfy `N_next=3*N-4`; the factor three
is asymptotic. The exact regular spherical-star recurrence is

```text
r_next = atan2(2*sin(r)*cos(pi/5), 1+2*cos(r)).
```

The analogous planar normalized-area factors for apertures 4, 7 and 13 are
`1`, `(5+4*cos(2*pi/5))/7`, and `(10+6*cos(2*pi/5))/13`.
Targeted measurements confirm these mechanisms. Random sampling alone can
miss the twelve pentagons and their inherited neighborhoods.

## Intrinsic refinement and chart transport

Treat each base triangle as a unit equilateral *intrinsic* triangle. This is
a piecewise flat metric, not a claim that physical spherical base triangles
are equilateral. Each aperture's child-face chart is an oriented similarity
with edge scale `1/sqrt(a)` and area scale `1/a`. The integer masks in
`src/hex_geometry.rs` describe vertices of the current face and reflected
points of adjacent faces. These are familiar triangular-lattice/Goldberg–Coxeter
structures; their existence is not a novelty claim.

For a newly born generator, begin with its exact stencil barycentrics in
its parent face. Lift through the face address one level at a time. When a
child crosses a parent edge, reflect into the actual adjacent face *at that
level*, before the next lift. Across opposite vertices i and j, reflection
sends the opposite coordinate `u` to `-u` and shared coordinates to `v+u,w+u`,
with their order reversed by oriented adjacency.

Every child mask has at most one negative coordinate and reflection makes
all coordinates nonnegative. It therefore requires at most one crossing
per lift. Folding only after reaching the root loses winding at a fivefold
cone; a specific depth-seven regression detects that implementation error.
The corrected algorithm also passes deep shared-edge midpoint and corner
checks through the checked index domain.

After reaching root face f with barycentrics lambda, map once:

```text
q = lambda_0*v_f0 + lambda_1*v_f1 + lambda_2*v_f2
p = q / |q|.
```

This piecewise gnomonic/normalized-affine map shares coordinates on root
edges. It avoids recursively averaging already distorted spherical points.
The final cells are still geodesic spherical Voronoi polygons of the sites.

## What is exact and what is conditional?

In real arithmetic, intrinsic child similarities have exact area ratio
`1/a`; the existing integer combinatorics give `F_w=F_0*a^w` and
`N_w=F_w/2+2`. Euler's relation gives twelve pentagons for the supported
closed five/six-valent topology. Persistent sites have birth-level geometry
and retain their coordinates at later query levels.

Floating-point chart arithmetic, normalized spherical coordinates,
circumcenters and predicates use f64. Intrinsic face equality does not imply
equal spherical Voronoi cells. The spherical map's derivative changes at
base seams, and final geodesic reconnection is a separate geometric choice.

For a regular isolated fivefold base star with neighbor angular radius r0,
and assuming the topological ring remains the Voronoi ring, the limiting
intrinsic pentagon area ratio lies between `B*q5` and `B`, where

```text
B  = 5*F_0*tan(pi/5)*sin(r0)^2/(32*pi)
q5 = 4*cos(pi/5)^2/3.
```

This follows from the affine tangent-plane norm on a 60-degree intrinsic
wedge mapped to a 72-degree physical wedge. For barycentrics x,y,
intrinsic radius squared is `x*x+y*y+x*y`; the physical tangent norm squared
is proportional to `x*x+y*y+2*cos(2*pi/5)*x*y`. The ratio lies in `[q5,1]`.
This is a conditional asymptotic pentagon result, not a bound for every
hexagon, every finite level or arbitrary custom meshes.

## Validation and rejected alternative

The [experiment record](../experiments/hex-finalization/README.md) contains
complete populations, fixed-seed samples, inherited defect neighborhoods,
independent SciPy/Qhull checks and local benchmarks. Complete populations
and sparse samples have distinct domains and denominators. Repeated base
configurations are observations of the same deterministic grid, not
independent replications.

A local correction that forced pentagons to ideal area was tested and
rejected: inherited neighborhoods became non-Delaunay. It is excluded from
default builds and the native CLI. Its implementation is available only
under the explicit `experimental-pentagon-calibration` feature to reproduce
the negative experiment; its known failure is itself a regression test.

## Complexity and release scope

Intrinsic site coordinates avoid recursive generator dependencies. Each
site uses a face-address descent and local chart reflections. Apertures
3/7/13 require at most O(w²) topology work per site with the current recursive
adjacency implementation; aperture-4 face/edge bookkeeping has additional
recursive-cache costs and is not claimed to satisfy the same bound. Sparse
site cache storage scales with requested sites, not the full globe.

Point lookup still depends on the base candidate table and a neighbor walk.
There is no claim of the triangular paper's constant-time throughput for
this hexagonal metric. Native collection budgets and checked integer limits
continue to apply.

The frozen tests establish finite-level geometry and tested upper-domain
behavior. Sparse boundary checks reject detected invalid geometry; they do
not certify the entire unmaterialized level. For scientific use, keep the
geometry policy, base, aperture, level and surface in the configuration ID
and retain the stated validation domain with the results.
