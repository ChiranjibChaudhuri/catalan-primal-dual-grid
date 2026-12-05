# Zone-geometry comparison: CPDG vs H3, ISEA3H, IVEA3H, rHEALPix, MBD

Complete-population measurements (every cell, no subsampling) of zone area,
compactness and nearest-site residual on the **unit sphere** for the Catalan
primal–dual grid (CPDG, aperture 4) and five other designs at matched cell
counts. The numbers are in `results.md` (tables) and `results.json` (one record
per grid × resolution, with method notes, densification sequence, closure,
software versions and runtimes). Per-run raw records are in `results/`.

These are measurements, not a ranking. The designs keep different contracts:
ISEA3H, IVEA3H and rHEALPix are equal-area by construction; CPDG zones are the
spherical Voronoi (nearest-site) cells of prescribed sites; H3 cells are
hexagons on gnomonic icosahedron faces (neither equal-area nor Voronoi); MBD
cells are mesh triangles. Each design is expected to score well on the property
it was built for.

## Reproduce

Environment used: Windows 11, Python 3.13.5 (Anaconda), numpy 2.3.5,
scipy 1.15.3, h3-py 4.4.2 (H3 C 4.4.1), rustc/cargo 1.98.0, repository HEAD
`c75644c` (branch `review-fixes-extensions`) when the CPDG/MBD exports were
built. HEAD later moved to `71ad2db`, but `src/`, `Cargo.toml` and
`Cargo.lock` are unchanged between the two (`git log c75644c..HEAD -- src
Cargo.toml Cargo.lock` is empty). 20 logical CPUs, 32 GB RAM
(only ~9 GB free during the runs; worker processes: 6 for scale S DGGAL and CPDG L8, 8 for H3 r5, 12 for DGGAL scale L).

**DGGAL version: every ISEA3H, IVEA3H and rHEALPix number here uses dggal
0.0.6 with ecrt 0.0.6**, installed in the user site
(`%APPDATA%\Python\Python313\site-packages`, which shadows the dggal/ecrt
0.0.4 still present in the Anaconda base):

```sh
python -m pip install --user dggal==0.0.6 ecrt==0.0.6   # pin ecrt: dggal 0.0.6 does not
python -m pip show dggal ecrt                            # 0.0.6 / 0.0.6
```

Version history (no numbers from other versions are kept):

* **0.0.4** (used during development): its `getZoneRefinedWGS84Vertices` put
  spurious spike points into some zones at r >= 192/256 (ISEA3H L6 `D1-188-A`
  at r = 256: area +2.5e-6, perimeter +2e-4 relative). Its projections were
  accurate only to 5e-9 rad (pentagon centroid) and 1e-8 to 5e-7 rad (forward
  then inverse round trip near vertices). rHEALPix `listZones` segfaulted. All
  0.0.4 DGGAL results were discarded.
* **0.0.7**: `pydggal_setup` crashes with an access violation in
  `lib.dggal_init`. The ecrt 0.0.7 wheel ships the eC runtime twice:
  `ecrt/lib/ecrt.dll` and a byte-identical delvewheel copy
  `ecrt-76efddd2992372d07059e1617ab4475d.dll`. `_pyecrt` binds the renamed copy
  and `dggal.dll` binds `ecrt.dll`, so two runtime instances load. The crash
  reproduces in a clean venv. dggal 0.0.6 with ecrt 0.0.7 (pip's default,
  since dggal 0.0.6 does not pin ecrt) crashes the same way; pinning ecrt 0.0.6
  fixes it.
  **dggal 0.0.7 with ecrt 0.0.6** (tested 2026-12-04 in a separate venv) runs,
  but only with `pip install --no-deps`: dggal 0.0.7 declares `ecrt>=0.0.7`, so
  its only dependency-consistent install is the crashing one. It reproduces
  0.0.6 (`dggal_version_check.py`, which dumps everything this comparison reads
  from DGGAL for ISEA3H L6, IVEA3H L6 and rHEALPix L3, all zones): zone ids,
  edge counts and nominal areas identical; rHEALPix rings, centroids and
  plane-inverse points bit-identical; ISEA3H/IVEA3H centroids and refined rings
  (r = 0, 8, 128) within 4.3e-13 degrees. 0.0.7 still ignores `edgeRefinement`
  for rHEALPix (120 ring vertices for every r). The paper therefore cites
  0.0.6, the newest version with a dependency-consistent working install.
  Reproduce: `python dggal_version_check.py a.npz` under each install, then
  `python dggal_version_check.py --diff a.npz b.npz`.
* **0.0.6 + ecrt 0.0.6** (re-tested on the three 0.0.4 issues):
  * **Spikes are fixed.** ISEA3H and IVEA3H L6 over r = 64, 128, 192, 256, 384,
    512: every zone's area is monotone in r, and each zone's change contracts
    by 4.000x per doubling, with no exceptions. DGGAL's native refinement is
    used up to r = 1024; no Richardson extrapolation.
  * **`listZones` for rHEALPix is fixed** (L1/L3/L4 counts equal `countZones`,
    all unique). The native enumeration is used.
  * **rHEALPix still ignores `edgeRefinement`.** Rings have 120 vertices for
    every r, so that workaround is kept: rings are densified in the rHEALPix
    plane and mapped with DGGAL's own inverse projection. At 30 points per edge
    this reproduces DGGAL's own refined rings to 6.7e-16 for 4,372 of the 4,374
    L3 zones. The other two are the polar-cap cells N444 and S444, for which
    DGGAL's ring is cut along the antimeridian through the pole (extra
    vertices at ±180° and ±90°). That is a map-rendering ring, not a valid
    spherical one: its fan area is 0.3% low. The plane-densified ring
    converges to the exact 4π/4374.
  * **Projection precision is now at double precision.** The ISEA3H/IVEA3H
    pentagon centroid maps to the icosahedron-vertex authalic latitude to
    ~1e-14°, and forward then inverse round trips are ≤ 1.4e-15 rad.

```sh
cd reproducibility/primal-dual-grid/data/analysis/compare
# 1. Rust exporter for CPDG and MBD polygons. Standalone crate that depends on
#    the repository library by path; it does not modify src/ or the root
#    Cargo.toml / Cargo.lock (it has its own Cargo.lock and target dir).
cd rust_export && cargo build --release && cd ..
# 2. All measurements (writes results/*.json, then results.json / results.md)
python compare_all.py S          # scale S, ~25 min (DGGAL lattice checks dominate)
python compare_all.py L          # scale L, ~2 h (IVEA3H L11 40 min, rHEALPix L6 38 min)
python compare_all.py report     # rebuild results.json / results.md only
# One grid: python compare_run.py GRID LEVEL [--refine 1,2,..] [--residual]
#           [--residual-r R] [--residual-check] [--lattice M] [--workers W]
```

`compare_run.py` writes intermediates to `cache/` (override with
`COMPARE_CACHE`): the Rust export (`centers.f64`, `counts.u32`, `vertices.f64`,
`lib_area.f64`, `meta.json`; ~350 MB at CPDG L8) and Delaunay neighbour arrays.
`cache/` and `rust_export/target/` are git-ignored.

Files: `compare_common.py` (geometry: areas, perimeters, IPQ, Voronoi
clipping, lattice check, WGS84 authalic latitude), `compare_providers.py`
(how each grid's rings and centres are obtained), `compare_run.py` (one grid ×
resolution), `compare_all.py` (the configured runs), `compare_report.py`
(tables), `rust_export/` (CPDG/MBD exporter).

## Grids and how they were obtained

| Grid | Source | Cells used | Centre used | Edges |
|---|---|---|---|---|
| CPDG A4 | `NativeGrid::primal_dual(Family::Hexagon4, Surface::Sphere{radius:1})`, i.e. the `default_grid()` recipe on the unit sphere; `polygons_bulk`/`centers_bulk` | all ranks of the level | `GridQuery::center` (the generating site) | great-circle arcs between circumcentre vertices (exact) |
| MBD (analytic f16) | `NativeGrid::analytical(Family::Triangle, 16, ...)` level 0 = `src/dggs.rs` `Mbd` on the frequency-16 analytic pentakis base | all 15,360 faces — **the cells are the triangular faces** | `Mbd::center` | geodesic triangles (as `Mbd::area`) |
| MBD (P R^4 M_s) | `NativeGrid::paper(4, ...)` level 0, the Wecker–Hall–Samavati paper base | all 15,360 faces | `Mbd::center` | geodesic triangles |
| H3 | h3-py: all children of the 122 res-0 cells; `cell_to_boundary` | all cells | `cell_to_latlng` | great-circle arcs (gnomonic straight lines) incl. the extra icosahedron-edge vertices of Class III resolutions |
| ISEA3H, IVEA3H | dggal 0.0.6 `ISEA3H()`, `IVEA3H()`, `listZones`; `getZoneRefinedWGS84Vertices(zone, r)` (native) | all zones | `getZoneWGS84Centroid` | curved; densified with r points per edge |
| rHEALPix | dggal 0.0.6 `rHEALPix()`, `listZones`; corners from `getZoneCRSVertices(zone, CRS 0)` (native plane), r points per edge interpolated linearly in the plane, mapped with dggal's `HEALPixProjection_inverse` | all zones | `getZoneWGS84Centroid` | curved; densified |

H3 and CPDG use spherical latitude directly. DGGAL returns WGS84 geodetic
latitude for grids that are defined on the WGS84 authalic sphere; every DGGAL
coordinate (vertices and centres) is converted back to authalic latitude with
the exact closed form `beta = asin(q(phi)/q_p)` (`compare_common.geodetic_to_authalic`).
Check: the dggal 0.0.6 ISEA3H pentagon centroid, 58.397145907431295°
geodetic, maps to 58.28252558853902°. This is the ISEA icosahedron-vertex
latitude, 58.282525588539°, to within 3e-14°.

## Metrics

All on the unit sphere, complete populations.

* **Area** of a ring (vertices joined by minor great-circle arcs): sum of
  signed geodesic-triangle areas of the fan from the normalised vertex mean,
  each by Van Oosterom–Strackee, `tan(E/2) = a·(b×c)/(1+a·b+b·c+c·a)` with the
  triple product formed from differences `a·((b−a)×(c−a))`. The absolute value
  is used (ring orientation differs between libraries; the sign counts are
  recorded). **Closure** = Σ areas (math.fsum) / 4π − 1. Normalised area
  `a = N·A/(4π)`; CV = population SD / mean (%), min, max, max/min.
* **Perimeter** P = Σ arc lengths `atan2(|a×b|, a·b)`; **IPQ** = (4πA − A²)/P²
  (equals 1 for a spherical cap). Reported: mean, min, max, and per topological
  edge count (`countZoneEdges` for DGGAL, `is_pentagon` for H3, neighbour count
  for CPDG); "non-hexagon" = all cells whose edge count ≠ 6 (the 12 pentagons
  for the hexagonal grids). H3 Class III rings have 7–10 vertices because of
  the extra face-crossing vertices, but are classified by edge count.
* **Nearest-site residual** of zone i: `1 − area(Z_i ∩ V_i)/area(Z_i)` where
  V_i is the spherical Voronoi cell of the zone's own published centre among
  all centres of that grid and level. Computed **exactly** (no sampling):
  V_i = ∩_j {x : x·(c_i − c_j) ≥ 0} over the spherical Delaunay neighbours j of
  i (scipy `ConvexHull` of the centres); the zone ring is Sutherland–Hodgman
  clipped by every bisector hemisphere that any ring vertex violates (new
  vertices lie exactly on the bisector great circle), and both areas are signed
  fans from c_i. Reported: population mean, median, max, min, per edge count,
  and the area-weighted global value Σ(A_i·res_i)/4π (= fraction of the sphere
  that is assigned to a zone other than the nearest centre's).
  Values ~1e-13 are rounding (CPDG: zones are the Voronoi cells of their sites,
  so sub-ulp slivers are clipped).
* **Independent cross-check of the residual** (scale S): a deterministic
  spherical Fibonacci lattice of M = 2,000,000 points; for each point the
  nearest centre is found (cKDTree) and an even–odd point-in-polygon test is
  done in the gnomonic plane of that centre against that zone's ring. The
  fraction of points outside the nearest centre's zone estimates the
  area-weighted global residual. (Binomial SE quoted as a rough scale; the
  lattice is not random.)

### Densification of curved edges

For ISEA3H, IVEA3H and rHEALPix the true zone edges are images of straight
planar edges under the inverse projection, not great-circle arcs. Rings were
densified with r = 1, 2, 4, … points per edge; each doubling's change in CV,
min, max, max/min, IPQ mean and IPQ min is recorded (`results.md`, convergence
tables), stopping when all change by ≤ 1e-6 relative (for CV alternatively
≤ 1e-6 percentage points, needed for exactly-equal-area designs whose true CV is
0 so that a relative criterion cannot be met). A per-zone contraction check
is also reported: for O(r⁻²) chord error, each zone's area change should
shrink about 4x per doubling. No extrapolation is used; reported values are
the measured values at the final r.

## Caveats and limitations (read before quoting numbers)

1. **Densification floor.** Reported values are measured at the final r. The
   remaining chord error is about one third of the last doubling's change
   (O(r⁻²)). ISEA3H, IVEA3H and rHEALPix are exactly equal-area by design
   (hexagons equal and pentagons 5/6 of a hexagon for ISEA3H/IVEA3H; all
   cells equal for rHEALPix). Their measured CV, min and max therefore differ
   from the nominal values only by that floor; see the native-area table, where
   DGGAL's `getZoneArea` gives the nominal value. rHEALPix's measured CV
   (~1e-7 % at scale S) is pure chord error.
2. **rHEALPix densification workaround** (dggal 0.0.6 ignores
   `edgeRefinement` for rHEALPix): see "DGGAL version" above. The rHEALPix
   inverse is called once per point from Python, about 2 µs each. At scale L
   (L6, 3,188,646 zones) this limits r to 128, and the 1e-6 criterion is not
   reached there (marked †); the last change is listed in the convergence
   table.
3. **Closure at ISEA3H/IVEA3H L11 is −4.9e-9, not ~1e-13.** The value is the
   same for both grids and for every r from 4 to 512, so it is not chord
   error. In dggal 0.0.6 the coordinates that two neighbouring L11 zones report
   for their shared corner differ by up to 2.7e-11 rad (median 2.5e-16; 45%
   identical, from ~3,600 sampled shared-corner pairs). At L6 the largest
   difference is 3.8e-15 rad. These sub-millimetre gaps and overlaps leave
   most zones about 7.3e-9 below the nominal area, uniformly in latitude.
   This is ~1e-5 of the L11 CV (4.3e-4) and does not affect any reported digit
   of CV, min, max or IPQ beyond the 8th significant figure.
4. **Memory.** Only ~9 GB was free on the machine, so worker counts were 6
   (scale S) and 12 (scale L) and chunks were limited to ~1e6 ring vertices.
5. **Centres.** The residual depends on which point is called the centre. Each
   grid's own published centre was used (table above). For DGGAL grids this is
   the inverse-projected planar centre, which is neither the spherical area
   centroid nor a Voronoi generator; for H3 it is the H3 cell centre; for CPDG
   the generating site. MBD triangles are measured against the Voronoi cells
   of the triangle centres, a weak notion for triangular cells (the honeycomb
   of triangle centres has triangular Voronoi cells on a regular tiling).
6. **MBD.** The triangular MBD grid has no hexagonal dual in the
   Wecker–Hall–Samavati paper; its cells at the 15,360-face level are the mesh
   faces themselves. Two bases with 15,360 faces are reported: the repository's
   frequency-16 analytic pentakis base (the one behind the earlier "CV
   0.59559 %" figure) and the paper's P R^4 M_s base.
7. **Matched counts are approximate.** Counts differ by up to ~2x within a
   scale (H3 r2 5,882 vs r3 41,162; rHEALPix L3 4,374 vs L4 39,366; H3 r5
   2,016,842 vs ISEA L11 1,771,472 vs rHEALPix L6 3,188,646). CV and IPQ of
   ISEA/IVEA/CPDG depend on N mainly through the 12 pentagons.
8. **Scale-L scope.** All scale-L grids (CPDG L8, H3 r5, ISEA3H L11, IVEA3H
   L11, rHEALPix L6) have area CV, min, max, max/min and IPQ over the complete
   population, plus the exact nearest-site residual. For ISEA3H, IVEA3H and
   rHEALPix the residual uses rings at r = 32. The scale-S residual-check
   rows show that r = 64 → 128 changes the mean residual by < 1e-7 relative.
   The lattice cross-check was run only at scale S. rHEALPix L6 densification
   stopped at r = 128 for runtime and is not converged (marked †). Its
   measured CV of 2.1e-6 % is chord error, since the design is exactly
   equal-area. ISEA3H/IVEA3H level 12 (5,314,412 zones) was not run.
