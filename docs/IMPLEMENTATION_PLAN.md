# Paper-faithful MBD implementation plan

> **For agentic workers:** execute this plan task by task with test-first development.

**Goal:** Build an isolated Rust implementation of the 2024 triangular MBD and
an explicitly separate, cited aperture-3 icosahedral hex extension.

**Architecture:** A minimal standalone crate owns mesh validation, projection,
BIM IDs, topology, and tests. Hex A3 indexing is isolated behind its own cell
type and documented as an extension, never sharing triangular IDs.

**Tech Stack:** Rust 2024, `glam` f64 vectors, `thiserror`, unit/integration
tests, deterministic fixtures.

**Spec:** `docs/DESIGN.md`.

Execution amendments and completion evidence are recorded in `PROGRESS.md`.
The detailed hex contract is now `HEX_A3.md`; algebraic derivations are in
`MATHEMATICS.md`. Tests are grouped by behavior rather than one file per task.

## Global constraints

- Do not modify or depend on the existing `terracube-geode` source tree.
- Use exact paper BIM floor and vertex-correction rules.
- Provide exact rational coordinate encoding and f64 spatial encoding;
  no GPU/f32 ID generation.
- Mark every extrapolation beyond the 2024 paper as a project decision.
- Hex hierarchy is aperture 3 with twelve pentagonal defects; no aperture 7.

## Review focus

- BIM edge/vertex ties and correction axis selection.
- Gnomonic projection near a face horizon.
- Face locator candidate completeness at poles and longitude wrap.
- Cross-face neighbor reciprocity and orientation.
- Aperture-3 hex pentagon behavior and shared hierarchy reciprocity.

---

### Task 1: BIM index contract

**Files:** `src/bim.rs`, `tests/bim.rs`.

- [x] Test formula floors and an interior known vector.
- [x] Test paper vertex example `(0.25, 0.5, 0.25), w=2` and selected
  correction result `(3,1,3)` under the paper's third/second-axis rule.
- [x] Test edge ties, invalid barycentrics, resolution bounds, and all valid
  index sums for resolutions 0 through 8.
- [x] Implement f64 and exact rational encoding, validity and integer vertices.
  A packed/serialized ID format is outside the requested scope.
- [x] Run targeted tests and the full suite.

### Task 2: Mesh validation and projection

**Files:** `src/mesh.rs`, `src/projection.rs`, `tests/mesh_projection.rs`.

- [x] Test valid tetrahedron and icosahedron fixtures plus malformed, open,
  inward, disconnected, and non-spherical topology.
- [x] Test gnomonic forward/inverse round trips and barycentric reconstruction.
- [x] Implement closed oriented manifold validation and projection APIs.
- [x] Run targeted tests and full suite.

### Task 3: Face locator and point-to-cell

**Files:** `src/lookup.rs`, `src/dggs.rs`, `tests/point_location.rs`.

- [x] Test bucket candidate completeness against exhaustive point-in-face
  results for deterministic sphere samples and all mesh vertices/edge points.
- [x] Test stable lower-face-ID tie behavior.
- [x] Implement conservative bucket insertion using spherical triangle bounds;
  keep exhaustive fallback for correctness and count fallback use.
- [x] Implement point-to-cell as locate, project, barycentric, BIM.
- [x] Run targeted tests and full suite.

### Task 4: Cell geometry and hierarchy

**Files:** `src/bim.rs`, `src/dggs.rs`, `tests/bim.rs`, `tests/robustness.rs`.

- [x] Test cell corner vertices against independently refined planar reference
  triangles at resolutions 0–8.
- [x] Test `parent(children(cell))` and exact four-child coverage per base face.
- [x] Implement paper's orientation-dependent vertex formulas, parent, and
  children using integer BIM arithmetic.
- [x] Run targeted tests and full suite.

### Task 5: Neighbors and cross-face connectivity

**Files:** `src/topology.rs`, `src/dggs.rs`, `tests/neighbors.rs`.

- [x] Test within-face three-neighbor reciprocity, cross-face edge reciprocity,
  and no duplicate/self neighbors around mesh vertices.
- [x] Implement BIM-local neighbor offsets and derive/validate edge-frame
  transforms from shared base-mesh vertex correspondence.
- [x] Run targeted tests and full suite.

### Task 6: Aperture-3 hex extension

**Files:** `src/hex_a3.rs`, `tests/hex_a3.rs`, `docs/HEX_A3.md`.

- [x] Document published dual aperture-3 topology, exact implicit face/vertex
  numbering, resolution convention, pentagons and the metric realization choice.
- [x] Test global cell counts, twelve pentagons, six neighbors for ordinary
  hexes, shared parent/child incidence and reciprocal edge frames across seams.
- [x] Implement implicit topology and budgeted validated Voronoi geometry.
- [x] Run targeted tests, property tests and larger stress validation.

### Task 7: Scientific record and final verification

**Files:** `README.md`, `docs/DESIGN.md`, `docs/HEX_A3.md`.

- [x] Document paper-supported algorithms separately from project extensions.
- [x] Run formatting, strict clippy, debug/release suites, stress and doctest.
- [x] Review the implementation against each contract in the design doc;
  independent review findings corrected and covered by regression/mutation tests.
