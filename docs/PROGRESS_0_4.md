# Version 0.4 ledger — DGGAL native parity

Plan: docs/superpowers/plans/2026-10-29-dggal-native-parity.md (internal planning note, not included in this repository)
Spec: docs/superpowers/specs/2026-10-29-dggal-native-parity-design.md (internal planning note, not included in this repository)

User authorization: compare DGGAL capabilities and implement them for this grid;
earlier native-only and separate-folder instructions persist. Work stays in
catalan-dggs. No Git repository exists; do not invent commit/worktree steps.

Current DGGAL main checked via GitHub API: be5f31415e938c3fb76f7f73bf5972ae79189b88,
commit date 2026-10-26. Reference downloads are ignored target/research/dggal.

Pre-flight: Task 2 consumes existing scalar encode/decode and subzone order,
not Task 1; Task 3 consumes both new interfaces and must preserve exact names.
Old scalar decode must keep rejecting unspecified multidimensional selections.

Implementation decisions: use configuration-scoped ordinal IDs and local
topological slots; do not force all native zones into 64 bits or invent compass
directions. Use an explicit tensor-layout marker and no implicit dimension
selection. Projected CRS/net and foreign DGGRS integration are outside the
requested single-grid native library context.

Builder check: fresh independent reviewer found nothing important left in the
design, including numeric boundaries and tensor ordering/budgets.

Task 1 RED: all three native_interop tests failed with missing-capability errors
against temporary interfaces. Implementing checked ordinals, reciprocal slots
and CRS extents next.

Baseline: 136 routine tests passed with all targets/features (one stress ignored).
Task 1 complete: native_interop 3/3 passed after the observed RED run.
Task 2 complete: native_tensor 5/5 passed after all five failed against tensor
stubs. Fixtures verify all five primitive families, six time/band slices,
nonalphabetic axis order, null/singleton/regular string axes, malformed layouts,
unknown/missing/out-of-range selections, aggregate budgets and product overflow.

Task 3 complete: parity_cli 5/5 and combined native_interop/native_tensor 8/8
passed. Discovery, numeric ID, neighbor, extent and encode-data commands plus
togeo --slice are available. CLI success tests first failed for missing
commands/manifest. Invalid requests preserve existing output files.

Source inventory independently parsed from pinned src/dggrs.ec: all 58 map
entries match; the only excluded method is the optional private
computeGeodesisZoneArea helper. Baseline's 12 command names also match.

Version 0.4.0 staged. Historical 0.3 snapshot and packaging runners reject
other package versions before writing data. Frozen archive hashes will be
verified during new packaging. Final tests/review are pending.

Final review fix: valid dimension names containing comma/equals signs could
be encoded but not selected in the CLI. Regraded as an Important round-trip
gap. delimiter_dimension_names_round_trip_with_structured_slice_pairs failed
with "slice requires name=index pairs" before the fix. Added a JSON array
of [name,index] pairs form, preserving duplicate detection and shorthand.
The root cause was delimiter-based CLI tokenization, not native tensor layout.

Clarification: regular-grid string/numeric metadata is structurally checked
and retained; physical spacing, duration syntax and monotonicity are not
interpreted or certified. This does not affect checked index-based slicing.

Final independent review: no Critical issues. The delimiter-name finding was
Important and is now fixed: the regression passed after the observed failure.
Reviewer probes passed 182 maximum-level ordinal/reciprocal-slot samples across
26 supported configurations, 1,504 sampled geographic extents, constrained
hex tensor validation-order checks, and no-overwrite CLI failure checks.

Final: minor (deferred): the encoder counts geometric hex subzones before
rejecting an obviously invalid scalar payload. With max_sites=1 it can report
the geometry resource error first. Work is bounded and no successful output
is produced; earlier invalid-payload preflight is a future optimization.

Final: Ruling: opaque regular-grid metadata stays structural/index validation,
without physical/date interpretation. If a producer gives nonsensical spacing,
that metadata is retained rather than certified; selected data indices remain
correct. This limitation is explicit in the technical comparison.
Final: Ruling: other grids, foreign projected nets, language bindings, DGGAL
binary compatibility and OGC service conformance remain outside this native
single-grid implementation; those clients need separate integration work.
Final: Ruling: exhaustive all-domain floating-point geometry is not asserted;
finite-level audits and domain-boundary samples provide numerical evidence,
while integer identities/topology retain their checked contracts.
Final review's pending release checks and package verification will be completed
before release; these are required deliverables, not deferred judgments.

## Completed verification

Post-review full suite: 150 routine tests passed, zero failed; one stress test
ignored in this invocation and then passed separately in release. One doctest
passed. Formatting and strict all-target/all-feature Clippy passed. The added
tests are 3 interop, 5 tensor and 6 CLI/discovery tests (14 total).

Release workflow capture was regenerated after the CLI fix: eight
configurations, 7,874 complete level-1 audit cells, and all ID/neighbor/extent/
tensor/shorthand-and-structured-slice workflows passed. Both historical runner
guards rejected version 0.4 before writing; snapshot/manifest hashes remained
unchanged. Preserved independent Rust review probes were compiled and rerun:
182 ordinal/topology samples, 1,504 extents, and pregeometry input checks passed.

Source/evidence packaging succeeded and verified all 238 ZIP entries. The
frozen v0.2 and v0.3 archives both matched their known SHA-256 values. Current
bundle: output/catalan_native_parity_v0.4.0.zip (historical release archive, not included in this repository); its digest is in the neighboring
sha256.txt file. Repack after these final documentation changes to include
the completed ledger/plan. The bundle excludes build outputs and historical
report assets; previous archives remain separate.

Completion uses the already authorized standalone folder. No Git metadata,
branch merge, push or publishing operation exists or is required here.
