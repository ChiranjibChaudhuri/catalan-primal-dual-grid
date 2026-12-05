# Hex finalization execution ledger

Plan: `docs/superpowers/plans/2026-10-29-hex-finalization.md`. (internal planning note, not included in this repository)

- Baseline: targeted pentagon contraction confirmed for apertures 3/7/13;
  aperture 4 is scale-neutral asymptotically. Baseline defect-lineage set has
  140,712 cell queries through level 8 and zero errors.
- First candidate: exact spherical pentagon-radius calibration. Initial
  complete levels and random samples passed, but inherited-lineage tests
  found 1,440 non-Delaunay failures. Rejected for supported use; quarantined
  behind an explicit experimental feature and kept for reproducibility.
- Ruling: use equilateral intrinsic charts with one final spherical map.
  This follows the analytical/on-demand requirement without a global solver.
- Prototype bug: folding only at the root loses winding around a fivefold
  cone. Depth-seven vertex 1866242 produced chart disagreement 1.881e-3 and
  Delaunay margin about -0.936. Intermediate-level folding fixes it; the
  regression now has zero observed chart disagreement and margin >0.48.
- An independent reviewer verified the intrinsic child masks/reflection and
  exact one-crossing invariant. Deep shared-corner and edge-midpoint tests
  pass through all checked index levels.
- Final intrinsic measurements: full datasets regenerated with intermediate
  folding; 140,712 defect-lineage queries have zero errors; 72,000 deeper
  samples have zero errors. Initial 48 complete intrinsic configurations pass;
  additional base refinements 1 and 3 were evaluated as a held-out test.
- Native policy identity, CLI choice, sparse/full agreement, rotation,
  retention, known upper index domain and comparator failures have tests.
- Completed: 174 complete configurations / 5,065,128 cell observations across
  all methods; selected intrinsic method 78 / 2,294,976. All raw values audited.
  Four vector figure masters and 300 dpi previews rendered and inspected.
- Completed: independent final code review found no actionable issue; preserved
  probe reran 4,800 upper-domain cases and 240 arbitrary-direction checks.
- Completed: full all-feature suite, documentation test, explicit release
  stress, formatting and Clippy passed. Final counts are in `artifact_qa.json`.
- Research source and measurements frozen at version 0.2.0; archive is generated
  by `package_research.py` (not included in this repository) and every entry was verified against its manifest.

The optional preference question received no answer during independent
experiments. Working choice: preserve analytical geometry, as previously
requested. No global iterative optimizer was introduced.
