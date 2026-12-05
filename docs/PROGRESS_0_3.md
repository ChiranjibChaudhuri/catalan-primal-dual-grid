# Version 0.3 capability work ledger

Plan: `docs/superpowers/plans/2026-10-29-native-research-capabilities.md`. (internal planning note, not included in this repository)

Scope selected from the user's request: metrics/area centroids, topology
searches and a complete-level numerical audit. Geometry tuning and external
format engines are separate future work. Existing root/folder is catalan-dggs.

Frozen v0.2 ZIP SHA-256:
`06fb2dd0f1a3d5540fc879ac9821b1a113daf7b58abb45cfb55c5afc6c218f6f`.

Completed 2026-10-29. Plan tasks 1–4 are implemented and verified.

## Implementation and review

- Added fallible analytical surface moments/area centroids, stable edge lengths,
  perimeter and native quality metrics. The representative center is unchanged.
- Added deterministic disks, rings, scalar hop distance and minimum-hop paths,
  with separate visit and returned-collection budgets.
- Added complete finite-level geometry/adjacency/area/Delaunay audits with
  resource preflight and no skipped failed cells or partial success.
- Added six matching CLI commands, native API docs and version-0.3 fixtures.
  Cargo package version is 0.3.0; existing grid identities remain unchanged.

Feature tests were first run against unimplemented capability stubs and failed,
then passed after implementation. Numerical regressions were also observed
before their fixes: radial-offset cancellation in tiny rotated polygons,
subtraction in theta/sin(theta)-1, norm-squared underflow, and amplification
at nearly antipodal edges. Stable offsets, a sinc expansion, scaled
normalization and bounded large-polygon edge terms address these cases.

Independent final review found one further issue: slender accepted custom
polygons could yield an incorrect centroid outside the polygon. Both new
regression tests failed before the fix. Surface moments are now fallible,
reject A/L² <= sqrt(eps), and verify containment of the normalized moment.
All ten metric tests then passed. This conditioning guard is not an error
bound or a claim that every valid f64 polygon has a resolvable moment.

The follow-up review reported no remaining findings. Its preserved probe
rejects 24 slender cases, accepts six regular tiny triangles through h=1e-160,
and completes 3,200 metric query attempts across families/policies/levels
with zero geometry or metric failures and all centroids contained. These
attempts include repeated ranks/settings; they are sampled checks.

## Final verification

- `cargo test --locked --all-targets --all-features`: 136 passed, zero failed;
  one stress test intentionally ignored in this invocation.
- `cargo test --locked --doc`: one passed.
- `cargo test --locked --release --test stress -- --ignored`: one passed.
- `cargo fmt --check` and strict all-target/all-feature Clippy passed.
- Snapshot: 52 polygons and 15 complete-level audits over 37,944 cells;
  maximum audit area-closure residual 1.777e-15 steradians.
- Independent 320-digit oracle: all 52 passed; maximum centroid chord error
  2.640e-16 and relative moment error 2.850e-16 on these fixtures.
- Three legacy identity fixtures pass unchanged. The frozen v0.2 archive
  digest is checked during packaging, which also verifies every new ZIP entry.

Logs: `docs/validation/native_0_3_*.txt`. Reproduction, probe, raw results and
hash manifest: `experiments/native-capabilities-v0.3/README.md`.

Geometry policy/defaults were not tuned in this capability release. Full-level
audits are finite numerical checks; graph paths minimize hops and authalic
distances refer to the authalic sphere. The historical report and larger v0.2
experiment matrix remain separately frozen.
