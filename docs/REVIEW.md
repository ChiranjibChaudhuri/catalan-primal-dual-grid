# Independent review and dispositions

2026-10-27: one independent reviewer examined the completed source, tests,
math and design documentation, ran the 33-test suite present at review time,
and built separate probes under `target/`. The reviewer did not edit source.
No claim is made that a reviewer formally verified the program.

## Important findings, all reproduced and corrected

1. Tiny-face cap bounds: acos(dot) near one underestimated an angle by more
   than the padding. A valid 26-face fixture could return face 2 while the
   lowest containing face was 0, without triggering fallback. Corrected with
   stable atan2 angle/latitude evaluation and inflated longitude bounds.
   Regression: `tiny_face_at_a_bucket_boundary_is_not_lost_to_angular_roundoff`.
2. Huge off-plane input: `p.length()` could overflow for a finite input,
   turning the plane tolerance into infinity. Corrected with a scaled plane
   residual and checked finite output coordinates. Regression:
   `finite_huge_off_plane_inputs_cannot_bypass_barycentric_validation`.
3. Next-level hex domain: current level validity did not imply the next
   level's full index space was representable. `children` could return IDs
   that `parents` rejected. Corrected by checking the next domain before
   constructing children. Regression: the large-base stress test.

Each reproducer failed before its fix and passed after it. The fix pass also
rotated the tiny-face fixture and exposed a further cancellation error in
direct cross-product edge normals. Subtracting/adding the nearby/opposite
endpoint before taking the cross product fixes that case; the expanded
tiny-face regression failed first and then passed. All four fixes have
dedicated mutations that must be detected by the validation harness.

The reviewer found no further defect in BIM correction selection, rational
encoding, triangle neighbor reciprocity, the twelve-pentagon count or shared
hex hierarchy. The initial review's three important findings were blocking;
their correction was checked with regression tests and a fresh full suite.
The post-fix code was not sent to a second independent reviewer.

## Boundaries of review

Novelty, measured performance, formal floating point correctness,
ellipsoidal accuracy, nested hex geometry and O(1) hex operations were not
evaluated. These are outside the implementation's claimed guarantees.
The reviewer noted that the original horizon tests did not bound front-side
accuracy. An additional regression now checks forward/inverse and planar
reconstruction while approaching the horizon through normal components
1e-3, 1e-6, 1e-9 and 1e-12; no arbitrarily-near-horizon guarantee is made.
