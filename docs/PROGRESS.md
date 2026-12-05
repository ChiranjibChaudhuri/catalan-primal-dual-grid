# Execution ledger — docs/IMPLEMENTATION_PLAN.md

2026-10-27: Resuming the isolated crate; parent directory has no Git repository.
Ruling: keep the user-requested subfolder as the isolated workspace; no unrelated repository changes.
Ruling: exact combinatorics and algebraic constructions are distinguished from f64 spherical evaluation; testing cannot establish mathematical exactness of floating point.
Ruling: base-face boundary floor results require saturation to r-1 before the paper's vertex-sum correction. Otherwise boundary IDs can describe geometry outside their base face. Cover this with exhaustive lattice-boundary tests.
Ruling: aperture 3 means dual 1-to-3 refinement, with shared vertex children and noncongruent geometry. Do not require three uniquely owned, geometrically nested hex children: that contract is false. Specify and test shared parents explicitly.
Pre-flight: triangle BIM produces IDs consumed by projection, topology, and locator; keep its coordinate domain 0..r-1. Triangle edge degree is three (the plan's six-neighbor wording is an error).
Hex design: use an independently documented centroid/edge-flip dual construction as an explicit reference. It must not be advertised as a completed implicit constant-memory hex MBD algorithm.

Task 1: complete — exact rational and f64 BIM, valid bands, lattice geometry;
exhaustive independent geometry and boundary checks through level 8.
Task 2: complete — immutable validated mesh and scaled radial/planar APIs;
projection, malformed meshes, extreme vectors and horizon regressions.
Task 3: complete — conservative cap buckets, observable fallback and point encoding;
tested against exhaustive lookup over canonical/deformed/rotated meshes.
Task 4: complete — integer hierarchy and oriented geometry, independent area checks.
Task 5: complete — exact cross-face permutations, independent global edge oracle.
Task 6: complete within HEX_A3.md contract — implicit exact A3 topology, shared
parents, validated materialized metric levels, twelve persistent pentagons;
full large-base realization and high-resolution implicit query tests.

Ruling: a packed serialized ID layout is not required to implement the
requested DGGS algorithms; public typed integer IDs are the stable interface.
Ruling: use a conservative spherical cap for bucket construction instead of
sampling edge extrema; the exact-real containment argument is in MATHEMATICS.md.
Ruling: review scratch probes remain in ignored target/; source changes stay
inside catalan-dggs. There is no Git range, commit, branch merge or deployment.

Independent final review: three important findings reproduced — unstable tiny
cap angle, overflowed planar tolerance, and unchecked next-level hex domain.
All corrected in a consolidated fix pass with observed failing/passing tests.
Extending the tiny-face regression found and corrected direct edge-normal
cancellation. See REVIEW.md for the full dispositions and declined judgments.

Task 7: complete — final `python scripts/validate.py` returned exit 0 for
formatting, strict clippy, the debug suite, executable doctest, release suite
including stress, and the release example. Final unique test functions:
36 regular + 1 stress + 1 doctest = 38, all passed. The 3 property tests each
exercise 1,024 generated cases per run. `python scripts/mutation_check.py`
detected 13/13 selected faults and confirmed a green restored suite.
Detailed command output and machine-readable results are preserved under
docs/validation/. No universal optimality or formal floating point proof is claimed.

