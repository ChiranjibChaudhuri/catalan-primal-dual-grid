# Prospective prepared slice-frame optimization

2026-10-30, after quiet baseline2 timing and before optimized implementation
or timing. Baseline unprepared root-map microbatch median: 5.0934 ms/20000
(254.67 ns/evaluation). Default fresh center batch: 6.4088 ms/7682
(834.26 ns/cell). Root-map work is therefore a plausible target, although
this arithmetic scale comparison is not a sampled profiler fraction and
cannot attribute topology/query costs. Warm polygon and neighbor costs are
mostly outside the selected scope and may remain slower than DGGAL.

Keep exact historical slice_dice_inverse arithmetic as the public oracle.
Move only triangle-dependent validation/normalization/constants into a
private immutable frame reused by direct default site evaluation. Preserve
product evaluation order and all dynamic barycentric checks. A grid stores
exactly one frame per root face; with_geometry recomputes it when selecting
the slice-and-dice policy and clears it for other policies. Rigid rotations,
reindexings and accepted near-unit arbitrary public inputs remain supported.
Tests compare all roots/rotations/endpoints/error inputs against a retained
independent copy of historical arithmetic at f64-bit precision. Full output
fingerprints compare whole A4L4, A3L5 and all fine patches before/after.

After correctness/full-suite verification and a new quiet grant, repeat the
entire unchanged baseline protocol under a new optimized label. Compare
both native whole/fine batches and DGGAL again; retain regressions and all
samples. If measurements do not justify adopting the cache, revert production
changes while keeping this experiment and its unsuccessful evidence.
