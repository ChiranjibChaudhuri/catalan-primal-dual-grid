"""Selected native arithmetic/contract mutations; run alone, restores sources.

Reuses the core mutation runner, which requires executed failing tests rather
than counting compilation failures. Logs and evidence are separate from the
historical core report.
"""
import sys
import mutation_check as runner

runner.LOGS = runner.ROOT / "target" / "native-mutation-logs"
runner.REPORT = runner.ROOT / "docs" / "validation" / "native_mutations.json"
runner.CASES = [
    ("wrong_tangent_bisector", "src/hex_metric.rs", "u.length_squared() / 2.0", "u.length_squared() / 3.0", "hex_metric", "sparse_metrics_match"),
    ("wrong_dense_unrank", "src/native/identity.rs", "let t = n - 1 - u - v;", "let t = n - 1 - u;", "native", "dense_identity"),
    ("swap_epsg_axis_order", "src/geographic.rs", "Crs::Epsg4326 => self.direction(a, b)", "Crs::Epsg4326 => self.direction(b, a)", "geographic", "authalic_coordinates"),
    ("accept_repeated_traversal", "src/spherical.rs", "if (sweep - TAU).abs() > 1e-6 || (turn - TAU).abs() > 1e-6 {", "if false && ((sweep - TAU).abs() > 1e-6 || (turn - TAU).abs() > 1e-6) {", "geographic", "polygon_constructor"),
    ("containment_as_overlap", "src/native/query.rs", "contains_polygon(&q.polygon(child)?)", "overlaps(&q.polygon(child)?)", "native_queries", "geometric_hex_subzones"),
    ("compact_incomplete_coverage", "src/native/sets.rs", "expansion.iter().all(|z| original.contains(z))", "expansion.iter().any(|z| original.contains(z))", "native_queries", "compaction_preserves"),
    ("accept_malformed_shape", "src/native/export.rs", "if !shape.is_object()", "if false && !shape.is_object()", "native_cli", "scalar_data_and_single"),
    ("accept_structured_scalar", "src/native/export.rs", "            .any(|v| v.is_array() || v.is_object())", "            .any(|v| v.is_array() && v.is_object())", "native_cli", "scalar_data_and_single"),
    ("ignore_refinement_budget", "src/native/mod.rs", ".is_none_or(|n| n > self.limits.max_visits)", ".is_none_or(|_| false)", "native", "invalid_queries"),
]

if __name__ == "__main__":
    sys.exit(runner.main())
