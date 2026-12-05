"""Selected mutation sensitivity checks; restores each source file in finally.

Run alone from the crate root. A mutation counts as detected only when the
designated test executes and fails; compiler errors do not count.
"""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "target" / "mutation-logs"
REPORT = ROOT / "docs" / "validation" / "mutations.json"

CASES = [
    ("floor_to_ceil", "src/bim.rs", ".floor()", ".ceil()", "bim", "uses_paper_floor_rule"),
    ("remove_base_row_saturation", "src/bim.rs", ".floor() as u32).min(r - 1)", ".floor() as u32).min(r)", "bim", "all_lattice_boundary"),
    ("accept_out_of_face_row", "src/bim.rs", "(x as u64) < r", "(x as u64) <= r", "bim", "rejects_indices_whose_geometry"),
    ("reverse_triangle_winding", "src/bim.rs", "[[a, b + 1, c + 1], [a + 1, b, c + 1], [a + 1, b + 1, c]]", "[[a + 1, b + 1, c], [a + 1, b, c + 1], [a, b + 1, c + 1]]", "bim", "exhaustive_geometry"),
    ("wrong_child_offset", "src/bim.rs", "[[0, 1, 1], [1, 0, 1]", "[[0, 0, 1], [1, 0, 1]", "bim", "exhaustive_geometry"),
    ("wrong_cross_face_axis", "src/topology.rs", ".map_or(r - 1, |i| coords[i])", ".map_or(r - 1, |i| coords[(i + 1) % 3])", "neighbors", "every_neighbor"),
    ("remove_longitude_wrap", "src/lookup.rs", "[-TAU, 0.0, TAU]\n                    .into_iter()\n                    .filter_map", "[0.0, 0.0, 0.0]\n                    .into_iter()\n                    .filter_map", "robustness", "rotated_and_deformed"),
    ("wrong_hex_edge_frame", "src/hex_a3.rs", "(3 * g + ((a + 2) % 3) as u64, 1)", "(3 * g + ((a + 1) % 3) as u64, 1)", "hex_a3", "analytical_faces"),
    ("disable_delaunay_guard", "src/hex_a3.rs", "if distance - radius <= 256.0 * f64::EPSILON * (distance + radius)", "if false && distance - radius <= 256.0 * f64::EPSILON * (distance + radius)", "robustness", "invalid_hex_realizations"),
    ("unstable_small_cap_angle", "src/lookup.rs", "v.map(|p| Self::edge_normal(center, p).length().atan2(center.dot(p)))", "v.map(|p| center.dot(p).clamp(-1.0, 1.0).acos())", "point_location", "tiny_face"),
    ("unstable_tiny_edge_normal", "src/lookup.rs", "a.cross(if a.dot(b) >= 0.0 { b - a } else { b + a })", "a.cross(b)", "point_location", "tiny_face"),
    ("disable_scaled_plane_guard", "src/projection.rs", "if delta.dot(unit).abs() > 1e-12", "if false && delta.dot(unit).abs() > 1e-12", "mesh_projection", "finite_huge"),
    ("omit_next_level_domain_check", "src/hex_a3.rs", "self.cell_count(cell.resolution + 1)?;", "self.cell_count(cell.resolution)?;", "stress", "large_base"),
]

def run(command, name):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=300)
    (LOGS / f"{name}.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    return result

def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    baseline = run(["cargo", "test", "--all-targets"], "baseline")
    if baseline.returncode:
        raise RuntimeError("baseline is not green; see target/mutation-logs/baseline.txt")
    results = []
    for name, filename, old, new, suite, test in CASES:
        path = ROOT / filename
        original = path.read_bytes()
        text = original.decode("utf-8")
        matches = text.count(old)
        if matches != 1:
            raise RuntimeError(f"mutation anchor {name} matched {matches} times (expected 1)")
        try:
            path.write_bytes(text.replace(old, new, 1).encode("utf-8"))
            command=["cargo", "test", "--test", suite, test, "--", "--test-threads=1"]
            if suite == "stress":
                command.append("--include-ignored")
            result = run(command, name)
            detected = result.returncode != 0 and "test result: FAILED" in result.stdout
            results.append({"mutation": name, "suite": suite, "test": test, "detected": detected})
            print(f"{name}: {'DETECTED' if detected else 'NOT DETECTED'}", flush=True)
        finally:
            path.write_bytes(original)
    restored = run(["cargo", "test", "--all-targets"], "restored")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", encoding="utf-8", newline="\n") as report_file:
        report_file.write(
            json.dumps({"cases": results, "restored_suite_passed": restored.returncode == 0}, indent=2) + "\n"
        )
    if restored.returncode or not all(r["detected"] for r in results):
        return 1
    print(f"{len(results)} / {len(results)} selected mutations detected; restored suite passed.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
