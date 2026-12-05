"""Outward-rounded exact-canonical slice-and-dice distortion certificate.

No sampled derivative maxima enter this calculation. Rational Machin series
enclose pi; radical arithmetic uses directed Decimal intervals. The interval
primitives are the previously reviewed standard-library proof utilities.
This does not certify execution of binary64 geometry or all-level Delaunay.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UTIL = ROOT / "experiments/proofs/certify_base_constants.py"
spec = importlib.util.spec_from_file_location("reviewed_interval_utilities", UTIL)
iv = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = iv
spec.loader.exec_module(iv)
I = iv.Interval


def atan_inverse_bounds(n, terms):
    """Exact alternating-series bounds for atan(1/n), with even terms."""
    if type(n) is not int or n <= 1 or type(terms) is not int or terms < 2 or terms % 2:
        raise ValueError("integer n>1 and positive even terms required")
    z = Fraction(1, n)
    total = sum(((-1)**k * z**(2*k+1) / (2*k+1) for k in range(terms)), Fraction())
    return total, total + z**(2*terms+1)/(2*terms+1)


def pi_bounds(precision):
    terms = 2 * (precision + 20)
    alo, ahi = atan_inverse_bounds(5, terms)
    blo, bhi = atan_inverse_bounds(239, terms)
    # Machin's identity: pi = 16 atan(1/5) - 4 atan(1/239).
    return I(I.from_fraction(16*alo-4*bhi).lo,
             I.from_fraction(16*ahi-4*blo).hi)


def constants(precision=80):
    if type(precision) is not int or precision < 40:
        raise ValueError("precision must be an integer >=40")
    iv.PRECISION = precision
    pi = pi_bounds(precision)
    r5 = I.point(5).sqrt()
    k = ((5+2*r5)/15).sqrt()
    t = ((5+r5)/10).sqrt()
    sine36 = ((5-r5)/8).sqrt()
    a0 = pi/15
    jac = 4*a0/I.point(3).sqrt()
    pstar = a0/(1-t)
    dstar = t/(1-t.square()).sqrt()*sine36*(1-k.square())*pstar
    astar = 2*((1-k)/(1+k)).sqrt()
    bstar = (dstar.square()+2*(1-k)*pstar.square()).sqrt()
    upper = 2*(astar+bstar)
    lower = jac/upper
    alpha = lower/2
    if not 0 < alpha.lo < alpha.hi < 1:
        raise ValueError("cap-cosine series requires alpha in (0,1)")
    # 1-cos is increasing on [0,1]; evaluating exact endpoint rationals
    # and widening each Taylor series encloses the entire alpha interval.
    cap = I(iv.one_minus_cos_enclosure(alpha.lo)[0],
            iv.one_minus_cos_enclosure(alpha.hi)[1])
    lowarea = 15*cap
    uparea = 64*upper.square()/24
    return {name: value.document() for name, value in {
        "pi": pi, "cos_theta_max": k, "cos_theta_min": t,
        "sin_apex_halfangle": sine36, "root_area": a0,
        "area_jacobian_J": jac, "phi_m_upper_bound_P": pstar,
        "theta_m_upper_bound_D": dstar, "radial_upper_bound_A": astar,
        "angular_upper_bound_B": bstar, "metric_upper_K": upper,
        "metric_lower_j": lower, "cap_lower_radius_alpha": alpha,
        "normalized_area_lower_L": lowarea,
        "normalized_area_upper_U": uparea}.items()}


class CertificateChecks(unittest.TestCase):
    def test_machin_interval_contains_independently_tabulated_pi(self):
        iv.PRECISION = 80
        p = pi_bounds(80)
        # This independent 50-digit decimal is a containment smoke check;
        # the rational alternating remainder is the proof of the enclosure.
        q = Decimal("3.14159265358979323846264338327950288419716939937510")
        self.assertLess(Fraction(p.lo), Fraction(q) + Fraction(1, 10**50))
        self.assertGreater(Fraction(p.hi), Fraction(q))

    def test_radicals_satisfy_independent_seed_relations(self):
        r = constants(80)
        k = I(Decimal(r["cos_theta_max"]["lower"]), Decimal(r["cos_theta_max"]["upper"]))
        t = I(Decimal(r["cos_theta_min"]["lower"]), Decimal(r["cos_theta_min"]["upper"]))
        r5 = I.point(5).sqrt()
        # Adjacent normalized icosahedron face centers have dot sqrt(5)/3;
        # their normalized sum is the nearest point of their spherical edge.
        residual = t.square()*(1+r5/3)-2*k.square()
        self.assertLessEqual(residual.lo, 0)
        self.assertGreaterEqual(residual.hi, 0)
        apex_cosine_residual = (r5/3-k.square())/(1-k.square())-(r5-1)/4
        self.assertLessEqual(apex_cosine_residual.lo, 0)
        self.assertGreaterEqual(apex_cosine_residual.hi, 0)

    def test_recomputation_at_140_digits_is_contained(self):
        wide, narrow = constants(80), constants(140)
        for name in wide:
            with self.subTest(name=name):
                self.assertLessEqual(Decimal(wide[name]["lower"]), Decimal(narrow[name]["lower"]))
                self.assertGreaterEqual(Decimal(wide[name]["upper"]), Decimal(narrow[name]["upper"]))
        self.assertGreater(Decimal(wide["normalized_area_lower_L"]["lower"]), 0)

    def test_exact_fraction_interval_operations(self):
        iv.PRECISION = 80
        for a, b in ((Fraction(1, 7), Fraction(3, 11)), (Fraction(-8, 3), Fraction(5, 13))):
            ai, bi = I.from_fraction(a), I.from_fraction(b)
            for enclosure, exact in ((ai+bi, a+b), (ai*bi, a*b), (ai/bi, a/b)):
                self.assertLessEqual(Fraction(enclosure.lo), exact)
                self.assertGreaterEqual(Fraction(enclosure.hi), exact)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", type=int, default=80)
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE/"map-constants-certified.json")
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CertificateChecks))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.test_only:
        return
    bounds = constants(args.precision)
    evidence = [Path(__file__), UTIL]
    payload = {
        "schema": "canonical-slice-dice-distortion-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "precision_decimal_digits": args.precision,
        "environment": {"python": sys.version, "platform": platform.platform()},
        "domain": "Exact canonical 60-face pentakis seed, unit equilateral root metric, exact-real slice-and-dice map; compatible exact refinement charts.",
        "not_certified": ["Native floating-point execution", "Congruence of every tolerated binary64 input", "All-level native global Delaunay validity", "Voronoi equal area or CV optimality"],
        "rounding": "80/140-digit directed Decimal interval arithmetic; Decimal.sqrt nearest rounded then adjacent decimals; exact rational Machin and cosine alternating remainders.",
        "formulae": {"K": "2(A+B)", "j": "J/K", "L": "15(1-cos(j/2))", "U": "64*K^2/24"},
        "bounds": bounds,
        "checks": {"unit_tests_passed": result.testsRun, "same_algorithm_precision_recomputation_digits": 140},
        "inputs": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in evidence},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2)+"\n", encoding="utf-8")
    for name in ("metric_lower_j", "metric_upper_K", "normalized_area_lower_L", "normalized_area_upper_U"):
        print(name, bounds[name])


if __name__ == "__main__":
    main()
