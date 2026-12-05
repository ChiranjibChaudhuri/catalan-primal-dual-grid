"""Outward-rounded base realization certificate (Python standard library only).

Default: run rational containment tests and certify every exported k=4 base
face, plus the optional complete-study k=1 base. --test-only runs the tests.
JSON output endpoints are decimal strings, not rounded binary64 numbers.

This is a conditional local-distortion certificate, not a certificate of the
global radial atlas homeomorphism, refinement coverage, or Delaunay property.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from decimal import Decimal,localcontext,ROUND_FLOOR,ROUND_CEILING,ROUND_HALF_EVEN
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import struct
import unittest

ROOT=Path(__file__).resolve().parents[2]
PRECISION=80


def rounded(operation,rounding):
    with localcontext() as context:
        context.prec=PRECISION
        context.rounding=rounding
        return operation()


def sqrt_enclosure(value):
    """Enclose sqrt(exact Decimal value), including Decimal.sqrt's rounding.

Decimal.sqrt is correctly rounded to nearest, even when the context's
rounding field differs. Its adjacent representable decimals therefore enclose
the exact root. next_minus/next_plus use that same precision context.
"""
    if not isinstance(value,Decimal) or not value.is_finite() or value<0:
        raise ValueError("finite nonnegative Decimal required")
    if value==0: return Decimal(0),Decimal(0)
    with localcontext() as context:
        context.prec=PRECISION
        context.rounding=ROUND_HALF_EVEN
        root=value.sqrt(context=context)
        return root.next_minus(context=context),root.next_plus(context=context)


def exact_binary64(value):
    """The JSON-decoded binary64 value, without shortening its exact decimal."""
    if type(value) not in (int,float): raise ValueError("numeric binary64 coordinate required")
    result=Decimal.from_float(float(value))
    if not result.is_finite(): raise ValueError("finite binary64 coordinate required")
    return result


@dataclass(frozen=True)
class Interval:
    lo: Decimal
    hi: Decimal

    def __post_init__(self):
        if not all(isinstance(x,Decimal) and x.is_finite() for x in (self.lo,self.hi)) or self.lo>self.hi:
            raise ValueError("finite ordered Decimal endpoints required")

    @classmethod
    def point(cls,value):
        if isinstance(value,cls): return value
        decimal=value if isinstance(value,Decimal) else Decimal(value)
        return cls(decimal,decimal)

    @classmethod
    def from_fraction(cls,value):
        value=Fraction(value)
        numerator,denominator=Decimal(value.numerator),Decimal(value.denominator)
        return cls(rounded(lambda:numerator/denominator,ROUND_FLOOR),rounded(lambda:numerator/denominator,ROUND_CEILING))

    def __add__(self,other):
        other=self.point(other)
        return Interval(rounded(lambda:self.lo+other.lo,ROUND_FLOOR),rounded(lambda:self.hi+other.hi,ROUND_CEILING))
    __radd__=__add__

    def __neg__(self):
        # Decimal unary '-' applies the ambient precision; copy_negate is exact.
        return Interval(self.hi.copy_negate(),self.lo.copy_negate())

    def __sub__(self,other): return self+-self.point(other)
    def __rsub__(self,other): return self.point(other)+-self

    def __mul__(self,other):
        other=self.point(other)
        corners=[(a,b) for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
        return Interval(min(rounded(lambda:a*b,ROUND_FLOOR) for a,b in corners),
                        max(rounded(lambda:a*b,ROUND_CEILING) for a,b in corners))
    __rmul__=__mul__

    def __truediv__(self,other):
        other=self.point(other)
        if other.lo<=0<=other.hi: raise ValueError("division interval contains zero")
        reciprocal=Interval(rounded(lambda:Decimal(1)/other.hi,ROUND_FLOOR),rounded(lambda:Decimal(1)/other.lo,ROUND_CEILING))
        return self*reciprocal

    def __rtruediv__(self,other): return self.point(other)/self

    def square(self):
        endpoints=(self.lo,self.hi)
        lower=Decimal(0) if self.lo<=0<=self.hi else min(rounded(lambda:x*x,ROUND_FLOOR) for x in endpoints)
        return Interval(lower,max(rounded(lambda:x*x,ROUND_CEILING) for x in endpoints))

    def sqrt(self):
        if self.lo<0: raise ValueError("square root interval is not nonnegative")
        return Interval(sqrt_enclosure(self.lo)[0],sqrt_enclosure(self.hi)[1])

    def absolute(self):
        if self.lo>=0: return self
        if self.hi<=0: return -self
        return Interval(Decimal(0),max(self.lo.copy_negate(),self.hi))

    def document(self): return dict(lower=str(self.lo),upper=str(self.hi))


def dot(a,b): return sum((x*y for x,y in zip(a,b)),Interval.point(0))
def subtract(a,b): return tuple(x-y for x,y in zip(a,b))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def norm(a): return sum((x.square() for x in a),Interval.point(0)).sqrt()


def normalized_vertices(raw):
    result=[]
    for row in raw:
        if not isinstance(row,(list,tuple)) or len(row)!=3: raise ValueError("three-component vertex required")
        exact=tuple(Interval.point(exact_binary64(x)) for x in row)
        length=norm(exact)
        if length.lo<=0: raise ValueError("zero or unresolved vertex norm")
        result.append(tuple(x/length for x in exact))
    return result


def gram_singular_values(g00,g01,g11):
    """Eigenvalue enclosures without subtracting nearly equal eigenroots."""
    discriminant=(g00-g11).square()+4*g01.square()
    lambda_max=(g00+g11+discriminant.sqrt())/2
    determinant=g00*g11-g01.square()
    if determinant.lo<=0 or lambda_max.lo<=0:
        raise ValueError("Gram positive definiteness unresolved; increase precision or reject face")
    lambda_min=determinant/lambda_max
    return lambda_min.sqrt(),lambda_max.sqrt()


def face_constants(v0,v1,v2):
    first=subtract(v1,v0)
    second=tuple((2*c-a-b)/Interval.point(3).sqrt() for a,b,c in zip(v0,v1,v2))
    sigma_min,sigma_max=gram_singular_values(dot(first,first),dot(first,second),dot(second,second))
    normal=cross(first,subtract(v2,v0))
    determinant=dot(v0,normal)
    height=determinant.absolute()/norm(normal)
    if height.lo<=0: raise ValueError("face plane meets origin or positive separation unresolved")
    return dict(d=height,sigma_min=sigma_min,sigma_max=sigma_max,c=height*sigma_min,C=sigma_max/height,
                signed_plane_numerator=determinant)


def one_minus_cos_enclosure(value,terms=32):
    """Alternating exact rational partials for 1-cos(x), 0 <= x <= 1.

For even terms, S_terms <= 1-cos(x) <= S_(terms+1). Successive
positive term magnitudes decrease, since their ratio is at most 1/12.
Conversion of the exact Fraction bounds to Decimal is directed outward.
"""
    if not isinstance(value,Decimal) or not 0<=value<=1 or type(terms) is not int or terms<2 or terms%2:
        raise ValueError("0<=x<=1 and a positive even term count required")
    x=Fraction(value)
    term=x*x/2
    partial=Fraction(0)
    for k in range(1,terms+1):
        partial+=term if k%2 else -term
        term*=x*x/((2*k+1)*(2*k+2))
    return Interval.from_fraction(partial).lo,Interval.from_fraction(partial+term).hi


def certify_document(document,source):
    vertices=normalized_vertices(document.get('base_vertices',[]))
    faces=document.get('base_faces',[])
    if not vertices or not isinstance(faces,list) or not faces: raise ValueError("complete exported base vertices/faces required")
    results=[]
    for face in faces:
        if not isinstance(face,list) or len(face)!=3 or any(type(j) is not int or not 0<=j<len(vertices) for j in face) or len(set(face))!=3:
            raise ValueError("invalid base face")
        results.append(face_constants(*(vertices[j] for j in face)))
    face_count=len(faces)
    c=Interval(min(r['c'].lo for r in results),min(r['c'].hi for r in results))
    C=Interval(max(r['C'].lo for r in results),max(r['C'].hi for r in results))
    alpha=c/2
    if not 0<alpha.lo<=alpha.hi<=1: raise ValueError("certificate's monotone cosine domain 0<c/2<=1 not established")
    cap=Interval(one_minus_cos_enclosure(alpha.lo)[0],one_minus_cos_enclosure(alpha.hi)[1])
    lower=face_count*cap/4
    upper=(face_count+4)*C.square()/24
    if lower.lo<=0: raise ValueError("strictly positive normalized-area lower bound unresolved")
    refinement=document.get('base_refinement',document.get('metadata',{}).get('base_refinement'))
    extrema={key:dict(lower=str(min(r[key].lo for r in results)),upper=str(max(r[key].hi for r in results))) for key in ('d','sigma_min','sigma_max','signed_plane_numerator')}
    return dict(source=source,base_refinement=refinement,vertex_count=len(vertices),face_count=face_count,
        all_exported_faces_evaluated=True,all_face_gram_determinants_proved_positive=True,all_face_plane_distances_proved_positive=True,
        c_lower=str(c.lo),C_upper=str(C.hi),L_lower=str(lower.lo),U_upper=str(upper.hi),
        enclosures=dict(c=c.document(),C=C.document(),L=lower.document(),U=upper.document()),
        facewise_ranges=extrema,
        extremal_lower_c_face=min(range(face_count),key=lambda i:results[i]['c'].lo),
        extremal_upper_C_face=max(range(face_count),key=lambda i:results[i]['C'].hi),
        conditional_on_global_radial_atlas_homeomorphism=True,global_homeomorphism_certified=False)


class CertificateTests(unittest.TestCase):
    def test_sqrt_bounds_contain_exact_irrational_root(self):
        lo, hi = sqrt_enclosure(Decimal(2))
        self.assertLessEqual(Fraction(lo) ** 2, Fraction(2))
        self.assertGreaterEqual(Fraction(hi) ** 2, Fraction(2))

    def test_outward_arithmetic_contains_exact_fraction_corners(self):
        a=Interval(Decimal('-2.3'),Decimal('1.7'))
        for b in (Interval(Decimal('2.1'),Decimal('3.1')),Interval(Decimal('-3.1'),Decimal('-2.1'))):
            for op in ('add','sub','mul','div'):
                actual={'add':lambda:a+b,'sub':lambda:a-b,'mul':lambda:a*b,'div':lambda:a/b}[op]()
                for x in (Fraction(a.lo),Fraction(a.hi)):
                    for y in (Fraction(b.lo),Fraction(b.hi)):
                        exact={'add':lambda:x+y,'sub':lambda:x-y,'mul':lambda:x*y,'div':lambda:x/y}[op]()
                        self.assertLessEqual(Fraction(actual.lo),exact)
                        self.assertGreaterEqual(Fraction(actual.hi),exact)
        with self.assertRaises(ValueError): a/Interval(Decimal('-1'),Decimal('1'))

    def test_binary64_is_the_exact_dyadic_value_and_normalization_contains_unit_vector(self):
        self.assertEqual(Fraction(exact_binary64(.1)),Fraction.from_float(.1))
        self.assertNotEqual(Fraction(exact_binary64(.1)),Fraction(1,10))
        vector=normalized_vertices([[3.,4.,0.]])[0]
        for component,want in zip(vector,(Fraction(3,5),Fraction(4,5),Fraction(0))):
            self.assertLessEqual(Fraction(component.lo),want)
            self.assertGreaterEqual(Fraction(component.hi),want)

    def test_face_singular_and_plane_bounds_contain_exact_orthogonal_corner_case(self):
        vertices=normalized_vertices([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        result=face_constants(*vertices)
        for key,squared in (('d',Fraction(1,3)),('sigma_min',Fraction(2)),('sigma_max',Fraction(2)),('c',Fraction(2,3)),('C',Fraction(6))):
            self.assertLessEqual(Fraction(result[key].lo)**2,squared)
            self.assertGreaterEqual(Fraction(result[key].hi)**2,squared)

    def test_determinant_quotient_encloses_a_small_singular_value(self):
        epsilon=Fraction(1,10**40)
        small,large=gram_singular_values(Interval.point(1),Interval.from_fraction(1-epsilon),Interval.point(1))
        self.assertLessEqual(Fraction(small.lo)**2,epsilon)
        self.assertGreaterEqual(Fraction(small.hi)**2,epsilon)
        self.assertGreater(small.lo,0)
        self.assertLessEqual(Fraction(large.lo)**2,2-epsilon)
        self.assertGreaterEqual(Fraction(large.hi)**2,2-epsilon)

    def test_alternating_cosine_bounds_contain_literal_rational_partials(self):
        lo,hi=one_minus_cos_enclosure(Decimal(1),terms=2)
        self.assertLessEqual(Fraction(lo),Fraction(11,24))
        self.assertGreaterEqual(Fraction(hi),Fraction(331,720))
        self.assertLess(Fraction(11,24)-Fraction(lo),Fraction(1,10**60))
        self.assertLess(Fraction(hi)-Fraction(331,720),Fraction(1,10**60))
        self.assertEqual(one_minus_cos_enclosure(Decimal(0)),(Decimal(0),Decimal(0)))

    def test_ambient_decimal_precision_does_not_shorten_exact_endpoints(self):
        value=Decimal('0.123456789012345678901234567890123456789')
        with localcontext() as context:
            context.prec=7
            negative=-Interval.point(value)
            self.assertEqual(negative.lo,value.copy_negate())
            root=Interval.point(Decimal(2)).sqrt()
        self.assertLessEqual(Fraction(root.lo)**2,2)
        self.assertGreaterEqual(Fraction(root.hi)**2,2)


def main():
    global PRECISION
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,action='append',help='export with base_vertices/base_faces; repeat for multiple complete bases')
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('base-constants-certified.json'))
    parser.add_argument('--precision',type=int,default=80,help='Decimal significant digits, at least 64')
    parser.add_argument('--test-only',action='store_true')
    args=parser.parse_args()
    if args.precision<64: parser.error('at least 64 digits required by the certificate self-tests')
    PRECISION=args.precision
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(CertificateTests)
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    if not tests.wasSuccessful(): raise SystemExit(1)
    if args.test_only: return
    inputs=args.input
    if inputs is None:
        inputs=[ROOT/'experiments/paper-study-v1/defect-results.json']
        optional=ROOT/'experiments/paper-study-v1/base-catalan-k1-reference.json'
        if optional.exists(): inputs.append(optional)
    certificates=[]
    for path in inputs:
        path=path.resolve(strict=True)
        content=path.read_bytes()
        document=json.loads(content)
        coordinates=document.get('base_vertices',[])
        binary_digest=hashlib.sha256()
        for row in coordinates:
            for component in row:
                exact_binary64(component)  # reject nonfinite/non-numeric input
                binary_digest.update(struct.pack('>d',float(component)))
        source=dict(path=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
                    sha256=hashlib.sha256(content).hexdigest(),schema=document.get('schema'),
                    binary64_vertices_big_endian_sha256=binary_digest.hexdigest())
        certificate=certify_document(document,source)
        certificates.append(certificate)
        print(json.dumps({key:certificate[key] for key in ('base_refinement','vertex_count','face_count','c_lower','C_upper','L_lower','U_upper')}))
    report=dict(schema='catalan-base-realization-interval-certificate-v1',
        theorem='global distortion theory note (not included in this repository), equations (1) and (6)',
        status='certified facewise distortion/area constants, conditional on the stated global realization/refinement hypotheses',
        global_homeomorphism_certified=False,
        assumptions=['the normalized radial affine face maps glue to a global homeomorphism onto the unit sphere',
                     'the exact embedded intrinsic equilateral refinement hypotheses of section 3.1 hold'],
        normalization_model='parse exported JSON coordinates as binary64, treat each stored dyadic value exactly, then normalize every vertex in exact real Euclidean arithmetic; all normalizations are interval-enclosed',
        formulas=dict(A='[v1-v0,(2*v2-v1-v0)/sqrt(3)]',d='abs(v0 dot ((v1-v0) cross (v2-v0)))/norm((v1-v0) cross (v2-v0))',
                      lambda_max='(g00+g11+sqrt((g00-g11)^2+4*g01^2))/2',lambda_min='det(Gram)/lambda_max',
                      c='min_faces d*sigma_min(A)',C='max_faces sigma_max(A)/d',L='F0*(1-cos(c/2))/4',U='(F0+4)*C^2/24'),
        arithmetic=dict(library='Python standard-library decimal and fractions only',precision_digits=PRECISION,
                        elementary_rounding='ROUND_FLOOR lower endpoints; ROUND_CEILING upper endpoints',
                        sqrt_rounding='correctly rounded Decimal.sqrt at ROUND_HALF_EVEN, widened by next_minus/next_plus in the same precision context',
                        cosine_bound='exact Fraction alternating series for 1-cos(x): S32 lower, S33 upper; checked 0<=x<=1; directed Decimal conversion',
                        endpoint_encoding='exact decimal strings; do not parse into binary64 when retaining the certificate'),
        self_tests=dict(passed=tests.testsRun,method='exact Fraction corner containment, squared-root containment, exact normalized rational vector, exact face and small singular-value cases, rational cosine partials, ambient precision independence'),
        generator=dict(path=Path(__file__).relative_to(ROOT).as_posix(),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=platform.python_version()),
        certificates=certificates)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Wrote '+str(args.output))


if __name__=='__main__': main()
