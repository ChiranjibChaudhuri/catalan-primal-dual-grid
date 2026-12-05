"""Host-only, immutable native support claims checked against loaded tables.

The native producer certifies actual grid topology/intersections. A JSON loader
can check identifiers, shapes, used inputs and numeric closure, but cannot prove
that arbitrary supplied polygons or neighbors are the producer's real geometry.
These flags describe geometry/topology coverage, never observation visibility.
"""
from dataclasses import dataclass
import math
import re

import numpy as np

SCHEMA = "catalan-stencil-support-v1"
GEOMETRIC_TOLERANCE = 2e-9
_BASE_FIELDS = {"schema", "scope", "complete", "rowComplete", "requiredInputIds",
                "outputIds", "haloIds", "inputDomainComplete", "outputDomainComplete"}
_GEOMETRIC_FIELDS = {"outputCoverageFractions", "inputCoverageFractions", "inputComplete", "coverageTolerance"}
_IDENTIFIER = re.compile(r"mbd1\.([0-9a-f]{64})\.(t|h|h4|h7|h13|hp)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool")
    return value


def _booleans(values, count, name):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"invalid {name} count")
    return tuple(_boolean(value, name) for value in values)


def _fractions(values, count, name):
    if not isinstance(values, list) or len(values) != count or any(
            type(value) not in (int, float) or value < 0
            or value > 1 + GEOMETRIC_TOLERANCE or not math.isfinite(value) for value in values):
        raise ValueError(f"invalid {name}")
    return tuple(float(value) for value in values)


def _ids(values, ranks, level, configuration, family=None):
    if not isinstance(values, list) or len(values) != len(ranks):
        raise ValueError("support ID count does not match ranks")
    result = []
    for text, rank in zip(values, ranks):
        match = _IDENTIFIER.fullmatch(text) if isinstance(text, str) else None
        if match is None:
            raise ValueError("invalid canonical native support ID")
        config, token, encoded_level, encoded_rank = match.groups()
        if family is None:
            family = token
        if (config != configuration or token != family or encoded_level != str(level)
                or encoded_rank != str(rank) or int(encoded_rank) >= 2**128):
            raise ValueError("foreign configuration, family, level or rank in support ID")
        result.append(text)
    return tuple(result), family


@dataclass(frozen=True, slots=True, init=False)
class SupportMetadata:
    scope: str
    complete: bool
    row_complete: tuple
    required_input_ids: tuple
    output_ids: tuple
    halo_ids: tuple
    input_domain_complete: bool
    output_domain_complete: bool
    family: str
    output_coverage_fractions: tuple | None
    input_coverage_fractions: tuple | None
    input_complete: tuple | None
    coverage_tolerance: float | None

    def __init__(self):
        raise TypeError("construct SupportMetadata through from_document")

    @property
    def schema(self):
        return SCHEMA

    @classmethod
    def from_document(cls, document, topology, *, scope=None):
        """Check a nested native ``support`` document against validated tables."""
        geometric = hasattr(topology, "overlap_areas")
        expected_scope = "geometric-relative-closure" if geometric else "topological-one-ring"
        if scope is not None and scope != expected_scope:
            raise ValueError("support scope does not match topology")
        fields = _BASE_FIELDS | (_GEOMETRIC_FIELDS if geometric else set())
        if (not isinstance(document, dict) or set(document) != fields
                or document.get("schema") != SCHEMA or document.get("scope") != expected_scope):
            raise ValueError("unsupported support schema, scope or fields")
        inputs, outputs = topology.input_ranks, topology.output_ranks
        if tuple(sorted(inputs)) != inputs or tuple(sorted(outputs)) != outputs:
            raise ValueError("support requires ascending global ranks")
        il = topology.input_level if hasattr(topology, "input_level") else topology.level
        ol = topology.output_level if hasattr(topology, "output_level") else topology.level
        required, family = _ids(document["requiredInputIds"], inputs, il, topology.configuration)
        output_ids, family = _ids(document["outputIds"], outputs, ol, topology.configuration, family)
        if not geometric and family == "t":
            raise ValueError("hex one-ring support requires a hex family")
        output_set = set(output_ids)
        halo = tuple(text for text in required if text not in output_set)
        if not isinstance(document["haloIds"], list) or tuple(document["haloIds"]) != halo:
            raise ValueError("halo IDs must be the exact required-input minus output IDs")
        complete = _boolean(document["complete"], "complete")
        rows = _booleans(document["rowComplete"], len(outputs), "row completeness")
        if complete != all(rows):
            raise ValueError("complete disagrees with per-row completeness")
        input_domain = _boolean(document["inputDomainComplete"], "input domain completeness")
        output_domain = _boolean(document["outputDomainComplete"], "output domain completeness")
        for is_complete, ranks in [(input_domain, inputs), (output_domain, outputs)]:
            if is_complete and any(rank != i for i, rank in enumerate(ranks)):
                raise ValueError("a complete native level must have contiguous ranks from zero")
        if il == ol and (output_domain and not input_domain or inputs == outputs and input_domain != output_domain):
            raise ValueError("inconsistent same-level domain completeness")
        # A closed whole-level hex grid is dual to a sphere triangulation (Euler: sum of
        # degrees == 6N - 12), so with degrees in {5, 6} it has exactly 12 pentagons.
        if (not geometric and input_domain and output_domain
                and int(np.sum(topology.degrees, dtype=np.int64)) != 6 * len(outputs) - 12):
            raise ValueError("a complete whole-level hex one-ring stencil must have exactly 12 pentagons")
        if hasattr(topology, "csr_indices"):
            used = set(int(index) for index in topology.csr_indices)
            if getattr(topology, "relation", None) == "neighbors":
                positions = {rank:i for i,rank in enumerate(inputs)}
                used.update(positions[rank] for rank in outputs)
        else:
            used = {int(index) for row, degree in zip(topology.indices, topology.degrees)
                    for index in row[:int(degree)+1]}
        if used != set(range(len(inputs))):
            raise ValueError("required input IDs include unused topology inputs")
        output_fractions = input_fractions = input_complete = tolerance = None
        if geometric:
            tolerance = document["coverageTolerance"]
            if type(tolerance) not in (int, float) or tolerance != GEOMETRIC_TOLERANCE:
                raise ValueError("unsupported support coverage tolerance")
            output_fractions = _fractions(document["outputCoverageFractions"],len(outputs),"output coverage")
            input_fractions = _fractions(document["inputCoverageFractions"],len(inputs),"input coverage")
            input_complete = _booleans(document["inputComplete"],len(inputs),"input completeness")
            actual_outputs = np.add.reduceat(topology.overlap_areas,topology.offsets[:-1]) / topology.output_areas
            actual_inputs = np.bincount(topology.csr_indices,weights=topology.overlap_areas,minlength=len(inputs)) / topology.input_areas
            if (np.any(np.abs(actual_outputs-output_fractions)>tolerance)
                    or np.any(np.abs(actual_inputs-input_fractions)>tolerance)):
                raise ValueError("support coverage fractions disagree with actual CSR intersection areas")
            if any(flag and abs(fraction-1)>tolerance for flag,fraction in zip(rows,actual_outputs)):
                raise ValueError("complete geometric row is not closed")
            expected_complete = tuple(bool(abs(fraction-1)<=tolerance) for fraction in actual_inputs)
            if input_complete != expected_complete:
                raise ValueError("input completeness disagrees with actual column closure")
            if output_domain and not all(input_complete):
                raise ValueError("a complete output level must cover every required input")
        result = object.__new__(cls)
        for name,value in dict(scope=expected_scope,complete=complete,row_complete=rows,
                required_input_ids=required,output_ids=output_ids,halo_ids=halo,
                input_domain_complete=input_domain,output_domain_complete=output_domain,family=family,
                output_coverage_fractions=output_fractions,input_coverage_fractions=input_fractions,
                input_complete=input_complete,coverage_tolerance=tolerance).items():
            object.__setattr__(result,name,value)
        return result

    def require_complete(self):
        if not self.complete or not all(self.row_complete):
            raise ValueError("complete topology/geometric output support is required")
        return self

    def to_document(self):
        """Return a detached JSON-compatible copy; metadata itself is immutable."""
        result = dict(schema=SCHEMA,scope=self.scope,complete=self.complete,rowComplete=list(self.row_complete),
                      requiredInputIds=list(self.required_input_ids),outputIds=list(self.output_ids),haloIds=list(self.halo_ids),
                      inputDomainComplete=self.input_domain_complete,outputDomainComplete=self.output_domain_complete)
        if self.coverage_tolerance is not None:
            result.update(outputCoverageFractions=list(self.output_coverage_fractions),
                          inputCoverageFractions=list(self.input_coverage_fractions),inputComplete=list(self.input_complete),
                          coverageTolerance=self.coverage_tolerance)
        return result
