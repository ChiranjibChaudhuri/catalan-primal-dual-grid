"""Host-only ordering of validated, complete geometric incidence rows."""
import numpy as np
from .geometric import GeometricTopology


class OrderedGeometry(GeometricTopology):
    """Physical cyclic roles with explicit cyclic or parent-rank execution.

    Geometry exporters supply central_inputs/cyclic_inputs. Explicit lists are
    useful for another DGGS or a parity fixture; CSR/rank order is never used as
    a substitute for a geometric cyclic order. Every positive overlap survives.
    """
    @classmethod
    def from_document(cls, document, **limits):
        # All inherited JSON/native/cache factories dispatch here. Construct a
        # plain validated geometry first so none can bypass the ordered invariant.
        execution=document.get("executionOrder","central-cyclic-v1") if isinstance(document,dict) else None
        if execution not in ("central-cyclic-v1","parent-rank-v1"):
            raise ValueError("unsupported ordered geometry execution order")
        return cls.from_geometric(GeometricTopology.from_document(document, **limits),
                                  parent_order="rank" if execution=="parent-rank-v1" else "cyclic")

    @classmethod
    def from_geometric(cls, topology, *, central_inputs=None, cyclic_inputs=None, parent_order="cyclic"):
        if not isinstance(topology, GeometricTopology):
            raise TypeError("validated GeometricTopology required")
        if parent_order not in ("cyclic","rank") or parent_order=="rank" and topology.relation!="parents":
            raise ValueError("parent rank execution requires the parent relation")
        if (central_inputs is None) != (cyclic_inputs is None):
            raise ValueError("provide both central and cyclic input orders")
        if central_inputs is None:
            central_inputs = getattr(topology, "central_inputs", None)
            cyclic_inputs = getattr(topology, "cyclic_inputs", None)
        has_roles=central_inputs is not None and cyclic_inputs is not None
        if not has_roles and parent_order=="cyclic":
            raise ValueError("geometric cyclic metadata or explicit input ordering required")
        if has_roles and (len(central_inputs) != topology.output_count or len(cyclic_inputs) != topology.output_count):
            raise ValueError("ordered relationship row count mismatch")
        centers, rings, rows, overlaps = [], [], [], []
        roles=zip(central_inputs,cyclic_inputs) if has_roles else [(None,())]*topology.output_count
        for i, (center, ring) in enumerate(roles):
            if center is not None and (type(center) is not int or not 0 <= center < topology.input_count):
                raise ValueError("invalid central input index")
            if topology.relation == "children" and center is None:
                raise ValueError("ordered children require an explicit central child")
            if not isinstance(ring, (list, tuple)) or any(type(j) is not int or not 0 <= j < topology.input_count for j in ring):
                raise ValueError("invalid cyclic input indices")
            physical = ([] if center is None else [center]) + list(ring)
            a, b = topology.offsets[i:i+2]
            source = topology.csr_indices[a:b]
            if has_roles and (len(physical) != len(source) or len(set(physical)) != len(physical) or set(physical) != set(source)):
                raise ValueError("ordered row must contain every geometric input exactly once")
            canonical=sorted((int(j) for j in source),key=lambda j:topology.input_ranks[j])
            if topology.parent_inputs is not None and tuple(canonical)!=topology.parent_inputs[i]:
                raise ValueError("canonical parent metadata differs from geometry")
            row=canonical if parent_order=="rank" else physical
            area = dict(zip(source, topology.overlap_areas[a:b]))
            rows.append(row); overlaps.extend(area[j] for j in row)
            centers.append(center); rings.append(tuple(ring))
        result = cls.__new__(cls)
        result.__dict__.update(topology.__dict__)
        result.central_inputs, result.cyclic_inputs = (tuple(centers), tuple(rings)) if has_roles else (None,None)
        result.cyclic_order = (getattr(topology, "cyclic_order",None) or "explicit-cyclic-inputs-v1") if has_roles else None
        result.execution_order = "parent-rank-v1" if parent_order=="rank" else "central-cyclic-v1"
        result.indices = np.zeros_like(topology.indices)
        result.csr_indices = np.asarray([j for row in rows for j in row], dtype=np.int32)
        result.overlap_areas = np.asarray(overlaps, dtype=np.float64)
        result.weights = np.zeros_like(topology.weights)
        result.reverse_indices = np.zeros_like(topology.reverse_indices)
        used = np.zeros(topology.input_count, dtype=np.int32)
        width = result.indices.shape[1]
        for i, row in enumerate(rows):
            result.indices[i, :len(row)] = row
            a, b = result.offsets[i:i+2]
            result.weights[i, :len(row)] = result.overlap_areas[a:b] / result.output_areas[i]
            for k, j in enumerate(row):
                result.reverse_indices[j, used[j]] = i*width+k
                used[j] += 1
        result.reverse_mask = np.arange(result.reverse_indices.shape[1])[None,:] < used[:,None]
        for array in (result.indices, result.csr_indices, result.overlap_areas, result.weights,
                      result.reverse_indices, result.reverse_mask):
            array.setflags(write=False)
        return result
