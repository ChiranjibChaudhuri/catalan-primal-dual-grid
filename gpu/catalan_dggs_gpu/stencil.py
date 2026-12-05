"""Checked native stencil loading and portable caching."""
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from ._npz import read_safe_npz
from .support import SupportMetadata

SCHEMA = "catalan-hex-stencil-v1"
LAYOUT = "center-plus-native-neighbor-slots-v1"


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid {name}")
    return value


def _ranks(values, maximum, name):
    if not isinstance(values, list) or not 1 <= len(values) <= maximum:
        raise ValueError(f"invalid or over-budget {name}")
    result = []
    for value in values:
        if not isinstance(value, str) or not 1 <= len(value) <= 39 or not value.isascii() or not value.isdecimal():
            raise ValueError(f"invalid {name} decimal rank")
        rank = int(value)
        if str(rank) != value or rank >= 2**128:
            raise ValueError(f"noncanonical or out-of-domain {name} rank")
        result.append(rank)
    if len(set(result)) != len(result):
        raise ValueError(f"duplicate {name}")
    return tuple(result)


class Stencil:
    """Validated host topology. Factories accept native JSON or a pickle-free NPZ."""
    __slots__ = ("configuration", "level", "input_ranks", "output_ranks", "indices", "degrees", "reverse_indices", "reverse_mask", "support")

    def __init__(self):
        raise TypeError("construct a Stencil through from_document/from_json/from_native/load")

    @property
    def input_count(self):
        return len(self.input_ranks)

    @property
    def output_count(self):
        return len(self.output_ranks)

    @property
    def mask(self):
        result = np.arange(7)[None, :] <= self.degrees[:, None]
        result.setflags(write=False)
        return result

    @classmethod
    def from_document(cls, document, *, max_input_cells=1_000_000, max_output_cells=1_000_000, max_samples=7_000_000):
        max_input_cells = _integer(max_input_cells, 1, 2**31-1, "input cap")
        max_output_cells = _integer(max_output_cells, 1, 2**31-1, "output cap")
        max_samples = _integer(max_samples, 1, 2**63-1, "sample cap")
        if not isinstance(document, dict) or document.get("schema") != SCHEMA or document.get("layout") != LAYOUT:
            raise ValueError("unsupported stencil schema/layout")
        configuration = document.get("configuration")
        if not isinstance(configuration, str) or re.fullmatch(r"[0-9a-f]{64}", configuration) is None:
            raise ValueError("invalid grid configuration")
        level = _integer(document.get("level"), 0, 30, "level")
        inputs = _ranks(document.get("inputRanks"), max_input_cells, "input ranks")
        outputs = _ranks(document.get("outputRanks"), max_output_cells, "output ranks")
        n = len(outputs)
        if 7*n > max_samples or 7*n > 2**31-1:
            raise ValueError("stencil exceeds sample cap")
        rows, degrees = document.get("indices"), document.get("degrees")
        if not isinstance(rows, list) or len(rows) != n or not isinstance(degrees, list) or len(degrees) != n:
            raise ValueError("stencil row/degree count mismatch")
        positions = {rank: i for i,rank in enumerate(inputs)}
        active = []
        output_rows = {}
        for i,(rank,row,degree) in enumerate(zip(outputs, rows, degrees)):
            _integer(degree, 5, 6, "degree")
            if not isinstance(row, list) or len(row) != 7:
                raise ValueError("stencil rows must have seven slots")
            for index in row:
                _integer(index, 0, len(inputs)-1, "local index")
            if positions.get(rank) != row[0] or len(set(row[:degree+1])) != degree+1:
                raise ValueError("invalid center or repeated active neighbor")
            output_rows[row[0]] = i
            active.append(set(row[1:degree+1]))
        for i,row in enumerate(rows):
            for neighbor in active[i]:
                if neighbor in output_rows and row[0] not in active[output_rows[neighbor]]:
                    raise ValueError("nonreciprocal stencil adjacency")
        reverse = np.zeros((len(inputs),7),dtype=np.int32)
        fan_in = np.zeros(len(inputs),dtype=np.uint8)
        for i,(row,degree) in enumerate(zip(rows,degrees)):
            for slot,source in enumerate(row[:degree+1]):
                count = int(fan_in[source])
                bound = degrees[output_rows[source]]+1 if source in output_rows else 6
                if count >= bound:
                    raise ValueError("input fan-in is incompatible with a hexagonal stencil")
                reverse[source,count] = i*7+slot
                fan_in[source] += 1
        result = cls.__new__(cls)
        result.configuration, result.level = configuration, level
        result.input_ranks, result.output_ranks = inputs, outputs
        result.indices = np.array(rows, dtype=np.int32)
        result.degrees = np.array(degrees, dtype=np.uint8)
        result.indices.setflags(write=False)
        result.degrees.setflags(write=False)
        result.reverse_indices = reverse
        result.reverse_mask = np.arange(7)[None,:] < fan_in[:,None]
        result.reverse_indices.setflags(write=False)
        result.reverse_mask.setflags(write=False)
        result.support = None if document.get("support") is None else SupportMetadata.from_document(document["support"],result)
        return result

    def require_complete_support(self):
        if self.support is None:
            raise ValueError("legacy stencil has unknown topology support")
        return self.support.require_complete()

    @classmethod
    def from_json(cls, path, **limits):
        with Path(path).open(encoding="utf-8") as source:
            return cls.from_document(json.load(source), **limits)

    @classmethod
    def from_native(cls, executable, level, *, grid_args=("--family", "hex"), zones=None, **limits):
        _integer(level, 0, 30, "level")
        command = [str(Path(executable).resolve(strict=True))] + list(grid_args) + ["stencil", str(level)]
        with tempfile.TemporaryDirectory(prefix="catalan-stencil-") as folder:
            if zones is not None:
                selection = Path(folder) / "zones.json"
                selection.write_text(json.dumps(list(zones)), encoding="utf-8")
                command += ["--zones", str(selection)]
            result = subprocess.run(command, capture_output=True, timeout=120)
            if result.returncode:
                raise ValueError(f"native stencil failed: {result.stderr.decode('utf-8', errors='replace').strip()}")
            return cls.from_document(json.loads(result.stdout), **limits)

    def save(self, path):
        with Path(path).open("wb") as destination:
            np.savez_compressed(destination, schema=np.array(SCHEMA), layout=np.array(LAYOUT),
                configuration=np.array(self.configuration), level=np.array(self.level, dtype=np.int64),
                input_ranks=np.array([str(x) for x in self.input_ranks]),
                output_ranks=np.array([str(x) for x in self.output_ranks]),
                indices=self.indices, degrees=self.degrees,
                support=np.array(json.dumps(None if self.support is None else self.support.to_document())))

    @classmethod
    def load(cls, path, **limits):
        max_in = _integer(limits.get("max_input_cells", 1_000_000), 1, 2**31 - 1, "input cap")
        max_out = _integer(limits.get("max_output_cells", 1_000_000), 1, 2**31 - 1, "output cap")
        max_samples = _integer(limits.get("max_samples", 7_000_000), 1, 2**63 - 1, "sample cap")
        max_meta = min(2**31 - 1, max(4_194_304, 1536 * (max_in + max_out)))
        expected = {
            "schema.npy", "layout.npy", "configuration.npy", "level.npy",
            "input_ranks.npy", "output_ranks.npy", "indices.npy", "degrees.npy",
        }
        specs = {
            "schema": {"shape": (), "kinds": "U", "max_itemsize": 4096, "max_bytes": 4096},
            "layout": {"shape": (), "kinds": "U", "max_itemsize": 4096, "max_bytes": 4096},
            "configuration": {"shape": (), "kinds": "U", "max_itemsize": 4096, "max_bytes": 4096},
            "level": {"shape": (), "kinds": "iu", "itemsize": (1, 2, 4, 8), "max_bytes": 4096},
            "input_ranks": {
                "ndim": 1,
                "shape_check": lambda s: 1 <= s[0] <= max_in,
                "kinds": "U",
                "max_itemsize": 256,
                "max_bytes": max_in * 256 + 65_536,
            },
            "output_ranks": {
                "ndim": 1,
                "shape_check": lambda s: 1 <= s[0] <= max_out and 7 * s[0] <= max_samples,
                "kinds": "U",
                "max_itemsize": 256,
                "max_bytes": max_out * 256 + 65_536,
            },
            "indices": {
                "ndim": 2,
                "shape_check": lambda s: 1 <= s[0] <= max_out and s[1] == 7 and 7 * s[0] <= max_samples,
                "kinds": "iu",
                "itemsize": (1, 2, 4, 8),
                "max_bytes": min(max_out * 7, max_samples) * 8 + 65_536,
            },
            "degrees": {
                "ndim": 1,
                "shape_check": lambda s: 1 <= s[0] <= max_out,
                "kinds": "iu",
                "itemsize": (1, 2, 4, 8),
                "max_bytes": max_out * 8 + 65_536,
            },
            "support": {"shape": (), "kinds": "U", "max_itemsize": max_meta, "max_bytes": max_meta},
        }
        z = read_safe_npz(
            path,
            expected_members=expected,
            optional_members={"support.npy"},
            array_specs=specs,
            max_metadata_bytes=max_meta,
        )
        document = {
            "schema": z["schema"].item(),
            "layout": z["layout"].item(),
            "configuration": z["configuration"].item(),
            "level": z["level"].item(),
            "inputRanks": z["input_ranks"].tolist(),
            "outputRanks": z["output_ranks"].tolist(),
            "indices": z["indices"].tolist(),
            "degrees": z["degrees"].tolist(),
        }
        if "support" in z:
            try:
                document["support"] = json.loads(z["support"].item())
            except (ValueError, TypeError) as exc:
                raise ValueError("invalid cached stencil support JSON") from exc
        return cls.from_document(document, **limits)
