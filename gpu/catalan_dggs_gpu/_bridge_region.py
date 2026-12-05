"""Region covering methods of `CatalanNativeBridge` (`cover_polygon`, `trace_path`, `cover_cap`).

Do not import `catalan_dggs_gpu.interop` at module level: `interop` imports this
module to build the bridge class. Import its helpers inside methods instead.
"""
from __future__ import annotations

from typing import Any, Sequence

_MODES = {"center": 0, "intersects": 1, "within": 2}
_EDGES = {"great-circle": 0, "lonlat": 1}
_ORIENTATIONS = {"smaller": 0, "right-hand": 1}
_BUFFER_TOO_SMALL = -5


def _choice(table: dict[str, int], value: str, label: str) -> int:
    if not isinstance(value, str) or value not in table:
        raise ValueError(f"{label} must be one of {sorted(table)}, got {value!r}")
    return table[value]


class RegionBridgeMixin:
    """Region covering bridge methods: polygons with holes, paths and metric-radius disks to cells.

    Coordinates are `(n, 2)` WGS84 longitude–latitude arrays in degrees. Results
    are zone ranks of the aperture-4 Catalan grid (SliceDice, or SmoothCatalan
    with `smooth=True`) in the form of `lonlat_to_zones`: a `uint64` array, or
    `(ranks_lo, ranks_hi)` with `return_hi=True`. `cover_*` results are sorted
    by rank; `trace_path` follows the path. Region membership is the even–odd
    fill of all rings; see `catalan_dggs::native::region`.
    """

    def _bind_feature(self) -> None:
        import ctypes

        u8, size, i32 = ctypes.c_uint8, ctypes.c_size_t, ctypes.c_int32
        f64 = ctypes.c_double
        f64p, u64p = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64)
        sizep = ctypes.POINTER(ctypes.c_size_t)
        self._bind_optional(
            {
                "catalan_a4_cover_polygon": (
                    [u8, u8, size, sizep, f64p, f64p, u8, u8, u8, u64p, u64p, size, sizep],
                    i32,
                ),
                "catalan_a4_trace_path": (
                    [u8, u8, size, f64p, f64p, u8, u64p, u64p, size, sizep],
                    i32,
                ),
                "catalan_a4_cover_cap": (
                    [u8, u8, f64, f64, f64, u8, u64p, u64p, size, sizep],
                    i32,
                ),
            }
        )

    def _region_call(self, name: str, call: Any, return_hi: bool) -> Any:
        """Size the output with a first call, then fill it with a second."""
        import ctypes

        import numpy as np

        u64p = ctypes.POINTER(ctypes.c_uint64)
        size = ctypes.c_size_t(0)
        rc = int(call(u64p(), u64p(), 0, ctypes.byref(size)))
        if rc != _BUFFER_TOO_SMALL:
            self._check_status(rc, name)
        n = size.value
        lo = np.empty(max(n, 1), dtype=np.uint64)
        hi = np.empty(max(n, 1), dtype=np.uint64)
        rc = int(
            call(
                lo.ctypes.data_as(u64p),
                hi.ctypes.data_as(u64p),
                n,
                ctypes.byref(size),
            )
        )
        self._check_status(rc, name)
        lo, hi = lo[:n].copy(), hi[:n].copy()
        if return_hi:
            return lo, hi
        if n > 0 and bool(np.any(hi != 0)):
            raise OverflowError("ranks exceed u64; pass return_hi=True for full u128 ranks")
        return lo

    @staticmethod
    def _lonlat(points: Any, label: str) -> Any:
        from .interop import _to_float64_array

        arr = _to_float64_array(points, ndim=2, label=label)
        if arr.shape[1] != 2:
            raise ValueError(f"{label} must have shape (N, 2), got {arr.shape}")
        return arr

    def cover_polygon(
        self,
        exterior: Any,
        level: int,
        *,
        holes: Sequence[Any] = (),
        mode: str = "center",
        edges: str = "great-circle",
        orientation: str = "smaller",
        smooth: bool = False,
        return_hi: bool = False,
    ) -> Any:
        """Cells of a polygon given as `(n, 2)` longitude–latitude rings (exterior, then holes).

        `mode` is `center`, `intersects` or `within`; `edges` is `great-circle` or
        `lonlat`; `orientation` is `smaller` (smaller side of each ring) or
        `right-hand` (RFC 7946: region on the left of every ring).
        """
        import ctypes

        import numpy as np

        from .interop import _check_int

        fn = self._require_symbol("catalan_a4_cover_polygon")
        lvl = _check_int(level, 0, 29, "level")
        codes = (
            _choice(_MODES, mode, "mode"),
            _choice(_EDGES, edges, "edges"),
            _choice(_ORIENTATIONS, orientation, "orientation"),
        )
        rings = [self._lonlat(exterior, "exterior")]
        rings += [self._lonlat(h, f"holes[{i}]") for i, h in enumerate(holes)]
        sizes = np.array([r.shape[0] for r in rings], dtype=np.uintp)
        flat = np.ascontiguousarray(np.concatenate(rings, axis=0))
        lon = np.ascontiguousarray(flat[:, 0])
        lat = np.ascontiguousarray(flat[:, 1])
        f64p = ctypes.POINTER(ctypes.c_double)
        sizep = ctypes.POINTER(ctypes.c_size_t)

        def call(lo: Any, hi: Any, cap: int, out_len: Any) -> int:
            return fn(
                lvl,
                1 if smooth else 0,
                len(rings),
                sizes.ctypes.data_as(sizep),
                lon.ctypes.data_as(f64p),
                lat.ctypes.data_as(f64p),
                *codes,
                lo,
                hi,
                cap,
                out_len,
            )

        return self._region_call("catalan_a4_cover_polygon", call, return_hi)

    def trace_path(
        self,
        points: Any,
        level: int,
        *,
        edges: str = "great-circle",
        smooth: bool = False,
        return_hi: bool = False,
    ) -> Any:
        """Cells along the path through `(n, 2)` longitude–latitude points, in path order."""
        import ctypes

        import numpy as np

        from .interop import _check_int

        fn = self._require_symbol("catalan_a4_trace_path")
        lvl = _check_int(level, 0, 29, "level")
        code = _choice(_EDGES, edges, "edges")
        arr = self._lonlat(points, "points")
        if arr.shape[0] == 0:
            raise ValueError("points must hold at least one point")
        lon = np.ascontiguousarray(arr[:, 0])
        lat = np.ascontiguousarray(arr[:, 1])
        f64p = ctypes.POINTER(ctypes.c_double)

        def call(lo: Any, hi: Any, cap: int, out_len: Any) -> int:
            return fn(
                lvl,
                1 if smooth else 0,
                arr.shape[0],
                lon.ctypes.data_as(f64p),
                lat.ctypes.data_as(f64p),
                code,
                lo,
                hi,
                cap,
                out_len,
            )

        return self._region_call("catalan_a4_trace_path", call, return_hi)

    def cover_cap(
        self,
        lon_deg: float,
        lat_deg: float,
        radius_m: float,
        level: int,
        *,
        mode: str = "center",
        smooth: bool = False,
        return_hi: bool = False,
    ) -> Any:
        """Cells of the disk of geodesic radius `radius_m` (authalic sphere) around a point."""
        from .interop import _check_int

        fn = self._require_symbol("catalan_a4_cover_cap")
        lvl = _check_int(level, 0, 29, "level")
        code = _choice(_MODES, mode, "mode")
        values = []
        for label, value in (("lon_deg", lon_deg), ("lat_deg", lat_deg), ("radius_m", radius_m)):
            if isinstance(value, (bool, str, bytes)):
                raise ValueError(f"{label} must be a number")
            values.append(float(value))

        def call(lo: Any, hi: Any, cap: int, out_len: Any) -> int:
            return fn(lvl, 1 if smooth else 0, *values, code, lo, hi, cap, out_len)

        return self._region_call("catalan_a4_cover_cap", call, return_hi)
