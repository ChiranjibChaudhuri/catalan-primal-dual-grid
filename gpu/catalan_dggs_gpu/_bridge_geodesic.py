"""WGS84 geodesic methods of `CatalanNativeBridge` (`wgs84_inverse`, `wgs84_direct`).

Do not import `catalan_dggs_gpu.interop` at module level: `interop` imports this
module to build the bridge class. Import its helpers inside methods instead.
"""
from __future__ import annotations

from typing import Any


class GeodesicBridgeMixin:
    """WGS84 geodesic bridge methods; see `_bridge_documents.DocumentsBridgeMixin` for the pattern.

    Declare the C signatures in `_bind_feature(self)`, which `CatalanNativeBridge`
    calls once per instance after binding its own symbols. Bind only through
    `self._bind_optional({...})`, so a library without these exports still loads
    and `self.has_symbol(name)` reports what is available.

    Both methods take scalars or arrays, broadcast them with NumPy rules and
    return a tuple of three float64 arrays of the broadcast shape. Angles are
    degrees (azimuths clockwise from north, in (-180, 180]); distances metres.
    Invalid input (latitude outside [-90, 90], non-finite values) raises
    `ValueError`.
    """

    def _bind_feature(self) -> None:
        import ctypes

        f64_p = ctypes.POINTER(ctypes.c_double)
        signature = ([ctypes.c_size_t] + [f64_p] * 7, ctypes.c_int32)
        self._bind_optional(
            {
                "catalan_wgs84_inverse_batch": signature,
                "catalan_wgs84_direct_batch": signature,
            }
        )

    def wgs84_inverse(self, lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> tuple[Any, Any, Any]:
        """Shortest WGS84 geodesic: `(distance_m, azimuth1_deg, azimuth2_deg)`."""
        return self._wgs84_batch("catalan_wgs84_inverse_batch", (lat1, lon1, lat2, lon2))

    def wgs84_direct(
        self, lat1: Any, lon1: Any, azimuth1_deg: Any, distance_m: Any
    ) -> tuple[Any, Any, Any]:
        """End of a WGS84 geodesic: `(lat2_deg, lon2_deg, azimuth2_deg)`.

        A negative distance travels backwards along the geodesic.
        """
        return self._wgs84_batch(
            "catalan_wgs84_direct_batch", (lat1, lon1, azimuth1_deg, distance_m)
        )

    def _wgs84_batch(self, name: str, args: tuple[Any, Any, Any, Any]) -> tuple[Any, Any, Any]:
        import ctypes

        import numpy as np

        fn = self._require_symbol(name)
        arrays = []
        for value in args:
            array = np.asarray(value)
            if array.dtype.kind not in "biuf":
                raise ValueError(f"{name}: inputs must be real numbers, got dtype {array.dtype}")
            arrays.append(array.astype(np.float64, copy=False))
        try:
            shape = np.broadcast_shapes(*(a.shape for a in arrays))
        except ValueError as exc:
            raise ValueError(f"{name}: inputs do not broadcast: {exc}") from None
        flat = [np.ascontiguousarray(np.broadcast_to(a, shape)).reshape(-1) for a in arrays]
        n = flat[0].size
        outs = [np.empty(n, dtype=np.float64) for _ in range(3)]
        if n:
            f64_p = ctypes.POINTER(ctypes.c_double)
            rc = fn(n, *(a.ctypes.data_as(f64_p) for a in flat), *(o.ctypes.data_as(f64_p) for o in outs))
            self._check_status(rc, name)
        return tuple(o.reshape(shape) for o in outs)
