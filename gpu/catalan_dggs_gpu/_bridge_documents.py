"""JSON document methods of `CatalanNativeBridge` (DEC complex, AMR mesh, swath cover).

Do not import `catalan_dggs_gpu.interop` at module level: `interop` imports this
module to build the bridge class. Import its helpers inside methods instead.
"""
from __future__ import annotations

from typing import Any, Sequence

_GEOMETRIES = {"slice-dice": 0, "smooth-catalan": 1}
_REGIMES = {"hyperbolic-2d": 0, "diffusive-2d": 1, "hyperbolic-3d": 2, "diffusive-3d": 3}
_CURVES = {"morton": 0, "hilbert": 1}
_BUFFER_TOO_SMALL = -5


def _choice(value: Any, table: dict[str, int], label: str) -> int:
    if not isinstance(value, str) or value not in table:
        raise ValueError(f"{label} must be one of {sorted(table)}, got {value!r}")
    return table[value]


class DocumentsBridgeMixin:
    """JSON document bridge methods.

    `CatalanNativeBridge` inherits this class and calls `_bind_feature(self)` once
    per instance, after binding its own symbols. A feature declares its C
    signatures there through `self._bind_optional`, which skips symbols the
    loaded library does not export, so an older library still loads. Methods
    then fetch a symbol with `self._require_symbol(name)` (raises when absent)
    and check its status with `self._check_status(rc, name)`.

    The document methods return the same documents as the `mbd` commands
    `dec-complex`, `amr-mesh` and `swath`, parsed into dictionaries that
    `DecComplex.from_document` and `AmrFiniteVolumeTopology.from_document`
    accept. They support the default Catalan aperture-4 grid with
    `geometry="slice-dice"` (default) or `"smooth-catalan"`.
    """

    def _bind_feature(self) -> None:
        import ctypes

        u8, i8, i32 = ctypes.c_uint8, ctypes.c_int8, ctypes.c_int32
        size, f64 = ctypes.c_size_t, ctypes.c_double
        u8_p, f64_p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double)
        size_p = ctypes.POINTER(ctypes.c_size_t)
        self._bind_optional(
            {
                "catalan_dec_complex_json": ([u8, u8, u8_p, size, size_p], i32),
                "catalan_amr_mesh_json": (
                    [u8, u8, u8, size, f64_p, f64_p, f64_p, u8_p, u8_p, size, size_p],
                    i32,
                ),
                "catalan_swath_cover_json": (
                    [u8, u8, u8, u8, i8, u8] + [f64] * 10 + [size, size, u8_p, size, size_p],
                    i32,
                ),
                "catalan_remapper_create_geodetic_latlon_to_a4": (
                    [size, size, u8, ctypes.POINTER(ctypes.c_void_p)],
                    i32,
                ),
            }
        )

    def _json_document(self, name: str, *args: Any) -> dict:
        """Size, fill and parse a document export called with `args` before its output triple."""
        import ctypes
        import json

        fn = self._require_symbol(name)
        size = ctypes.c_size_t(0)
        rc = int(fn(*args, None, 0, ctypes.byref(size)))
        if rc != _BUFFER_TOO_SMALL:
            self._check_status(rc, name)
        buf = (ctypes.c_uint8 * max(size.value, 1))()
        rc = int(fn(*args, buf, size.value, ctypes.byref(size)))
        self._check_status(rc, name)
        return json.loads(bytes(buf[: size.value]).decode("utf-8"))

    def dec_complex_document(self, level: int, *, geometry: str = "slice-dice") -> dict:
        """`catalan-dec-complex-v1` document of `level` (at most level 6)."""
        from .interop import _check_int

        lvl = _check_int(level, 0, 6, "level")
        geo = _choice(geometry, _GEOMETRIES, "geometry")
        return self._json_document("catalan_dec_complex_json", geo, lvl)

    def amr_mesh_document(
        self,
        coarse_level: int,
        fine_level: int,
        caps: Sequence[Sequence[float]] = (),
        *,
        geometry: str = "slice-dice",
    ) -> dict:
        """`catalan-amr-finite-volume-v1` document refined inside `caps`.

        Each cap is `(lat_deg, lon_deg, radius_m)` or `(lat_deg, lon_deg, radius_m, level)`
        (geodetic latitude; `level` defaults to `fine_level`).
        """
        import ctypes
        import math

        from .interop import _check_int

        coarse = _check_int(coarse_level, 0, 12, "coarse_level")
        fine = _check_int(fine_level, 0, 12, "fine_level")
        geo = _choice(geometry, _GEOMETRIES, "geometry")
        caps = list(caps)
        if len(caps) > 1024:
            raise ValueError("at most 1024 caps")
        lat, lon, radius, levels = [], [], [], []
        for cap in caps:
            if len(cap) not in (3, 4):
                raise ValueError("each cap is (lat_deg, lon_deg, radius_m[, level])")
            values = [float(v) for v in cap[:3]]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("cap coordinates and radius must be finite")
            lat.append(values[0])
            lon.append(values[1])
            radius.append(values[2])
            levels.append(_check_int(cap[3], 0, 12, "cap level") if len(cap) == 4 else fine)
        n = len(caps)
        f64_arr = ctypes.c_double * max(n, 1)
        u8_arr = ctypes.c_uint8 * max(n, 1)
        return self._json_document(
            "catalan_amr_mesh_json",
            geo,
            coarse,
            fine,
            n,
            f64_arr(*lat),
            f64_arr(*lon),
            f64_arr(*radius),
            u8_arr(*levels),
        )

    def swath_cover_document(
        self,
        *,
        semi_major_axis_m: float,
        inclination_deg: float,
        half_swath_deg: float,
        t_end_s: float,
        level: int = 5,
        eccentricity: float = 0.0,
        raan_deg: float = 0.0,
        arg_perigee_deg: float = 0.0,
        mean_anomaly_deg: float = 0.0,
        epoch_s: float = 0.0,
        t_start_s: float = 0.0,
        regime: str = "hyperbolic-2d",
        curve: str = "hilbert",
        gamma: int = 13,
        z_onset: int = 0,
        max_cells_per_step: int = 4096,
        max_intervals: int = 65536,
        geometry: str = "slice-dice",
    ) -> dict:
        """`catalan-swath-cover-v1` document: space-time key intervals swept by a nadir swath.

        Keys are `0x`-prefixed 32-digit hex strings in `[start, end]` pairs. Earth
        rotation is measured from `t = 0` for every orbit, whatever its `epoch_s`.
        """
        import math

        from .interop import _check_int

        floats = [
            float(v)
            for v in (
                semi_major_axis_m, eccentricity, inclination_deg, raan_deg, arg_perigee_deg,
                mean_anomaly_deg, epoch_s, half_swath_deg, t_start_s, t_end_s,
            )
        ]
        if not all(math.isfinite(v) for v in floats):
            raise ValueError("orbital elements and times must be finite")
        return self._json_document(
            "catalan_swath_cover_json",
            _choice(geometry, _GEOMETRIES, "geometry"),
            _check_int(level, 0, 30, "level"),
            _choice(regime, _REGIMES, "regime"),
            _choice(curve, _CURVES, "curve"),
            _check_int(gamma, -16, 15, "gamma"),
            _check_int(z_onset, 0, 15, "z_onset"),
            *floats,
            _check_int(max_cells_per_step, 1, 1_000_000, "max_cells_per_step"),
            _check_int(max_intervals, 1, 2_000_000, "max_intervals"),
        )

    def cached_geodetic_latlon_remapper(self, n_lon: int, n_lat: int, target_level: int):
        """Reusable `regular_lon_lat_geodetic -> Catalan A4` conservative remapper.

        Rows are equal steps of **geodetic** latitude (Rust
        `SphericalCellMesh::regular_lon_lat_geodetic`), so a field on a regular
        geodetic grid (for example ERA5) lands where `lonlat_to_zones` puts the
        same latitudes. Otherwise identical to `cached_latlon_remapper`: same limits,
        cell order and the same `CachedLatLonRemapper` wrapper.
        """
        import ctypes

        from .interop import CachedLatLonRemapper, _check_int

        name = "catalan_remapper_create_geodetic_latlon_to_a4"
        create_fn = self._require_symbol(name)
        for needed in ("catalan_remapper_apply", "catalan_remapper_apply_adjoint", "catalan_remapper_destroy"):
            self._require_symbol(needed)
        lon_i = _check_int(n_lon, 3, 2_000_000, "n_lon")
        lat_i = _check_int(n_lat, 2, 2_000_000, "n_lat")
        if lon_i * lat_i > 2_000_000:
            raise ValueError(
                f"source grid size {lon_i * lat_i} exceeds maximum supported 2,000,000 cells"
            )
        lvl = _check_int(target_level, 0, 8, "target_level")
        handle = ctypes.c_void_p()
        rc = int(create_fn(lon_i, lat_i, lvl, ctypes.byref(handle)))
        self._check_status(rc, name)
        if not handle.value:
            raise RuntimeError(f"{name} returned a null handle")
        return CachedLatLonRemapper(self, lon_i, lat_i, lvl, handle)
