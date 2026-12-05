"""Host-only zero-subprocess C-ABI FFI bridge and xdggs / DuckDB / GeoParquet interop.

This module strictly imports only the Python standard library and NumPy
(zero `torch`, `tinygrad`, or `scipy` imports). It exposes:

- `CatalanNativeBridge`: `ctypes` wrapper around `catalan_dggs_ffi.{dll,so,dylib}`
  for bulk zero-copy NumPy point-to-zone lookups, center/area evaluation,
  128-bit `catalan-st-v1` spatiotemporal key encoding, and exact conservative
  remapping from regular latitude-longitude grids (rows equal in authalic
  latitude) to Catalan A4.
- `CatalanGridInfo`: `xdggs`-compatible grid metadata and coordinate adapter
  (`name="catalan-a4"`, `aperture=4`, `to_dict()` / `from_dict()`).
- `DuckDBParquetSpacetimeHelper`: big-endian 128-bit key serialization,
  range coalescing, injection-safe DuckDB SQL range predicates, and
  GeoParquet 2.0 / sorted Parquet row-group pruning helpers.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

import numpy as np

from ._bridge_documents import DocumentsBridgeMixin
from ._bridge_geodesic import GeodesicBridgeMixin
from ._bridge_region import RegionBridgeMixin
from ._bridge_threads import ThreadsBridgeMixin

WGS84_AUTHALIC_RADIUS_M: float = 6_371_007.180_918_474
_WGS84_E2: float = 0.0066943799901413165
U128_MAX: int = (1 << 128) - 1
REMAP_SCHEMA: str = "catalan-cross-dggs-remap-v1"
# ABI 2 adds optional exports only; the bridge binds them when present, so a
# version-1 library still serves every method that predates them.
_SUPPORTED_ABI_VERSIONS: tuple[int, ...] = (1, 2)
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VALID_GEOMETRIES = (
    "slice-dice-primal-v1",
    "slice-dice",
    "smooth-catalan",
    "smooth-catalan-v1",
)
_SMOOTH_GEOMETRIES = ("smooth-catalan", "smooth-catalan-v1")

_FFI_STATUS_MESSAGES = {
    -1: "null pointer passed to catalan_dggs_ffi",
    -2: "invalid argument passed to catalan_dggs_ffi",
    -3: "native catalan-dggs grid/remapper error",
    -4: "unexpected panic caught inside catalan_dggs_ffi",
    -5: "output buffer too small for catalan_dggs_ffi",
}

_DEFAULT_BRIDGE: CatalanNativeBridge | None = None
_DEFAULT_BRIDGE_LOCK = threading.Lock()


class DecodedSpacetimeKeys(NamedTuple):
    """Decoded batch of 128-bit `catalan-st-v1` spatiotemporal keys."""

    levels: np.ndarray
    ranks_lo: np.ndarray
    ranks_hi: np.ndarray
    t_steps: np.ndarray
    z_layers: np.ndarray


def _check_int(value: Any, min_val: int, max_val: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if ival < min_val or ival > max_val:
        raise ValueError(f"{label} ({ival}) out of range [{min_val}, {max_val}]")
    return ival


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _platform_library_name() -> str:
    if os.name == "nt":
        return "catalan_dggs_ffi.dll"
    if sys.platform == "darwin":
        return "libcatalan_dggs_ffi.dylib"
    return "libcatalan_dggs_ffi.so"


def find_native_ffi_library(lib_path: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled `catalan_dggs_ffi` shared library across OSes."""
    if lib_path is not None:
        candidate = Path(lib_path)
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(
            f"Specified catalan_dggs_ffi library does not exist: {candidate}"
        )

    env_path = os.environ.get("CATALAN_DGGS_FFI_LIB")
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(
            f"CATALAN_DGGS_FFI_LIB points to a missing file: {candidate}"
        )

    lib_name = _platform_library_name()
    root = _repo_root()
    search_dirs = (
        root / "crates" / "catalan-dggs-ffi" / "target" / "release",
        root / "crates" / "catalan-dggs-ffi" / "target" / "debug",
        root / "target" / "release",
        root / "target" / "debug",
    )
    for directory in search_dirs:
        candidate = directory / lib_name
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(d / lib_name) for d in search_dirs)
    raise FileNotFoundError(
        f"Compiled native FFI library '{lib_name}' not found (searched: {searched}). "
        "Build it with: cargo build --release --manifest-path crates/catalan-dggs-ffi/Cargo.toml"
    )


def _to_uint_1d(raw: Any, dtype: np.dtype[Any], label: str) -> np.ndarray:
    """Convert a 1D non-negative integer sequence/array (including empty Python lists) to `dtype`."""
    if isinstance(raw, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{label} must be a 1D integer array, got {type(raw).__name__}")
    if isinstance(raw, (list, tuple)) and len(raw) == 0:
        return np.empty(0, dtype=dtype)
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be a 1D array, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{label} must have integer dtype, got {arr.dtype}")
    if arr.size > 0 and np.issubdtype(arr.dtype, np.signedinteger) and int(arr.min()) < 0:
        raise ValueError(f"{label} must be non-negative")
    if arr.size > 0 and dtype == np.uint32 and int(arr.max()) > 0xFFFF_FFFF:
        raise ValueError(f"{label} exceeds uint32 capacity")
    return np.require(arr, dtype=dtype, requirements=("C", "A"))


def _reject_bool_or_str(raw: Any, label: str) -> None:
    if isinstance(raw, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{label} must contain numeric values")
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, (bool, np.bool_, str, bytes)):
                raise ValueError(f"{label} must contain numeric values")
            if isinstance(item, (list, tuple)):
                _reject_bool_or_str(item, label)


def _to_float64_array(raw: Any, *, ndim: int | tuple[int, ...], label: str) -> np.ndarray:
    """Strictly convert numeric array/sequence to C-contiguous aligned float64, rejecting bools/strings."""
    ndims = (ndim,) if isinstance(ndim, int) else ndim
    if isinstance(raw, np.ndarray):
        arr = raw
    else:
        _reject_bool_or_str(raw, label)
        if isinstance(raw, (list, tuple)) and len(raw) == 0 and 1 in ndims:
            return np.empty(0, dtype=np.float64)
        arr = np.asarray(raw)
    if arr.dtype == np.bool_ or arr.dtype.kind not in "fiu":
        raise ValueError(f"{label} must have numeric dtype, got {arr.dtype}")
    if arr.ndim not in ndims:
        raise ValueError(f"{label} has unsupported ndim {arr.ndim} (expected {ndims})")
    try:
        out = np.require(arr, dtype=np.float64, requirements=("C", "A"))
    except OverflowError as exc:
        raise ValueError(f"overflow converting {label} to float64") from exc
    return out


def _wgs84_q(s: float) -> float:
    e = math.sqrt(_WGS84_E2)
    return (1.0 - _WGS84_E2) * (s / (1.0 - _WGS84_E2 * s * s) + math.atanh(e * s) / e)


def _wgs84_authalic(phi: float) -> float:
    s = abs(math.sin(phi))
    qp = _wgs84_q(1.0)
    if abs(phi) <= math.pi / 4.0:
        qs = _wgs84_q(s)
        return math.copysign(math.atan2(qs, math.sqrt(max((qp - qs) * (qp + qs), 0.0))), phi)
    e = math.sqrt(_WGS84_E2)
    c = math.cos(phi)
    d = (c * c) / (1.0 + s)
    diff = d * (1.0 + _WGS84_E2 * s) / (1.0 - _WGS84_E2 * s * s) + (1.0 - _WGS84_E2) * math.atanh(
        e * d / (1.0 - _WGS84_E2 * s)
    ) / e
    return math.copysign(math.atan2(qp - diff, math.sqrt(max(diff * (2.0 * qp - diff), 0.0))), phi)


def _wgs84_inverse_authalic(beta: float) -> float:
    lo, hi = -0.5 * math.pi, 0.5 * math.pi
    phi = beta
    qp = _wgs84_q(1.0)
    eps = sys.float_info.epsilon
    for iteration in range(68):
        val = _wgs84_authalic(phi)
        res = val - beta
        if abs(res) <= eps * max(abs(beta), 1e-300):
            return phi
        if res < 0.0:
            lo = phi
        else:
            hi = phi
        s = math.sin(phi)
        denom = ((1.0 - _WGS84_E2 * s * s) ** 2) * qp * math.cos(val)
        deriv = 2.0 * (1.0 - _WGS84_E2) * math.cos(phi) / denom if denom != 0.0 else 0.0
        cand = phi - res / deriv if deriv != 0.0 else float("nan")
        if cand == phi:
            return phi
        nxt = cand if (iteration < 8 and math.isfinite(cand) and lo < cand < hi) else 0.5 * (lo + hi)
        if nxt == phi or nxt == lo or nxt == hi:
            return phi
        phi = nxt
    return 0.5 * (lo + hi)


def _xyz_to_wgs84_authalic_lonlat(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert unit-sphere `[N, 3]` Cartesian vectors to WGS84 authalic `(lon_deg, lat_deg)`."""
    n = xyz.shape[0]
    lons = np.empty(n, dtype=np.float64)
    lats = np.empty(n, dtype=np.float64)
    for i in range(n):
        x, y, z = float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])
        lons[i] = math.degrees(math.atan2(y, x))
        beta = math.atan2(z, math.hypot(x, y))
        lats[i] = math.degrees(_wgs84_inverse_authalic(beta))
    return lons, lats


def _split_ranks(
    ranks: np.ndarray | Sequence[int] | tuple[np.ndarray, np.ndarray],
    ranks_hi: np.ndarray | Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize 1D rank inputs or `(ranks_lo, ranks_hi)` pairs to contiguous `uint64`."""
    if (
        ranks_hi is None
        and isinstance(ranks, tuple)
        and len(ranks) == 2
        and isinstance(ranks[0], np.ndarray)
        and isinstance(ranks[1], np.ndarray)
    ):
        lo_raw, hi_raw = ranks
    else:
        lo_raw = ranks
        hi_raw = ranks_hi

    lo = _to_uint_1d(lo_raw, np.dtype(np.uint64), "ranks")
    if hi_raw is None:
        hi = np.zeros(lo.shape, dtype=np.uint64)
    else:
        hi = _to_uint_1d(hi_raw, np.dtype(np.uint64), "ranks_hi")
        if hi.shape != lo.shape:
            raise ValueError(f"ranks_hi shape {hi.shape} != ranks_lo shape {lo.shape}")
    return lo, hi


def _signed_spherical_triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exact Oosterom-Strackee signed area for batches of unit-sphere triangles."""
    num = np.einsum("...i,...i->...", a, np.cross(b, c))
    den = (
        1.0
        + np.einsum("...i,...i->...", a, b)
        + np.einsum("...i,...i->...", b, c)
        + np.einsum("...i,...i->...", c, a)
    )
    return 2.0 * np.arctan2(num, den)


def latlon_grid_geometry(n_lon: int, n_lat: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit-sphere vertex-mean centers and exact great-circle polygon areas (sr).

    Rows are equal steps of unit-sphere latitude, i.e. **authalic** latitude on the
    WGS84 authalic surface, not geodetic latitude (as in `regular_lon_lat`).

    Returns `(centers_xyz, areas_sr)` with shapes `(n_lat, n_lon, 3)` and `(n_lat, n_lon)`:
    - `areas_sr` matches `SphericalCellMesh::regular_lon_lat(n_lon, n_lat)` exact minor-arc
      polygon areas in steradians (summing to `4 * pi`).
    - `centers_xyz` are normalized vertex-mean unit vectors (matching `SphericalPolygon::center()`),
      whereas `SphericalCellMesh::centers` prefers exact spherical area centroids
      (`SphericalPolygon::area_centroid()`, which differs slightly near polar triangles).
    - Enforces `n_lon >= 3`, `n_lat >= 2`, and `n_lon * n_lat <= 2_000_000`.
    """
    n_lon = _check_int(n_lon, 3, 2_000_000, "n_lon")
    n_lat = _check_int(n_lat, 2, 2_000_000, "n_lat")
    if n_lon * n_lat > 2_000_000:
        raise ValueError(
            f"latlon_grid_geometry cell count {n_lon * n_lat} exceeds maximum 2,000,000"
        )

    i_idx = np.arange(n_lon, dtype=np.float64)
    lons = -math.pi + (2.0 * math.pi) * i_idx / float(n_lon)
    clon = np.cos(lons)
    slon = np.sin(lons)
    clon_next = np.roll(clon, -1)
    slon_next = np.roll(slon, -1)

    j_idx = np.arange(n_lat + 1, dtype=np.float64)
    lats = -0.5 * math.pi + math.pi * j_idx / float(n_lat)
    clat = np.cos(lats)
    slat = np.sin(lats)
    clat[0], slat[0] = 0.0, -1.0
    clat[n_lat], slat[n_lat] = 0.0, 1.0

    def ring(j: int, nxt: bool = False) -> np.ndarray:
        c = clon_next if nxt else clon
        s = slon_next if nxt else slon
        pts = np.stack((clat[j] * c, clat[j] * s, np.full(n_lon, slat[j])), axis=-1)
        pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
        return pts

    south_pole = np.broadcast_to(np.array([[0.0, 0.0, -1.0]], dtype=np.float64), (n_lon, 3))
    north_pole = np.broadcast_to(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (n_lon, 3))

    centers = np.empty((n_lat, n_lon, 3), dtype=np.float64)
    areas = np.empty((n_lat, n_lon), dtype=np.float64)

    for j in range(n_lat):
        if j == 0:
            v0, v1, v2 = south_pole, ring(1, True), ring(1, False)
            c = v0 + v1 + v2
            c /= np.linalg.norm(c, axis=-1, keepdims=True)
            a = np.abs(_signed_spherical_triangle_area(v0, v1, v2))
        elif j + 1 == n_lat:
            v0, v1, v2 = ring(j, False), ring(j, True), north_pole
            c = v0 + v1 + v2
            c /= np.linalg.norm(c, axis=-1, keepdims=True)
            a = np.abs(_signed_spherical_triangle_area(v0, v1, v2))
        else:
            v0 = ring(j, False)
            v1 = ring(j, True)
            v2 = ring(j + 1, True)
            v3 = ring(j + 1, False)
            c = v0 + v1 + v2 + v3
            c /= np.linalg.norm(c, axis=-1, keepdims=True)
            a = np.abs(
                _signed_spherical_triangle_area(c, v0, v1)
                + _signed_spherical_triangle_area(c, v1, v2)
                + _signed_spherical_triangle_area(c, v2, v3)
                + _signed_spherical_triangle_area(c, v3, v0)
            )
        centers[j] = c
        areas[j] = a

    return centers, areas


class CachedLatLonRemapper:
    """Reusable native `ConservativeRemapper` handle (`regular_lon_lat -> Catalan A4`).

    Use as a context manager (`with bridge.cached_latlon_remapper(...) as r:`) or
    call `.close()` explicitly; `__del__` provides a thread-safe fallback cleanup.

    Source rows are equal steps of **authalic** latitude, not geodetic latitude;
    see `CatalanNativeBridge.remap_latlon_to_a4`.
    """

    def __init__(
        self,
        bridge: "CatalanNativeBridge",
        n_lon: int,
        n_lat: int,
        target_level: int,
        handle: ctypes.c_void_p,
    ) -> None:
        self._bridge = bridge
        self.n_lon = int(n_lon)
        self.n_lat = int(n_lat)
        self.target_level = int(target_level)
        self.source_count = self.n_lon * self.n_lat
        self.target_count = CatalanNativeBridge.cell_count(self.target_level)
        self._handle: ctypes.c_void_p | None = handle
        self._lock = threading.Lock()

    @property
    def closed(self) -> bool:
        return self._handle is None

    def close(self) -> None:
        with self._lock:
            handle = self._handle
            if handle is None:
                return
            self._handle = None
        destroy_fn = self._bridge._optional_symbols.get("catalan_remapper_destroy")
        if destroy_fn is not None and handle.value:
            rc = int(destroy_fn(handle))
            self._bridge._check_status(rc, "catalan_remapper_destroy")

    def __enter__(self) -> "CachedLatLonRemapper":
        if self._handle is None:
            raise ValueError("CachedLatLonRemapper is already closed")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def apply(
        self,
        u_src: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
        *,
        second_order: bool = False,
    ) -> np.ndarray:
        """Apply forward conservative remap (`[n_lat, n_lon]` or `[n_lat * n_lon]` -> `[target_count]`)."""
        if not isinstance(second_order, bool):
            raise ValueError("second_order must be a bool")
        arr = _to_float64_array(u_src, ndim=(1, 2), label="u_src")
        if arr.ndim == 2:
            if arr.shape != (self.n_lat, self.n_lon):
                raise ValueError(
                    f"u_src shape {arr.shape} != expected ({self.n_lat}, {self.n_lon})"
                )
            src = np.require(arr.reshape(-1), dtype=np.float64, requirements=("C", "A"))
        else:
            if arr.shape != (self.source_count,):
                raise ValueError(
                    f"u_src length {arr.shape[0]} != expected {self.source_count}"
                )
            src = arr
        if not np.isfinite(src).all():
            raise ValueError("u_src must contain only finite values")

        dst = np.empty(self.target_count, dtype=np.float64)
        apply_fn = self._bridge._require_symbol("catalan_remapper_apply")
        with self._lock:
            if self._handle is None:
                raise ValueError("CachedLatLonRemapper is closed")
            rc = int(
                apply_fn(
                    self._handle,
                    self.source_count,
                    src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    self.target_count,
                    dst.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1 if second_order else 0,
                )
            )
        self._bridge._check_status(rc, "catalan_remapper_apply")
        return dst

    def apply_adjoint(
        self,
        u_dst: np.ndarray | Sequence[float],
        *,
        reshape_2d: bool = True,
    ) -> np.ndarray:
        """Apply exact mass-adjoint remap (`[target_count]` -> `[n_lat, n_lon]` or flat `[source_count]`)."""
        if not isinstance(reshape_2d, bool):
            raise ValueError("reshape_2d must be a bool")
        dst = _to_float64_array(u_dst, ndim=1, label="u_dst")
        if dst.shape != (self.target_count,):
            raise ValueError(f"u_dst length {dst.shape[0]} != expected {self.target_count}")
        if not np.isfinite(dst).all():
            raise ValueError("u_dst must contain only finite values")

        src = np.empty(self.source_count, dtype=np.float64)
        adj_fn = self._bridge._require_symbol("catalan_remapper_apply_adjoint")
        with self._lock:
            if self._handle is None:
                raise ValueError("CachedLatLonRemapper is closed")
            rc = int(
                adj_fn(
                    self._handle,
                    self.target_count,
                    dst.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    self.source_count,
                    src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
        self._bridge._check_status(rc, "catalan_remapper_apply_adjoint")
        return src.reshape(self.n_lat, self.n_lon) if reshape_2d else src


class CatalanNativeBridge(
    RegionBridgeMixin,
    ThreadsBridgeMixin,
    GeodesicBridgeMixin,
    DocumentsBridgeMixin,
):
    """Zero-subprocess, zero-JSON `ctypes` bridge to `catalan_dggs_ffi`.

    Feature methods come from the `_bridge_*.py` mixins. After the core symbols
    are bound, `_bind_symbols` calls `_bind_feature(self)` once for every class
    in the MRO that defines it in its own body.
    """

    def __init__(self, lib_path: str | os.PathLike[str] | None = None) -> None:
        self.lib_path: Path = find_native_ffi_library(lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._optional_symbols: dict[str, Any] = {}
        self._bind_symbols()
        abi_version = self.version()
        if abi_version not in _SUPPORTED_ABI_VERSIONS:
            raise RuntimeError(
                f"unsupported catalan_dggs_ffi ABI version {abi_version}; "
                f"expected one of {_SUPPORTED_ABI_VERSIONS}"
            )

    def _bind_symbols(self) -> None:
        c_u8 = ctypes.c_uint8
        c_i8 = ctypes.c_int8
        c_i32 = ctypes.c_int32
        c_u32 = ctypes.c_uint32
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_f64 = ctypes.c_double
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_size = ctypes.c_size_t
        c_size_p = ctypes.POINTER(ctypes.c_size_t)
        c_void_p = ctypes.c_void_p
        c_void_pp = ctypes.POINTER(ctypes.c_void_p)

        self._lib.catalan_ffi_version.argtypes = []
        self._lib.catalan_ffi_version.restype = c_u32

        self._lib.catalan_a4_points_to_zones.argtypes = [c_u8, c_size, c_f64_p, c_u64_p, c_u64_p]
        self._lib.catalan_a4_points_to_zones.restype = c_i32

        self._lib.catalan_a4_lonlat_to_zones.argtypes = [
            c_u8, c_size, c_f64_p, c_f64_p, c_u64_p, c_u64_p
        ]
        self._lib.catalan_a4_lonlat_to_zones.restype = c_i32

        self._lib.catalan_a4_zones_to_centers.argtypes = [c_u8, c_size, c_u64_p, c_u64_p, c_f64_p]
        self._lib.catalan_a4_zones_to_centers.restype = c_i32

        self._lib.catalan_a4_zones_to_lonlat.argtypes = [
            c_u8, c_size, c_u64_p, c_u64_p, c_f64_p, c_f64_p
        ]
        self._lib.catalan_a4_zones_to_lonlat.restype = c_i32

        self._lib.catalan_a4_zone_areas.argtypes = [c_u8, c_size, c_u64_p, c_u64_p, c_f64_p]
        self._lib.catalan_a4_zone_areas.restype = c_i32

        self._lib.catalan_st_encode_batch.argtypes = [
            c_u8, c_u8, c_i8, c_u8, c_u8, c_size,
            c_u64_p, c_u64_p, c_u64_p, c_u32_p, c_u64_p, c_u64_p,
        ]
        self._lib.catalan_st_encode_batch.restype = c_i32

        self._lib.catalan_remap_latlon_to_a4.argtypes = [
            c_size, c_size, c_u8, c_f64_p, c_f64_p, c_u8
        ]
        self._lib.catalan_remap_latlon_to_a4.restype = c_i32

        # Additive ABI v1 extended symbols (bound lazily/gracefully when present in DLL).
        optional_specs: dict[str, tuple[list[Any], Any]] = {
            "catalan_smooth_a4_points_to_zones": (
                [c_u8, c_size, c_f64_p, c_u64_p, c_u64_p],
                c_i32,
            ),
            "catalan_smooth_a4_lonlat_to_zones": (
                [c_u8, c_size, c_f64_p, c_f64_p, c_u64_p, c_u64_p],
                c_i32,
            ),
            "catalan_smooth_a4_zones_to_centers": (
                [c_u8, c_size, c_u64_p, c_u64_p, c_f64_p],
                c_i32,
            ),
            "catalan_smooth_a4_zone_areas": (
                [c_u8, c_size, c_u64_p, c_u64_p, c_f64_p],
                c_i32,
            ),
            "catalan_st_decode_batch": (
                [c_size, c_u64_p, c_u64_p, c_u8_p, c_u64_p, c_u64_p, c_u64_p, c_u32_p],
                c_i32,
            ),
            "catalan_remapper_create_latlon_to_a4": (
                [c_size, c_size, c_u8, c_void_pp],
                c_i32,
            ),
            "catalan_remapper_apply": (
                [c_void_p, c_size, c_f64_p, c_size, c_f64_p, c_u8],
                c_i32,
            ),
            "catalan_remapper_apply_adjoint": (
                [c_void_p, c_size, c_f64_p, c_size, c_f64_p],
                c_i32,
            ),
            "catalan_remapper_destroy": (
                [c_void_p],
                c_i32,
            ),
            "catalan_codec_a4_encode": (
                [c_u8, c_u8, c_size, c_f64_p, c_f64, c_size, c_u8_p, c_size, c_size_p],
                c_i32,
            ),
            "catalan_codec_a4_decode": (
                [c_u8, c_u8, c_size, c_u8_p, c_size, c_f64_p],
                c_i32,
            ),
        }
        self._bind_optional(optional_specs)

        for cls in type(self).__mro__:
            bind_feature = cls.__dict__.get("_bind_feature")
            if bind_feature is not None:
                bind_feature(self)

    def _bind_optional(self, specs: Mapping[str, tuple[list[Any], Any]]) -> None:
        """Bind each `name: (argtypes, restype)` the library exports; skip the rest."""
        for sym_name, (argtypes, restype) in specs.items():
            try:
                fn = getattr(self._lib, sym_name)
            except AttributeError:
                continue
            fn.argtypes = argtypes
            fn.restype = restype
            self._optional_symbols[sym_name] = fn

    def has_symbol(self, sym_name: str) -> bool:
        """Return whether an additive native FFI symbol is exported by the loaded library."""
        return sym_name in self._optional_symbols

    def _require_symbol(self, sym_name: str) -> Any:
        fn = self._optional_symbols.get(sym_name)
        if fn is None:
            raise RuntimeError(
                f"native FFI symbol {sym_name!r} is not exported by {self.lib_path}; "
                "rebuild crates/catalan-dggs-ffi to enable extended ABI v1 features"
            )
        return fn

    @staticmethod
    def _check_status(code: int, op_name: str) -> None:
        if code == 0:
            return
        msg = _FFI_STATUS_MESSAGES.get(code, f"unknown FFI status code {code}")
        if code in (-1, -2):
            raise ValueError(f"{op_name} failed ({code}): {msg}")
        raise RuntimeError(f"{op_name} failed ({code}): {msg}")

    def version(self) -> int:
        """Return the binary ABI version of the loaded native library."""
        return int(self._lib.catalan_ffi_version())

    @staticmethod
    def cell_count(level: int) -> int:
        """Exact number of Catalan A4 dual hex/pentagon cells at `level` (`30 * 4^L + 2`)."""
        lvl = _check_int(level, 0, 29, "level")
        return 30 * (4 ** lvl) + 2

    def points_to_zones(
        self,
        xyz: np.ndarray | Sequence[Sequence[float]],
        level: int,
        *,
        return_hi: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Bulk lookup of unit-sphere Cartesian `[N, 3]` points to Catalan A4 zone ranks."""
        lvl = _check_int(level, 0, 29, "level")
        arr = _to_float64_array(xyz, ndim=2, label="xyz")
        if arr.shape[1] != 3:
            raise ValueError(f"xyz must have shape (N, 3), got {arr.shape}")
        n = arr.shape[0]
        lo = np.empty(n, dtype=np.uint64)
        hi = np.empty(n, dtype=np.uint64)
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        rc = self._lib.catalan_a4_points_to_zones(
            lvl,
            n,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
            lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
        )
        self._check_status(rc, "catalan_a4_points_to_zones")
        if return_hi:
            return lo, hi
        if n > 0 and bool(np.any(hi != 0)):
            raise OverflowError("ranks exceed u64; pass return_hi=True for full u128 ranks")
        return lo

    def lonlat_to_zones(
        self,
        lon_deg: np.ndarray | Sequence[float],
        lat_deg: np.ndarray | Sequence[float],
        level: int,
        *,
        return_hi: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Bulk lookup of WGS84 authalic `(lon_deg, lat_deg)` arrays to Catalan A4 zone ranks."""
        lvl = _check_int(level, 0, 29, "level")
        lons = _to_float64_array(lon_deg, ndim=1, label="lon_deg")
        lats = _to_float64_array(lat_deg, ndim=1, label="lat_deg")
        if lons.shape != lats.shape:
            raise ValueError(
                f"lon_deg and lat_deg must be equal-length 1D arrays, got {lons.shape} and {lats.shape}"
            )
        n = lons.shape[0]
        lo = np.empty(n, dtype=np.uint64)
        hi = np.empty(n, dtype=np.uint64)
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        rc = self._lib.catalan_a4_lonlat_to_zones(
            lvl,
            n,
            lons.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
            lats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
            lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
        )
        self._check_status(rc, "catalan_a4_lonlat_to_zones")
        if return_hi:
            return lo, hi
        if n > 0 and bool(np.any(hi != 0)):
            raise OverflowError("ranks exceed u64; pass return_hi=True for full u128 ranks")
        return lo

    def zones_to_centers(
        self,
        ranks: np.ndarray | Sequence[int] | tuple[np.ndarray, np.ndarray],
        level: int,
        *,
        ranks_hi: np.ndarray | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Bulk lookup of Catalan A4 zone ranks to unit-sphere `[N, 3]` centers."""
        lvl = _check_int(level, 0, 29, "level")
        lo, hi = _split_ranks(ranks, ranks_hi)
        n = lo.shape[0]
        out = np.empty((n, 3), dtype=np.float64)
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        rc = self._lib.catalan_a4_zones_to_centers(
            lvl,
            n,
            lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
        )
        self._check_status(rc, "catalan_a4_zones_to_centers")
        return out

    def zones_to_lonlat(
        self,
        ranks: np.ndarray | Sequence[int] | tuple[np.ndarray, np.ndarray],
        level: int,
        *,
        ranks_hi: np.ndarray | Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bulk lookup of Catalan A4 zone ranks to WGS84 authalic `(lon_deg, lat_deg)` centers."""
        lvl = _check_int(level, 0, 29, "level")
        lo, hi = _split_ranks(ranks, ranks_hi)
        n = lo.shape[0]
        lons = np.empty(n, dtype=np.float64)
        lats = np.empty(n, dtype=np.float64)
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        rc = self._lib.catalan_a4_zones_to_lonlat(
            lvl,
            n,
            lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            lons.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
            lats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
        )
        self._check_status(rc, "catalan_a4_zones_to_lonlat")
        return lons, lats

    def zone_areas(
        self,
        ranks: np.ndarray | Sequence[int] | tuple[np.ndarray, np.ndarray],
        level: int,
        *,
        ranks_hi: np.ndarray | Sequence[int] | None = None,
        units: str = "m2",
    ) -> np.ndarray:
        """Bulk lookup of Catalan A4 cell areas in square meters (`'m2'`) or steradians (`'sr'`)."""
        lvl = _check_int(level, 0, 29, "level")
        if units not in ("m2", "sr"):
            raise ValueError(f"units must be 'm2' or 'sr', got {units!r}")
        lo, hi = _split_ranks(ranks, ranks_hi)
        n = lo.shape[0]
        out = np.empty(n, dtype=np.float64)
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        rc = self._lib.catalan_a4_zone_areas(
            lvl,
            n,
            lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
        )
        self._check_status(rc, "catalan_a4_zone_areas")
        if units == "sr":
            out = out / (WGS84_AUTHALIC_RADIUS_M * WGS84_AUTHALIC_RADIUS_M)
        return out

    def spacetime_encode_batch(
        self,
        ranks: np.ndarray | Sequence[int] | tuple[np.ndarray, np.ndarray],
        t_steps: np.ndarray | Sequence[int],
        level: int,
        *,
        z_layers: np.ndarray | Sequence[int] | None = None,
        regime: int = 0,
        curve: int = 1,
        gamma: int = 0,
        z_onset: int = 0,
        ranks_hi: np.ndarray | Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bulk encode Catalan A4 `(rank, t_step, z)` tuples into 128-bit `SpacetimeKey` `(lo, hi)`."""
        reg = _check_int(regime, 0, 3, "regime")
        crv = _check_int(curve, 0, 1, "curve")
        gam = _check_int(gamma, -16, 15, "gamma")
        zon = _check_int(z_onset, 0, 15, "z_onset")
        if reg in (0, 1) and zon != 0:
            raise ValueError(f"z_onset ({zon}) must be 0 for 2D+1D regime {reg}")
        if reg == 0:
            max_lvl = 26
        elif reg == 1:
            max_lvl = 19
        elif reg == 2:
            max_lvl = min((78 + zon) // 4, 26)
        else:
            max_lvl = min((78 + zon) // 5, 19)
        lvl = _check_int(level, 0, max_lvl, "level")

        lo, hi = _split_ranks(ranks, ranks_hi)
        n = lo.shape[0]
        ts = _to_uint_1d(t_steps, np.dtype(np.uint64), "t_steps")
        if ts.shape != (n,):
            raise ValueError(f"t_steps length {ts.shape[0]} != ranks length {n}")

        if z_layers is None:
            zs = np.zeros(n, dtype=np.uint32)
        else:
            zs = _to_uint_1d(z_layers, np.dtype(np.uint32), "z_layers")
            if zs.shape != (n,):
                raise ValueError(f"z_layers length {zs.shape[0]} != ranks length {n}")

        keys_lo = np.empty(n, dtype=np.uint64)
        keys_hi = np.empty(n, dtype=np.uint64)
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()
        rc = self._lib.catalan_st_encode_batch(
            reg,
            crv,
            gam,
            zon,
            lvl,
            n,
            lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            ts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            zs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if n > 0 else null_u32,
            keys_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            keys_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
        )
        self._check_status(rc, "catalan_st_encode_batch")
        return keys_lo, keys_hi

    def remap_latlon_to_a4(
        self,
        field_2d: np.ndarray | Sequence[Sequence[float]],
        target_level: int,
        *,
        second_order: bool = False,
    ) -> np.ndarray:
        """Conservatively remap a `(n_lat, n_lon)` field onto Catalan A4 at `target_level`.

        Rows are equal steps of **authalic** latitude (Rust
        `SphericalCellMesh::regular_lon_lat`), not of the geodetic latitude used by
        `lonlat_to_zones` / `zones_to_lonlat`; a field on a regular geodetic grid
        (for example ERA5) lands up to about 0.13 degrees of latitude off near 45
        degrees. The Rust constructor `SphericalCellMesh::regular_lon_lat_geodetic`
        builds geodetic rows; it is not yet exposed through the C ABI.
        """
        lvl = _check_int(target_level, 0, 8, "target_level")
        if not isinstance(second_order, bool):
            raise ValueError("second_order must be a bool")
        src = _to_float64_array(field_2d, ndim=2, label="field_2d")
        n_lat, n_lon = src.shape
        if n_lon < 3 or n_lat < 2:
            raise ValueError(f"field_2d shape {(n_lat, n_lon)} requires n_lat >= 2 and n_lon >= 3")
        if n_lat * n_lon > 2_000_000:
            raise ValueError(
                f"field_2d size {n_lat * n_lon} exceeds maximum supported 2,000,000 source cells"
            )
        n_dst = self.cell_count(lvl)
        dst = np.empty(n_dst, dtype=np.float64)
        rc = self._lib.catalan_remap_latlon_to_a4(
            n_lon,
            n_lat,
            lvl,
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1 if second_order else 0,
        )
        self._check_status(rc, "catalan_remap_latlon_to_a4")
        return dst

    def smooth_points_to_zones(
        self,
        xyz: np.ndarray | Sequence[Sequence[float]],
        level: int,
        *,
        return_hi: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Bulk lookup of unit-sphere `[N, 3]` points to smooth-Catalan A4 zone ranks."""
        fn = self._require_symbol("catalan_smooth_a4_points_to_zones")
        lvl = _check_int(level, 0, 29, "level")
        arr = _to_float64_array(xyz, ndim=2, label="xyz")
        if arr.shape[1] != 3:
            raise ValueError(f"xyz must have shape (N, 3), got {arr.shape}")
        n = arr.shape[0]
        lo = np.empty(n, dtype=np.uint64)
        hi = np.empty(n, dtype=np.uint64)
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        rc = int(
            fn(
                lvl,
                n,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
                lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            )
        )
        self._check_status(rc, "catalan_smooth_a4_points_to_zones")
        if return_hi:
            return lo, hi
        if n > 0 and bool(np.any(hi != 0)):
            raise OverflowError("ranks exceed u64; pass return_hi=True for full u128 ranks")
        return lo

    def smooth_lonlat_to_zones(
        self,
        lon_deg: np.ndarray | Sequence[float],
        lat_deg: np.ndarray | Sequence[float],
        level: int,
        *,
        return_hi: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Bulk lookup of WGS84 authalic `(lon_deg, lat_deg)` arrays to smooth-Catalan A4 zone ranks."""
        fn = self._require_symbol("catalan_smooth_a4_lonlat_to_zones")
        lvl = _check_int(level, 0, 29, "level")
        lons = _to_float64_array(lon_deg, ndim=1, label="lon_deg")
        lats = _to_float64_array(lat_deg, ndim=1, label="lat_deg")
        if lons.shape != lats.shape:
            raise ValueError(
                f"lon_deg and lat_deg must be equal-length 1D arrays, got {lons.shape} and {lats.shape}"
            )
        n = lons.shape[0]
        lo = np.empty(n, dtype=np.uint64)
        hi = np.empty(n, dtype=np.uint64)
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        rc = int(
            fn(
                lvl,
                n,
                lons.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
                lats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
                lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
            )
        )
        self._check_status(rc, "catalan_smooth_a4_lonlat_to_zones")
        if return_hi:
            return lo, hi
        if n > 0 and bool(np.any(hi != 0)):
            raise OverflowError("ranks exceed u64; pass return_hi=True for full u128 ranks")
        return lo

    def smooth_zones_to_centers(
        self,
        ranks: np.ndarray | Sequence[int] | tuple[np.ndarray, np.ndarray],
        level: int,
        *,
        ranks_hi: np.ndarray | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Bulk lookup of smooth-Catalan A4 zone ranks to unit-sphere `[N, 3]` centers."""
        fn = self._require_symbol("catalan_smooth_a4_zones_to_centers")
        lvl = _check_int(level, 0, 29, "level")
        lo, hi = _split_ranks(ranks, ranks_hi)
        n = lo.shape[0]
        out = np.empty((n, 3), dtype=np.float64)
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        rc = int(
            fn(
                lvl,
                n,
                lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
            )
        )
        self._check_status(rc, "catalan_smooth_a4_zones_to_centers")
        return out

    def smooth_zone_areas(
        self,
        ranks: np.ndarray | Sequence[int] | tuple[np.ndarray, np.ndarray],
        level: int,
        *,
        ranks_hi: np.ndarray | Sequence[int] | None = None,
        units: str = "m2",
    ) -> np.ndarray:
        """Bulk lookup of smooth-Catalan A4 cell areas in square meters (`'m2'`) or steradians (`'sr'`)."""
        fn = self._require_symbol("catalan_smooth_a4_zone_areas")
        lvl = _check_int(level, 0, 29, "level")
        if units not in ("m2", "sr"):
            raise ValueError(f"units must be 'm2' or 'sr', got {units!r}")
        lo, hi = _split_ranks(ranks, ranks_hi)
        n = lo.shape[0]
        out = np.empty(n, dtype=np.float64)
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        rc = int(
            fn(
                lvl,
                n,
                lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n > 0 else null_f64,
            )
        )
        self._check_status(rc, "catalan_smooth_a4_zone_areas")
        if units == "sr":
            out = out / (WGS84_AUTHALIC_RADIUS_M * WGS84_AUTHALIC_RADIUS_M)
        return out

    def spacetime_decode_batch(
        self,
        keys_lo: np.ndarray | Sequence[int],
        keys_hi: np.ndarray | Sequence[int],
    ) -> DecodedSpacetimeKeys:
        """Bulk decode 128-bit `catalan-st-v1` keys `(keys_lo, keys_hi)` back to `(levels, ranks_lo, ranks_hi, t_steps, z_layers)`."""
        fn = self._require_symbol("catalan_st_decode_batch")
        lo, hi = _split_ranks(keys_lo, keys_hi)
        n = lo.shape[0]
        levels = np.empty(n, dtype=np.uint8)
        ranks_lo = np.empty(n, dtype=np.uint64)
        ranks_hi = np.empty(n, dtype=np.uint64)
        t_steps = np.empty(n, dtype=np.uint64)
        z_layers = np.empty(n, dtype=np.uint32)
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()
        null_u8 = ctypes.POINTER(ctypes.c_uint8)()
        rc = int(
            fn(
                n,
                lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                levels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if n > 0 else null_u8,
                ranks_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                ranks_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                t_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n > 0 else null_u64,
                z_layers.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if n > 0 else null_u32,
            )
        )
        self._check_status(rc, "catalan_st_decode_batch")
        return DecodedSpacetimeKeys(levels, ranks_lo, ranks_hi, t_steps, z_layers)

    def cached_latlon_remapper(
        self,
        n_lon: int,
        n_lat: int,
        target_level: int,
    ) -> CachedLatLonRemapper:
        """Create a reusable cached native `regular_lon_lat -> Catalan A4` conservative remapper.

        Rows are equal steps of **authalic** latitude (Rust
        `SphericalCellMesh::regular_lon_lat`), not of the geodetic latitude used by
        `lonlat_to_zones` / `zones_to_lonlat`; a field on a regular geodetic grid
        (for example ERA5) lands up to about 0.13 degrees of latitude off near 45
        degrees. The Rust constructor `SphericalCellMesh::regular_lon_lat_geodetic`
        builds geodetic rows; it is not yet exposed through the C ABI.
        """
        create_fn = self._require_symbol("catalan_remapper_create_latlon_to_a4")
        self._require_symbol("catalan_remapper_apply")
        self._require_symbol("catalan_remapper_apply_adjoint")
        self._require_symbol("catalan_remapper_destroy")

        lon_i = _check_int(n_lon, 3, 2_000_000, "n_lon")
        lat_i = _check_int(n_lat, 2, 2_000_000, "n_lat")
        if lon_i * lat_i > 2_000_000:
            raise ValueError(
                f"source grid size {lon_i * lat_i} exceeds maximum supported 2,000,000 cells"
            )
        lvl = _check_int(target_level, 0, 8, "target_level")
        handle = ctypes.c_void_p()
        rc = int(create_fn(lon_i, lat_i, lvl, ctypes.byref(handle)))
        self._check_status(rc, "catalan_remapper_create_latlon_to_a4")
        if not handle.value:
            raise RuntimeError("catalan_remapper_create_latlon_to_a4 returned a null handle")
        return CachedLatLonRemapper(self, lon_i, lat_i, lvl, handle)

    def encode_rust_wavelet_shard(
        self,
        u_fine: np.ndarray | Sequence[float],
        coarse_level: int,
        fine_level: int,
        *,
        abs_tol: float | None = 1e-3,
        block_size: int = 64,
    ) -> bytes:
        """Encode a Catalan A4 fine-level scalar field into Rust `CATWSHD1` wavelet shard bytes."""
        fn = self._require_symbol("catalan_codec_a4_encode")
        c_lvl = _check_int(coarse_level, 0, 5, "coarse_level")
        f_lvl = _check_int(fine_level, 1, 6, "fine_level")
        if c_lvl >= f_lvl:
            raise ValueError(f"coarse_level ({c_lvl}) must be strictly less than fine_level ({f_lvl})")
        blk = _check_int(block_size, 1, 0xFFFF_FFFF, "block_size")
        if abs_tol is None:
            tol_f = 0.0
        else:
            if isinstance(abs_tol, (bool, np.bool_)) or not isinstance(
                abs_tol, (int, float, np.integer, np.floating)
            ):
                raise ValueError("abs_tol must be a finite non-negative float or None")
            tol_f = float(abs_tol)
            if not math.isfinite(tol_f) or tol_f < 0.0:
                raise ValueError("abs_tol must be finite and non-negative")

        arr = _to_float64_array(u_fine, ndim=1, label="u_fine")
        expected_n = self.cell_count(f_lvl)
        if arr.shape != (expected_n,):
            raise ValueError(f"u_fine length {arr.shape[0]} != A4 L{f_lvl} cell count {expected_n}")
        if not np.isfinite(arr).all():
            raise ValueError("u_fine must contain only finite values")

        out_len = ctypes.c_size_t(0)
        init_cap = max(4096, expected_n * 10 + 4096)
        buf = (ctypes.c_uint8 * init_cap)()
        rc = int(
            fn(
                c_lvl,
                f_lvl,
                expected_n,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                tol_f,
                blk,
                buf,
                init_cap,
                ctypes.byref(out_len),
            )
        )
        if rc == -5:
            needed = int(out_len.value)
            if needed == 0:
                raise RuntimeError("catalan_codec_a4_encode returned -5 with zero required length")
            buf = (ctypes.c_uint8 * needed)()
            out_len = ctypes.c_size_t(0)
            rc = int(
                fn(
                    c_lvl,
                    f_lvl,
                    expected_n,
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tol_f,
                    blk,
                    buf,
                    needed,
                    ctypes.byref(out_len),
                )
            )
        self._check_status(rc, "catalan_codec_a4_encode")
        return bytes(memoryview(buf)[: int(out_len.value)])

    def decode_rust_wavelet_shard(
        self,
        shard_bytes: bytes | bytearray | memoryview,
        coarse_level: int,
        fine_level: int,
    ) -> np.ndarray:
        """Decode Rust `CATWSHD1` wavelet shard bytes back into a Catalan A4 fine-level float64 array."""
        fn = self._require_symbol("catalan_codec_a4_decode")
        c_lvl = _check_int(coarse_level, 0, 5, "coarse_level")
        f_lvl = _check_int(fine_level, 1, 6, "fine_level")
        if c_lvl >= f_lvl:
            raise ValueError(f"coarse_level ({c_lvl}) must be strictly less than fine_level ({f_lvl})")
        if not isinstance(shard_bytes, (bytes, bytearray, memoryview)):
            raise TypeError("shard_bytes must be bytes, bytearray, or memoryview")
        raw = np.frombuffer(bytes(shard_bytes), dtype=np.uint8)
        shard_len = int(raw.size)
        if shard_len == 0:
            raise ValueError("shard_bytes must not be empty")
        n_out = self.cell_count(f_lvl)
        out = np.empty(n_out, dtype=np.float64)
        rc = int(
            fn(
                c_lvl,
                f_lvl,
                shard_len,
                raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                n_out,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        self._check_status(rc, "catalan_codec_a4_decode")
        return out


def _get_default_bridge() -> CatalanNativeBridge:
    global _DEFAULT_BRIDGE
    if _DEFAULT_BRIDGE is None:
        with _DEFAULT_BRIDGE_LOCK:
            if _DEFAULT_BRIDGE is None:
                _DEFAULT_BRIDGE = CatalanNativeBridge()
    return _DEFAULT_BRIDGE


@dataclass(frozen=True)
class CatalanGridInfo:
    """`xdggs`-compatible GridInfo metadata & vectorized coordinate adapter for Catalan A4."""

    level: int
    name: str = "catalan-a4"
    aperture: int = 4
    geometry: str = "slice-dice-primal-v1"
    surface: str = "wgs84-authalic"
    radius_m: float = WGS84_AUTHALIC_RADIUS_M
    bridge: CatalanNativeBridge | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        lvl = _check_int(self.level, 0, 29, "level")
        object.__setattr__(self, "level", lvl)
        ap = _check_int(self.aperture, 4, 4, "aperture")
        object.__setattr__(self, "aperture", ap)
        if self.name != "catalan-a4":
            raise ValueError(f"unsupported grid name {self.name!r}; expected 'catalan-a4'")
        if self.geometry not in _VALID_GEOMETRIES:
            raise ValueError(
                f"unsupported geometry {self.geometry!r}; expected one of {_VALID_GEOMETRIES}"
            )
        if self.surface != "wgs84-authalic":
            raise ValueError(
                f"unsupported surface {self.surface!r}; expected 'wgs84-authalic'"
            )
        if isinstance(self.radius_m, (bool, np.bool_)) or not isinstance(
            self.radius_m, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"radius_m must be finite and positive, got {type(self.radius_m).__name__}"
            )
        radius = float(self.radius_m)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius_m must be finite and positive")
        object.__setattr__(self, "radius_m", radius)

    @property
    def n_cells(self) -> int:
        return CatalanNativeBridge.cell_count(self.level)

    @property
    def is_smooth(self) -> bool:
        return self.geometry in _SMOOTH_GEOMETRIES

    def _native(self) -> CatalanNativeBridge:
        return self.bridge if self.bridge is not None else _get_default_bridge()

    def cell_ids_to_lonlat(
        self,
        cell_ids: np.ndarray | Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert Catalan A4 cell IDs to WGS84 authalic `(lon_deg, lat_deg)` arrays."""
        if self.is_smooth:
            xyz = self._native().smooth_zones_to_centers(cell_ids, self.level)
            return _xyz_to_wgs84_authalic_lonlat(xyz)
        return self._native().zones_to_lonlat(cell_ids, self.level)

    def lonlat_to_cell_ids(
        self,
        lon_deg: np.ndarray | Sequence[float],
        lat_deg: np.ndarray | Sequence[float],
    ) -> np.ndarray:
        """Convert WGS84 authalic `(lon_deg, lat_deg)` arrays to Catalan A4 cell IDs."""
        if self.is_smooth:
            ids = self._native().smooth_lonlat_to_zones(lon_deg, lat_deg, self.level)
        else:
            ids = self._native().lonlat_to_zones(lon_deg, lat_deg, self.level)
        assert isinstance(ids, np.ndarray)
        return ids

    def cell_areas(
        self,
        cell_ids: np.ndarray | Sequence[int],
        *,
        units: str = "m2",
    ) -> np.ndarray:
        """Evaluate exact spherical cell areas (`'m2'` or `'sr'`) for Catalan A4 cell IDs."""
        if self.is_smooth:
            areas = self._native().smooth_zone_areas(cell_ids, self.level, units=units)
        else:
            areas = self._native().zone_areas(cell_ids, self.level, units=units)
        if units == "m2" and self.radius_m != WGS84_AUTHALIC_RADIUS_M:
            scale = (self.radius_m / WGS84_AUTHALIC_RADIUS_M) ** 2
            areas = areas * scale
        return areas

    def cell_centers_xyz(self, cell_ids: np.ndarray | Sequence[int]) -> np.ndarray:
        """Evaluate unit-sphere Cartesian `[N, 3]` centers for Catalan A4 cell IDs."""
        if self.is_smooth:
            return self._native().smooth_zones_to_centers(cell_ids, self.level)
        return self._native().zones_to_centers(cell_ids, self.level)

    def to_dict(self) -> dict[str, Any]:
        """Export `xdggs`-compatible GridInfo dictionary."""
        return {
            "grid_name": self.name,
            "level": self.level,
            "aperture": self.aperture,
            "geometry": self.geometry,
            "surface": self.surface,
            "radius_m": float(self.radius_m),
        }

    @classmethod
    def from_dict(
        cls,
        mapping: Mapping[str, Any],
        *,
        bridge: CatalanNativeBridge | None = None,
    ) -> CatalanGridInfo:
        """Construct `CatalanGridInfo` from an `xdggs`-style dictionary."""
        if not isinstance(mapping, Mapping):
            raise ValueError("mapping must be a dict/Mapping")
        name = mapping.get("grid_name", mapping.get("name", "catalan-a4"))
        if not isinstance(name, str):
            raise ValueError(f"grid_name must be a str, got {type(name).__name__}")
        if "level" not in mapping:
            raise ValueError("missing required 'level' field in GridInfo dict")
        geometry = mapping.get("geometry", "slice-dice-primal-v1")
        if not isinstance(geometry, str):
            raise ValueError(f"geometry must be a str, got {type(geometry).__name__}")
        surface = mapping.get("surface", "wgs84-authalic")
        if not isinstance(surface, str):
            raise ValueError(f"surface must be a str, got {type(surface).__name__}")
        radius_raw = mapping.get("radius_m", WGS84_AUTHALIC_RADIUS_M)
        if isinstance(radius_raw, (bool, np.bool_)) or not isinstance(
            radius_raw, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"radius_m must be a finite numeric scalar, got {type(radius_raw).__name__}"
            )
        return cls(
            level=mapping["level"],
            name=name,
            aperture=mapping.get("aperture", 4),
            geometry=geometry,
            surface=surface,
            radius_m=float(radius_raw),
            bridge=bridge,
        )


class DuckDBParquetSpacetimeHelper:
    """128-bit `SpacetimeKey` byte encoding, range coalescing, DuckDB SQL, and GeoParquet helpers."""

    @staticmethod
    def u128_from_lo_hi(lo: int, hi: int) -> int:
        lo_i = _check_int(lo, 0, (1 << 64) - 1, "lo")
        hi_i = _check_int(hi, 0, (1 << 64) - 1, "hi")
        return (hi_i << 64) | lo_i

    @staticmethod
    def u128_to_lo_hi(value: int) -> tuple[int, int]:
        v = _check_int(value, 0, U128_MAX, "u128 value")
        return v & 0xFFFF_FFFF_FFFF_FFFF, v >> 64

    @staticmethod
    def keys_to_u128_ints(keys_lo: np.ndarray, keys_hi: np.ndarray) -> list[int]:
        """Convert `(keys_lo, keys_hi)` uint64 arrays to exact Python `int` 128-bit keys."""
        lo, hi = _split_ranks(keys_lo, keys_hi)
        return [(int(h) << 64) | int(l) for l, h in zip(lo.tolist(), hi.tolist())]

    @staticmethod
    def keys_to_u128_bytes(keys_lo: np.ndarray, keys_hi: np.ndarray) -> np.ndarray:
        """Encode `(keys_lo, keys_hi)` as `(N, 16)` `uint8` big-endian rows preserving unsigned sort order."""
        lo, hi = _split_ranks(keys_lo, keys_hi)
        n = lo.shape[0]
        out = np.empty((n, 16), dtype=np.uint8)
        if n > 0:
            hi_be = hi.astype(">u8", copy=False).view(np.uint8).reshape(n, 8)
            lo_be = lo.astype(">u8", copy=False).view(np.uint8).reshape(n, 8)
            out[:, :8] = hi_be
            out[:, 8:] = lo_be
        return out

    @staticmethod
    def u128_bytes_to_keys(raw_bytes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decode `(N, 16)` `uint8` big-endian keys back to `(keys_lo, keys_hi)` uint64 arrays."""
        arr = np.require(raw_bytes, dtype=np.uint8, requirements=("C", "A"))
        if arr.ndim != 2 or arr.shape[1] != 16:
            raise ValueError(f"raw_bytes must have shape (N, 16), got {arr.shape}")
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint64)
        hi = np.require(arr[:, :8], requirements=("C", "A")).view(">u8").reshape(n).astype(np.uint64)
        lo = np.require(arr[:, 8:], requirements=("C", "A")).view(">u8").reshape(n).astype(np.uint64)
        return lo, hi

    @classmethod
    def _coerce_u128_endpoint(cls, endpoint: Any, label: str) -> int:
        if isinstance(endpoint, tuple) and len(endpoint) == 2:
            return cls.u128_from_lo_hi(endpoint[0], endpoint[1])
        if isinstance(endpoint, (bytes, bytearray)):
            if len(endpoint) != 16:
                raise ValueError(f"{label} bytes endpoint must have length 16, got {len(endpoint)}")
            return int.from_bytes(endpoint, "big")
        if isinstance(endpoint, memoryview):
            if endpoint.ndim != 1 or endpoint.format != "B" or len(endpoint) != 16:
                raise ValueError(
                    f"{label} memoryview endpoint must be 1D 16-byte uint8, got shape={endpoint.shape}, format={endpoint.format!r}"
                )
            return int.from_bytes(endpoint.tobytes(), "big")
        if isinstance(endpoint, np.ndarray):
            if endpoint.shape != (16,) or endpoint.dtype != np.uint8:
                raise ValueError(
                    f"{label} ndarray endpoint must have shape (16,) and dtype uint8, got shape={endpoint.shape}, dtype={endpoint.dtype}"
                )
            return int.from_bytes(endpoint.tobytes(), "big")
        return _check_int(endpoint, 0, U128_MAX, label)

    @classmethod
    def coalesce_u128_ranges(
        cls,
        ranges: Iterable[tuple[Any, Any]] | tuple[np.ndarray, np.ndarray],
        *,
        max_gap: int = 0,
    ) -> list[tuple[int, int]]:
        """Sort and coalesce inclusive 128-bit `[start, end]` intervals separated by `<= max_gap` keys.

        Accepts either:
        - an iterable of `(start, end)` intervals (each endpoint an `int` or `(lo64, hi64)` tuple), or
        - a `(keys_lo, keys_hi)` pair of 1D `uint64` NumPy arrays (treated as point keys `[k, k]`).
        """
        gap = _check_int(max_gap, 0, U128_MAX, "max_gap")
        normalized: list[tuple[int, int]] = []
        if (
            isinstance(ranges, tuple)
            and len(ranges) == 2
            and isinstance(ranges[0], np.ndarray)
            and isinstance(ranges[1], np.ndarray)
        ):
            for k in cls.keys_to_u128_ints(ranges[0], ranges[1]):
                normalized.append((k, k))
        else:
            for item in ranges:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    raise ValueError("each range must be a 2-tuple (start, end)")
                lo = cls._coerce_u128_endpoint(item[0], "range start")
                hi = cls._coerce_u128_endpoint(item[1], "range end")
                if lo > hi:
                    raise ValueError(f"range start ({lo}) > range end ({hi})")
                normalized.append((lo, hi))

        if not normalized:
            return []
        normalized.sort()
        merged: list[tuple[int, int]] = []
        cur_lo, cur_hi = normalized[0]
        for lo, hi in normalized[1:]:
            if lo <= cur_hi + 1 + gap:
                if hi > cur_hi:
                    cur_hi = hi
            else:
                merged.append((cur_lo, cur_hi))
                cur_lo, cur_hi = lo, hi
        merged.append((cur_lo, cur_hi))
        return merged

    @staticmethod
    def coalesce_byte_ranges(
        offsets: Sequence[int] | np.ndarray,
        record_bytes: int,
        max_gap_bytes: int = 0,
    ) -> list[tuple[int, int, int]]:
        """Coalesce sorted/unsorted record byte offsets into minimal `[start, end, useful_bytes)` GETs."""
        u64_max = (1 << 64) - 1
        rec_b = _check_int(record_bytes, 0, u64_max, "record_bytes")
        gap_b = _check_int(max_gap_bytes, 0, u64_max, "max_gap_bytes")
        vals = sorted(_check_int(o, 0, u64_max, "offset") for o in offsets)
        if not vals or rec_b == 0:
            return []
        if vals[-1] + rec_b > u64_max:
            raise ValueError(
                f"offset ({vals[-1]}) + record_bytes ({rec_b}) exceeds uint64 capacity"
            )
        out: list[tuple[int, int, int]] = []
        cur_start = vals[0]
        cur_end = cur_start + rec_b
        cur_useful = rec_b
        prev_start = cur_start
        for off in vals[1:]:
            if off == prev_start:
                continue
            rec_end = off + rec_b
            if off <= cur_end:
                added = max(0, rec_end - cur_end)
                cur_end = max(cur_end, rec_end)
                cur_useful += added
            elif off - cur_end <= gap_b:
                cur_end = rec_end
                cur_useful += rec_b
            else:
                out.append((cur_start, cur_end, cur_useful))
                cur_start = off
                cur_end = rec_end
                cur_useful = rec_b
            prev_start = off
        out.append((cur_start, cur_end, cur_useful))
        return out

    @classmethod
    def duckdb_range_filter_sql(
        cls,
        ranges: Iterable[tuple[Any, Any]],
        *,
        column: str = "st_key",
        mode: str = "uhugeint",
    ) -> str:
        """Build an injection-safe DuckDB SQL `WHERE` predicate over 128-bit key intervals.

        - `column` is strictly validated as `[A-Za-z_][A-Za-z0-9_]*`.
        - Every endpoint is strictly validated as a non-bool integer in `[0, 2^128 - 1]`.
        - `mode`:
          - `'uhugeint'`: native DuckDB `UHUGEINT` `BETWEEN` predicates.
          - `'blob'`: big-endian 16-byte `BLOB` `BETWEEN` predicates for Parquet
            `FIXED_LEN_BYTE_ARRAY(16)` lexicographic row-group pruning.
          - `'split_u64'`: exact lexicographic `(column_hi, column_lo)` `UBIGINT` predicate.
        """
        if not isinstance(column, str) or _IDENT_RE.fullmatch(column) is None:
            raise ValueError(f"invalid SQL column identifier: {column!r}")
        if mode not in ("uhugeint", "blob", "split_u64"):
            raise ValueError(f"unsupported SQL mode {mode!r}; expected 'uhugeint', 'blob', or 'split_u64'")

        validated: list[tuple[int, int]] = []
        for item in ranges:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("each range must be a 2-tuple (start, end)")
            lo = cls._coerce_u128_endpoint(item[0], "range start")
            hi = cls._coerce_u128_endpoint(item[1], "range end")
            if lo > hi:
                raise ValueError(f"range start ({lo}) > range end ({hi})")
            validated.append((lo, hi))

        if not validated:
            return "FALSE"

        clauses: list[str] = []
        qcol = f'"{column}"'
        if mode == "uhugeint":
            for lo, hi in validated:
                clauses.append(f"({qcol} BETWEEN {lo:d}::UHUGEINT AND {hi:d}::UHUGEINT)")
        elif mode == "blob":
            for lo, hi in validated:
                lo_hex = "".join(f"\\x{b:02x}" for b in lo.to_bytes(16, "big"))
                hi_hex = "".join(f"\\x{b:02x}" for b in hi.to_bytes(16, "big"))
                clauses.append(f"({qcol} BETWEEN '{lo_hex}'::BLOB AND '{hi_hex}'::BLOB)")
        else:
            qhi = f'"{column}_hi"'
            qlo = f'"{column}_lo"'
            for lo, hi in validated:
                lo_l, lo_h = cls.u128_to_lo_hi(lo)
                hi_l, hi_h = cls.u128_to_lo_hi(hi)
                if lo_h == hi_h:
                    clauses.append(
                        f"({qhi} = {lo_h:d}::UBIGINT AND {qlo} BETWEEN {lo_l:d}::UBIGINT AND {hi_l:d}::UBIGINT)"
                    )
                else:
                    clauses.append(
                        f"(({qhi} > {lo_h:d}::UBIGINT OR ({qhi} = {lo_h:d}::UBIGINT AND {qlo} >= {lo_l:d}::UBIGINT))"
                        f" AND ({qhi} < {hi_h:d}::UBIGINT OR ({qhi} = {hi_h:d}::UBIGINT AND {qlo} <= {hi_l:d}::UBIGINT)))"
                    )
        if len(clauses) == 1:
            return clauses[0]
        return f"({' OR '.join(clauses)})"

    @classmethod
    def prune_parquet_row_groups(
        cls,
        row_group_minmax: Sequence[tuple[Any, Any]],
        query_ranges: Sequence[tuple[Any, Any]],
    ) -> list[int]:
        """Return indices of sorted Parquet row groups overlapping any query `[lo, hi]` interval."""
        q_merged = cls.coalesce_u128_ranges(query_ranges, max_gap=0)
        if not q_merged:
            return []
        kept: list[int] = []
        for idx, rg in enumerate(row_group_minmax):
            if not isinstance(rg, (tuple, list)) or len(rg) != 2:
                raise ValueError("each row group stat must be a (min_key, max_key) pair")
            rg_min = cls._coerce_u128_endpoint(rg[0], "row group min")
            rg_max = cls._coerce_u128_endpoint(rg[1], "row group max")
            if rg_min > rg_max:
                raise ValueError(f"row group {idx} has min ({rg_min}) > max ({rg_max})")
            for q_lo, q_hi in q_merged:
                if rg_min <= q_hi and rg_max >= q_lo:
                    kept.append(idx)
                    break
        return kept

    @staticmethod
    def geoparquet_dggs_metadata(
        grid_info: CatalanGridInfo,
        *,
        key_column: str = "st_key",
        geometry_column: str | None = None,
    ) -> dict[str, Any]:
        """Build a GeoParquet 2.0 / DGGS-Parquet metadata block for Catalan A4 + `catalan-st-v1`."""
        if not isinstance(key_column, str) or _IDENT_RE.fullmatch(key_column) is None:
            raise ValueError(f"invalid key_column identifier: {key_column!r}")
        meta: dict[str, Any] = {
            "version": "2.0.0-catalan-dggs",
            "dggs": grid_info.to_dict(),
            "spacetime_index": {
                "schema": "catalan-st-v1",
                "column": key_column,
                "physical_type": "FIXED_LEN_BYTE_ARRAY(16)",
                "byte_order": "big-endian",
                "sorted_row_groups": True,
            },
        }
        if geometry_column is not None:
            if not isinstance(geometry_column, str) or _IDENT_RE.fullmatch(geometry_column) is None:
                raise ValueError(f"invalid geometry_column identifier: {geometry_column!r}")
            meta["primary_column"] = geometry_column
            meta["columns"] = {
                geometry_column: {
                    "encoding": "WKB",
                    "edges": "spherical",
                    "crs": "OGC:CRS84",
                }
            }
        return meta


_REMAP_REQUIRED_FIELDS = {
    "schema",
    "sourceName",
    "targetName",
    "sourceCount",
    "targetCount",
    "overlapCount",
    "sourceAreas",
    "targetAreas",
    "areaUnits",
    "rOffsets",
    "rIndices",
    "rOverlaps",
    "rWeights",
    "pOffsets",
    "pIndices",
    "pWeights",
}
_REMAP_OPTIONAL_FIELDS = {
    "sourceIds",
    "targetIds",
    "sourceCenters",
    "targetCenters",
    "rBalancedOverlaps",
    "maxRowClosureError",
    "maxColClosureError",
}


def _remap_csr_matvec(
    offsets: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    gathered = x[indices]
    if x.ndim == 1:
        weighted = gathered * weights
    else:
        weighted = gathered * weights[:, None]
    n_rows = len(offsets) - 1
    counts = np.diff(offsets)
    if n_rows > 0 and len(weighted) > 0 and np.all(counts > 0):
        return np.add.reduceat(weighted, offsets[:-1], axis=0)
    out = np.zeros((n_rows,) + x.shape[1:], dtype=np.float64)
    if len(weighted) > 0:
        row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), counts)
        np.add.at(out, row_ids, weighted)
    return out


class ConservativeRemapOperator:
    """Host-only validated CSR conservative remapping operator (`catalan-cross-dggs-remap-v1`).

    Loads Rust's exported cross-DGGS remapping JSON with strict schema, closure,
    CSR-transpose, and exact mass-adjoint symmetry (`M_t R == (M_s P)^T`) validation.
    """

    def __init__(self) -> None:
        raise TypeError("construct via ConservativeRemapOperator.from_document or from_json")

    @property
    def source_count(self) -> int:
        return int(len(self.source_areas))

    @property
    def target_count(self) -> int:
        return int(len(self.target_areas))

    @property
    def nnz(self) -> int:
        return int(len(self.r_indices))

    @classmethod
    def from_document(
        cls,
        document: Mapping[str, Any],
        *,
        max_cells: int = 2_000_000,
        max_overlaps: int = 128_000_000,
    ) -> "ConservativeRemapOperator":
        max_cells = _check_int(max_cells, 1, 2**31 - 1, "max_cells")
        max_overlaps = _check_int(max_overlaps, 1, 2**31 - 1, "max_overlaps")
        if not isinstance(document, Mapping):
            raise ValueError("remap document must be a JSON object")
        keys = set(document.keys())
        if not _REMAP_REQUIRED_FIELDS.issubset(keys) or not keys.issubset(
            _REMAP_REQUIRED_FIELDS | _REMAP_OPTIONAL_FIELDS
        ):
            raise ValueError("unsupported or missing remap document fields")
        if document["schema"] != REMAP_SCHEMA:
            raise ValueError(f"unsupported remap schema: {document['schema']!r}")
        if document["areaUnits"] != "steradians":
            raise ValueError(f"unsupported areaUnits: {document['areaUnits']!r}; expected 'steradians'")

        source_name = document["sourceName"]
        target_name = document["targetName"]
        if not isinstance(source_name, str) or not isinstance(target_name, str):
            raise ValueError("sourceName and targetName must be strings")

        n_src = _check_int(document["sourceCount"], 1, max_cells, "sourceCount")
        n_tgt = _check_int(document["targetCount"], 1, max_cells, "targetCount")
        nnz = _check_int(document["overlapCount"], 1, max_overlaps, "overlapCount")

        def _parse_ids(raw_ids: Any, expected_len: int, label: str) -> tuple[int, ...]:
            if not isinstance(raw_ids, (list, tuple)) or len(raw_ids) != expected_len:
                raise ValueError(f"{label} must be a list of length {expected_len}")
            out_ids: list[int] = []
            for item in raw_ids:
                if isinstance(item, str):
                    if not item.isdigit():
                        raise ValueError(f"{label} contains non-integer ID {item!r}")
                    val = int(item, 10)
                else:
                    val = _check_int(item, 0, U128_MAX, label)
                if not 0 <= val <= U128_MAX:
                    raise ValueError(f"{label} ID out of u128 range")
                out_ids.append(val)
            return tuple(out_ids)

        source_ids = (
            _parse_ids(document["sourceIds"], n_src, "sourceIds")
            if "sourceIds" in document
            else tuple(range(n_src))
        )
        target_ids = (
            _parse_ids(document["targetIds"], n_tgt, "targetIds")
            if "targetIds" in document
            else tuple(range(n_tgt))
        )

        source_areas = _to_float64_array(document["sourceAreas"], ndim=1, label="sourceAreas")
        target_areas = _to_float64_array(document["targetAreas"], ndim=1, label="targetAreas")
        if source_areas.shape != (n_src,) or target_areas.shape != (n_tgt,):
            raise ValueError("sourceAreas or targetAreas length does not match cell counts")
        if not np.isfinite(source_areas).all() or np.any(source_areas <= 0.0):
            raise ValueError("sourceAreas must be strictly positive finite values")
        if not np.isfinite(target_areas).all() or np.any(target_areas <= 0.0):
            raise ValueError("targetAreas must be strictly positive finite values")

        def _parse_centers(raw_c: Any, expected_n: int, label: str) -> np.ndarray:
            arr = _to_float64_array(raw_c, ndim=2, label=label)
            if arr.shape != (expected_n, 3):
                raise ValueError(f"{label} shape {arr.shape} != expected ({expected_n}, 3)")
            if not np.isfinite(arr).all():
                raise ValueError(f"{label} must contain only finite values")
            norms = np.linalg.norm(arr, axis=1)
            if not np.allclose(norms, 1.0, atol=1e-6, rtol=0.0):
                raise ValueError(f"{label} must lie on the unit sphere")
            out_c = (arr / norms[:, None]).copy()
            out_c.setflags(write=False)
            return out_c

        source_centers = (
            _parse_centers(document["sourceCenters"], n_src, "sourceCenters")
            if "sourceCenters" in document
            else None
        )
        target_centers = (
            _parse_centers(document["targetCenters"], n_tgt, "targetCenters")
            if "targetCenters" in document
            else None
        )
        src_total = float(np.sum(source_areas))
        tgt_total = float(np.sum(target_areas))
        if abs(src_total - tgt_total) / max(src_total, tgt_total) > 1e-8:
            raise ValueError("sourceAreas and targetAreas total spherical area mismatch")

        r_offsets = _to_uint_1d(document["rOffsets"], np.dtype(np.int64), "rOffsets")
        p_offsets = _to_uint_1d(document["pOffsets"], np.dtype(np.int64), "pOffsets")
        if r_offsets.shape != (n_tgt + 1,) or p_offsets.shape != (n_src + 1,):
            raise ValueError("rOffsets or pOffsets length mismatch")
        if int(r_offsets[0]) != 0 or int(r_offsets[-1]) != nnz:
            raise ValueError("rOffsets must start at 0 and end at overlapCount")
        if int(p_offsets[0]) != 0 or int(p_offsets[-1]) != nnz:
            raise ValueError("pOffsets must start at 0 and end at overlapCount")
        r_counts = np.diff(r_offsets)
        p_counts = np.diff(p_offsets)
        if np.any(r_counts <= 0) or np.any(p_counts <= 0):
            raise ValueError("rOffsets and pOffsets rows must all be strictly non-empty")

        r_indices = _to_uint_1d(document["rIndices"], np.dtype(np.int64), "rIndices")
        p_indices = _to_uint_1d(document["pIndices"], np.dtype(np.int64), "pIndices")
        if r_indices.shape != (nnz,) or p_indices.shape != (nnz,):
            raise ValueError("rIndices or pIndices length does not match overlapCount")
        if np.any(r_indices >= n_src) or np.any(p_indices >= n_tgt):
            raise ValueError("rIndices or pIndices index out of bounds")

        r_rows = np.repeat(np.arange(n_tgt, dtype=np.int64), r_counts)
        p_rows = np.repeat(np.arange(n_src, dtype=np.int64), p_counts)
        if nnz > 1:
            same_r = r_rows[1:] == r_rows[:-1]
            if np.any(r_indices[1:][same_r] <= r_indices[:-1][same_r]):
                raise ValueError("rIndices must be strictly sorted and unique within each target row")
            same_p = p_rows[1:] == p_rows[:-1]
            if np.any(p_indices[1:][same_p] <= p_indices[:-1][same_p]):
                raise ValueError("pIndices must be strictly sorted and unique within each source row")

        r_overlaps = _to_float64_array(document["rOverlaps"], ndim=1, label="rOverlaps")
        r_weights = _to_float64_array(document["rWeights"], ndim=1, label="rWeights")
        p_weights = _to_float64_array(document["pWeights"], ndim=1, label="pWeights")
        if r_overlaps.shape != (nnz,) or r_weights.shape != (nnz,) or p_weights.shape != (nnz,):
            raise ValueError("rOverlaps, rWeights, and pWeights must have length overlapCount")
        for label, arr in (
            ("rOverlaps", r_overlaps),
            ("rWeights", r_weights),
            ("pWeights", p_weights),
        ):
            if not np.isfinite(arr).all() or np.any(arr <= 0.0):
                raise ValueError(f"{label} must contain strictly positive finite values")

        r_balanced: np.ndarray | None = None
        if "rBalancedOverlaps" in document:
            r_balanced = _to_float64_array(
                document["rBalancedOverlaps"], ndim=1, label="rBalancedOverlaps"
            )
            if r_balanced.shape != (nnz,):
                raise ValueError("rBalancedOverlaps length does not match overlapCount")
            if not np.isfinite(r_balanced).all() or np.any(r_balanced <= 0.0):
                raise ValueError("rBalancedOverlaps must contain strictly positive finite values")

        # Validate partition-of-unity row sums for both R and P.
        r_row_sums = np.add.reduceat(r_weights, r_offsets[:-1])
        p_row_sums = np.add.reduceat(p_weights, p_offsets[:-1])
        if not np.allclose(r_row_sums, 1.0, rtol=0.0, atol=1e-8):
            raise ValueError("rWeights rows failed partition-of-unity closure (sum != 1)")
        if not np.allclose(p_row_sums, 1.0, rtol=0.0, atol=1e-8):
            raise ValueError("pWeights rows failed partition-of-unity closure (sum != 1)")

        # Validate exact CSR transpose and mass-adjoint symmetry M_t R == (M_s P)^T.
        r_mass_ov = target_areas[r_rows] * r_weights
        p_mass_ov = source_areas[p_rows] * p_weights
        order = np.argsort(r_indices, kind="stable")
        exp_p_rows = r_indices[order]
        exp_p_cols = r_rows[order]
        exp_p_ov = r_mass_ov[order]
        if not (np.array_equal(p_rows, exp_p_rows) and np.array_equal(p_indices, exp_p_cols)):
            raise ValueError("pOffsets/pIndices is not the exact transpose of rOffsets/rIndices")
        if not np.allclose(p_mass_ov, exp_p_ov, rtol=1e-11, atol=1e-14):
            raise ValueError("rWeights and pWeights violate exact mass-adjoint symmetry M_t R == (M_s P)^T")

        # Validate consistency against rBalancedOverlaps (strict) and raw rOverlaps (closure tolerance).
        if r_balanced is not None:
            if not np.allclose(r_balanced, r_mass_ov, rtol=1e-11, atol=1e-14):
                raise ValueError("rBalancedOverlaps disagrees with targetAreas * rWeights")
            if not np.allclose(r_overlaps, r_balanced, rtol=1e-7, atol=1e-11):
                raise ValueError("rOverlaps disagrees with rBalancedOverlaps beyond closure tolerance")
        else:
            if not np.allclose(r_overlaps, r_mass_ov, rtol=1e-7, atol=1e-11):
                raise ValueError("rOverlaps disagrees with targetAreas * rWeights beyond closure tolerance")

        max_row_err = None
        if "maxRowClosureError" in document:
            v = document["maxRowClosureError"]
            if isinstance(v, (bool, np.bool_)) or not isinstance(
                v, (int, float, np.integer, np.floating)
            ):
                raise ValueError("maxRowClosureError must be a finite non-negative float")
            vf = float(v)
            if not math.isfinite(vf) or vf < 0.0:
                raise ValueError("maxRowClosureError must be a finite non-negative float")
            max_row_err = vf

        max_col_err = None
        if "maxColClosureError" in document:
            v = document["maxColClosureError"]
            if isinstance(v, (bool, np.bool_)) or not isinstance(
                v, (int, float, np.integer, np.floating)
            ):
                raise ValueError("maxColClosureError must be a finite non-negative float")
            vf = float(v)
            if not math.isfinite(vf) or vf < 0.0:
                raise ValueError("maxColClosureError must be a finite non-negative float")
            max_col_err = vf

        obj = object.__new__(cls)
        obj.schema = REMAP_SCHEMA
        obj.source_name = source_name
        obj.target_name = target_name
        obj.source_ids = source_ids
        obj.target_ids = target_ids
        obj.source_areas = source_areas.copy()
        obj.target_areas = target_areas.copy()
        obj.source_centers = source_centers
        obj.target_centers = target_centers
        obj.r_offsets = r_offsets.copy()
        obj.r_indices = r_indices.copy()
        obj.r_overlaps = r_overlaps.copy()
        obj.r_balanced_overlaps = (r_balanced if r_balanced is not None else r_mass_ov).copy()
        obj.r_weights = r_weights.copy()
        obj.p_offsets = p_offsets.copy()
        obj.p_indices = p_indices.copy()
        obj.p_weights = p_weights.copy()
        obj.max_row_closure_error = max_row_err
        obj.max_col_closure_error = max_col_err
        for arr in (
            obj.source_areas,
            obj.target_areas,
            obj.r_offsets,
            obj.r_indices,
            obj.r_overlaps,
            obj.r_balanced_overlaps,
            obj.r_weights,
            obj.p_offsets,
            obj.p_indices,
            obj.p_weights,
        ):
            arr.setflags(write=False)
        return obj

    @classmethod
    def from_json(
        cls,
        path: str | os.PathLike[str],
        **limits: Any,
    ) -> "ConservativeRemapOperator":
        return cls.from_document(json.loads(Path(path).read_text(encoding="utf-8")), **limits)

    def remap_first_order(self, u_src: np.ndarray | Sequence[float]) -> np.ndarray:
        """Apply exact 1st-order area-conservative remapping `target <- source` (`[N_s]` or `[N_s, C]`)."""
        u = _to_float64_array(u_src, ndim=(1, 2), label="u_src")
        if u.shape[0] != self.source_count:
            raise ValueError(f"u_src leading dim {u.shape[0]} != source_count {self.source_count}")
        if not np.isfinite(u).all():
            raise ValueError("u_src must contain only finite values")
        return _remap_csr_matvec(self.r_offsets, self.r_indices, self.r_weights, u)

    def remap_adjoint(self, u_dst: np.ndarray | Sequence[float]) -> np.ndarray:
        """Apply exact mass-adjoint conservative transfer `source <- target` (`[N_t]` or `[N_t, C]`)."""
        u = _to_float64_array(u_dst, ndim=(1, 2), label="u_dst")
        if u.shape[0] != self.target_count:
            raise ValueError(f"u_dst leading dim {u.shape[0]} != target_count {self.target_count}")
        if not np.isfinite(u).all():
            raise ValueError("u_dst must contain only finite values")
        return _remap_csr_matvec(self.p_offsets, self.p_indices, self.p_weights, u)


__all__ = [
    "WGS84_AUTHALIC_RADIUS_M",
    "U128_MAX",
    "REMAP_SCHEMA",
    "DecodedSpacetimeKeys",
    "CachedLatLonRemapper",
    "ConservativeRemapOperator",
    "find_native_ffi_library",
    "latlon_grid_geometry",
    "CatalanNativeBridge",
    "CatalanGridInfo",
    "DuckDBParquetSpacetimeHelper",
]
