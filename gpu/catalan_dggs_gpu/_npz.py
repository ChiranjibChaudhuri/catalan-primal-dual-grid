"""Shared hardened single-ZipFile pickle-free NPZ reader (host only).

Opens each archive through a single `zipfile.ZipFile` handle (no TOCTOU reopen),
rejects duplicate or unexpected ZIP member names, bounds uncompressed member
sizes and decompressed stream reads, and validates every NPY header (magic,
version 1.0/2.0/3.0, non-object dtype, C-contiguous order, and shape) BEFORE
allocating or reading array payloads via `np.lib.format.read_array(...,
allow_pickle=False)`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping
import zipfile
import zlib

import numpy as np

_HEADER_OVERHEAD_BYTES = 65_536
# Raised by `zipfile` while opening or reading a damaged member (bad CRC or header,
# corrupt deflate stream, unsupported compression method, encryption flag).
_MEMBER_ERRORS = (zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError, EOFError)


class _BoundedStream:
    """Wrap a ZipExtFile to enforce a hard ceiling on decompressed bytes."""

    __slots__ = ("_raw", "_limit", "_read")

    def __init__(self, raw, limit: int) -> None:
        self._raw = raw
        self._limit = int(limit)
        self._read = 0

    def read(self, size: int = -1) -> bytes:
        remaining = self._limit - self._read
        if size is None or size < 0:
            data = self._raw.read(remaining + 1)
        else:
            data = self._raw.read(min(int(size), remaining + 1))
        self._read += len(data)
        if self._read > self._limit:
            raise ValueError("decompressed archive member exceeds byte cap")
        return data

    def readline(self, size: int = -1) -> bytes:
        remaining = self._limit - self._read
        if size is None or size < 0:
            req = remaining + 1
        else:
            req = min(int(size), remaining + 1)
        data = self._raw.readline(req)
        self._read += len(data)
        if self._read > self._limit:
            raise ValueError("decompressed archive member exceeds byte cap")
        return data


def read_npy_header(src) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Read and validate NPY magic + header for format versions 1.0, 2.0, 3.0."""
    try:
        ver = np.lib.format.read_magic(src)
        if ver == (1, 0):
            return np.lib.format.read_array_header_1_0(src)
        if ver == (2, 0):
            return np.lib.format.read_array_header_2_0(src)
        if ver == (3, 0):
            return np.lib.format._read_array_header(src, version=(3, 0))
    except (ValueError, EOFError, OSError) as exc:
        raise ValueError(f"invalid cached NPY header: {exc}") from exc
    raise ValueError(f"unsupported NPY header version: {ver}")


def _norm_member(name: str) -> str:
    return name if name.endswith(".npy") else f"{name}.npy"


def _strip_npy(name: str) -> str:
    return name[:-4] if name.endswith(".npy") else name


def _spec_max_bytes(spec: Mapping[str, Any], default_bytes: int) -> int:
    if "max_bytes" in spec and spec["max_bytes"] is not None:
        return int(spec["max_bytes"])
    shape = spec.get("shape")
    itemsize = spec.get("itemsize")
    max_itemsize = spec.get("max_itemsize")
    if shape is not None:
        numel = 1
        for dim in shape:
            numel *= int(dim)
        if isinstance(itemsize, int):
            elem_bytes = itemsize
        elif isinstance(itemsize, (tuple, list)) and itemsize:
            elem_bytes = max(int(x) for x in itemsize)
        elif max_itemsize is not None:
            elem_bytes = int(max_itemsize)
        else:
            return int(default_bytes)
        return numel * elem_bytes + _HEADER_OVERHEAD_BYTES
    return int(default_bytes)


def _validate_header(
    name: str,
    shape: tuple[int, ...],
    fortran: bool,
    dtype: np.dtype,
    spec: Mapping[str, Any],
    max_bytes: int,
) -> None:
    if fortran:
        raise ValueError(f"cached array {name} must not be Fortran-ordered")
    if dtype.hasobject or dtype.kind == "O":
        raise ValueError(f"cached array {name} must not contain Python objects")

    kinds = spec.get("kinds")
    if kinds is not None and dtype.kind not in kinds:
        raise ValueError(f"cached array {name} has disallowed dtype kind {dtype.kind!r}")

    itemsize = spec.get("itemsize")
    if itemsize is not None:
        if isinstance(itemsize, int):
            if dtype.itemsize != itemsize:
                raise ValueError(f"cached array {name} itemsize mismatch")
        elif dtype.itemsize not in itemsize:
            raise ValueError(f"cached array {name} itemsize mismatch")

    max_itemsize = spec.get("max_itemsize")
    if max_itemsize is not None and dtype.itemsize > int(max_itemsize):
        raise ValueError(f"cached array {name} itemsize exceeds cap")

    exp_shape = spec.get("shape")
    if exp_shape is not None and shape != tuple(exp_shape):
        raise ValueError(f"cached array {name} shape mismatch")

    exp_ndim = spec.get("ndim")
    if exp_ndim is not None and len(shape) != int(exp_ndim):
        raise ValueError(f"cached array {name} ndim mismatch")

    shape_check = spec.get("shape_check")
    if shape_check is not None and not shape_check(shape):
        raise ValueError(f"cached array {name} shape violates bounds")

    numel = 1
    for dim in shape:
        if dim < 0:
            raise ValueError(f"cached array {name} has negative dimension")
        numel *= int(dim)
    if numel * int(dtype.itemsize) > max_bytes:
        raise ValueError(f"cached array {name} payload exceeds byte cap")


def read_safe_npz(
    path: str | Path,
    *,
    expected_members: set[str] | frozenset[str],
    array_specs: Mapping[str, Mapping[str, Any]] | Callable[[np.ndarray], Mapping[str, Mapping[str, Any]]],
    optional_members: set[str] | frozenset[str] = frozenset(),
    metadata_member: str | None = None,
    max_metadata_bytes: int = 1_048_576,
) -> dict[str, np.ndarray]:
    """Read an NPZ archive safely through one open `zipfile.ZipFile` handle.

    Parameters
    ----------
    path : str | Path
        Path to the `.npz` archive.
    expected_members : set[str] | frozenset[str]
        Required ZIP member names (with or without `.npy` suffix).
    array_specs : Mapping | Callable[[np.ndarray], Mapping]
        Per-member header validation specs (`shape`, `ndim`, `shape_check`,
        `kinds`, `itemsize`, `max_itemsize`, `max_bytes`). When callable,
        `metadata_member` (default `"metadata.npy"`) is validated and read first
        as a scalar Unicode string bounded by `max_metadata_bytes`, and passed
        to `array_specs(meta_arr)` to obtain specs for the remaining members on
        the same open handle.
    optional_members : set[str] | frozenset[str]
        Optional ZIP member names permitted in addition to `expected_members`.
    metadata_member : str | None
        Member name to read first when `array_specs` is callable.
    max_metadata_bytes : int
        Byte ceiling for metadata / default string caps.
    """
    expected_set = {_norm_member(m) for m in expected_members}
    optional_set = {_norm_member(m) for m in optional_members}
    if type(max_metadata_bytes) is not int or max_metadata_bytes < 1:
        raise ValueError("max_metadata_bytes must be a positive int")

    try:
        container_cm = zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("invalid NPZ archive") from exc

    with container_cm as container:
        infos = container.infolist()
        names = [info.filename for info in infos]
        if not optional_set:
            if len(names) != len(expected_set) or set(names) != expected_set:
                raise ValueError("invalid or duplicate cached NPZ archive fields")
        else:
            if len(names) != len(set(names)):
                raise ValueError("duplicate member names in cached NPZ archive")
            name_set = set(names)
            if not expected_set.issubset(name_set) or not name_set.issubset(expected_set | optional_set):
                raise ValueError("missing or unexpected fields in cached NPZ archive")

        info_by_name = {info.filename: info for info in infos}

        def _read_one(member_file: str, spec: Mapping[str, Any]) -> np.ndarray:
            info = info_by_name.get(member_file)
            if info is None:
                raise ValueError(f"missing archive member {member_file}")
            key = _strip_npy(member_file)
            max_bytes = _spec_max_bytes(spec, max_metadata_bytes)
            if info.file_size > max_bytes:
                raise ValueError(f"cached array {key} exceeds byte cap")
            try:
                with container.open(info) as raw:
                    bounded = _BoundedStream(raw, max_bytes)
                    shape, fortran, dtype = read_npy_header(bounded)
            except _MEMBER_ERRORS as exc:
                raise ValueError(f"unreadable archive member {key}: {exc}") from exc
            _validate_header(key, shape, fortran, dtype, spec, max_bytes)
            try:
                with container.open(info) as raw:
                    bounded = _BoundedStream(raw, max_bytes)
                    try:
                        return np.lib.format.read_array(bounded, allow_pickle=False)
                    except (ValueError, EOFError, OSError) as exc:
                        raise ValueError(f"failed reading cached array {key}: {exc}") from exc
            except _MEMBER_ERRORS as exc:
                raise ValueError(f"unreadable archive member {key}: {exc}") from exc

        result: dict[str, np.ndarray] = {}
        remaining = list(names)

        if callable(array_specs):
            meta_file = _norm_member(metadata_member or "metadata.npy")
            if meta_file not in info_by_name:
                raise ValueError(f"missing metadata member {meta_file}")
            meta_spec = {
                "shape": (),
                "kinds": "U",
                "max_itemsize": max_metadata_bytes,
                "max_bytes": max_metadata_bytes,
            }
            meta_arr = _read_one(meta_file, meta_spec)
            result[_strip_npy(meta_file)] = meta_arr
            remaining = [m for m in remaining if m != meta_file]
            resolved = array_specs(meta_arr)
        else:
            resolved = array_specs

        norm_specs = {_norm_member(k): v for k, v in resolved.items()}
        for member_file in remaining:
            spec = norm_specs.get(member_file)
            if spec is None:
                raise ValueError(f"unexpected archive member {member_file}")
            result[_strip_npy(member_file)] = _read_one(member_file, spec)

        return result
