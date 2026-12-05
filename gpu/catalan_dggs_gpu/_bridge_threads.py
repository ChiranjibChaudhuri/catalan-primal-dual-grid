"""Thread-count methods of `CatalanNativeBridge` (`set_num_threads`, `num_threads`).

Do not import `catalan_dggs_gpu.interop` at module level: `interop` imports this
module to build the bridge class. Import its helpers inside methods instead.
"""
from __future__ import annotations


class ThreadsBridgeMixin:
    """Thread count of the library's parallel bulk queries.

    The bulk methods (`points_to_zones`, `lonlat_to_zones`, centres, areas)
    split batches of 2,048 items or more across threads; results are
    bit-identical whatever the thread count. The count is a process-wide
    default shared by every bridge that loaded the same library.
    """

    def _bind_feature(self) -> None:
        import ctypes

        self._bind_optional(
            {
                "catalan_set_num_threads": ([ctypes.c_size_t], ctypes.c_int32),
                "catalan_get_num_threads": ([], ctypes.c_size_t),
            }
        )

    def set_num_threads(self, n: int | None) -> None:
        """Set the default thread count; `None` or `0` restores the automatic
        choice (`CATALAN_NUM_THREADS`, else the available parallelism)."""
        import operator

        if n is None:
            count = 0
        else:
            if isinstance(n, bool):
                raise TypeError("n must be an integer or None")
            count = operator.index(n)
            if count < 0:
                raise ValueError("n must be non-negative")
            if count > 2**63 - 1:
                raise ValueError("n is too large")
        fn = self._require_symbol("catalan_set_num_threads")
        self._check_status(int(fn(count)), "catalan_set_num_threads")

    def num_threads(self) -> int:
        """The resolved default thread count (at least 1)."""
        return int(self._require_symbol("catalan_get_num_threads")())
