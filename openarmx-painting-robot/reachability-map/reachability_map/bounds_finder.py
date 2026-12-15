"""Compatibility exports for bounds finder helpers."""

from .compute.bounds_finder import (
    _find_max_face,
    _find_min_face,
    _tighten_axis,
    find_tight_bounds,
)

__all__ = [
    "find_tight_bounds",
    "_tighten_axis",
    "_find_min_face",
    "_find_max_face",
]
