"""Classify pointer-sized values: known functions, imports, pure-virtual stubs, undiscovered code or anything else."""

from __future__ import annotations

import bisect
from typing import Iterable, List, Mapping, Optional, Tuple

from .model import CODE, EXTERN, FUNC, NULL, OTHER, PURE
from .names import is_pure_virtual

__all__ = ["CodeMap", "MAX_FUNCTIONS"]

#: Most function starts, spans, externs and executable ranges a map keeps (the rest are dropped, see ``truncated``).
MAX_FUNCTIONS = 4_000_000
#: Highest address considered.
_MAX_ADDRESS = (1 << 64) - 1


def _addresses(values: Iterable[object], limit: int) -> Tuple[List[int], bool]:
    out = []
    truncated = False
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _MAX_ADDRESS:
            if len(out) >= limit:
                truncated = True
                break
            out.append(value)
    return out, truncated


def _merge(spans: Iterable[object], limit: int) -> Tuple[Tuple[int, ...], Tuple[int, ...], bool]:
    """Sorted, merged ``[lo, hi)`` spans as two parallel tuples (malformed spans are ignored)."""
    clean = []
    truncated = False
    for span in spans:
        if not isinstance(span, tuple) or len(span) != 2:
            continue
        lo, hi = span
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (lo, hi)):
            continue
        if lo < 0 or hi <= lo or hi > _MAX_ADDRESS + 1:
            continue
        if len(clean) >= limit:
            truncated = True
            break
        clean.append((lo, hi))
    clean.sort()
    los: List[int] = []
    his: List[int] = []
    for lo, hi in clean:
        if his and lo <= his[-1]:
            his[-1] = max(his[-1], hi)
        else:
            los.append(lo)
            his.append(hi)
    return tuple(los), tuple(his), truncated


class CodeMap:
    """What analysis knows about code, normalized and capped.

    ``function_starts``: addresses of known functions; ``function_spans``:
    ``(lowest, highest + 1)`` of each function (the inside of a function is
    never "undiscovered code", which keeps jump tables out); ``exec_ranges``:
    executable ``[start, end)`` ranges; ``externs``: import or extern
    addresses with their names; ``pure``: addresses of local pure-virtual
    stubs; ``alignment``: the instruction alignment; ``thumb``: odd values
    point to Thumb code at ``value - 1``.
    """

    def __init__(self, function_starts: Iterable[int] = (), function_spans: Iterable[Tuple[int, int]] = (),
                 exec_ranges: Iterable[Tuple[int, int]] = (), externs: Optional[Mapping[int, str]] = None, *,
                 pure: Iterable[int] = (), alignment: int = 1, thumb: bool = False) -> None:
        starts, cut_starts = _addresses(function_starts, MAX_FUNCTIONS)
        self._starts = frozenset(starts)
        self._span_lo, self._span_hi, cut_spans = _merge(function_spans, MAX_FUNCTIONS)
        self._exec_lo, self._exec_hi, cut_exec = _merge(exec_ranges, MAX_FUNCTIONS)
        extern_items = []
        cut_externs = False
        for address, name in (externs or {}).items():
            if isinstance(address, int) and not isinstance(address, bool) and 0 <= address <= _MAX_ADDRESS:
                if len(extern_items) >= MAX_FUNCTIONS:
                    cut_externs = True
                    break
                extern_items.append((address, str(name)[:256] if name is not None else ""))
        self._externs = dict(extern_items)
        pure_list, cut_pure = _addresses(pure, MAX_FUNCTIONS)
        self._pure = frozenset(pure_list) | frozenset(a for a, n in extern_items if is_pure_virtual(n))
        self.alignment = alignment if isinstance(alignment, int) and not isinstance(alignment, bool) and \
            1 <= alignment <= 64 else 1
        self.thumb = bool(thumb)
        self.truncated = cut_starts or cut_spans or cut_exec or cut_externs or cut_pure
        bounds = [a for a in (min(self._starts, default=None), min(self._externs, default=None),
                              min(self._pure, default=None)) if a is not None]
        tops = [a for a in (max(self._starts, default=None), max(self._externs, default=None),
                            max(self._pure, default=None)) if a is not None]
        if self._exec_lo:
            bounds.append(self._exec_lo[0])
            tops.append(self._exec_hi[-1] - 1)
        #: ``[low, high]``: no value outside can be code (a quick reject for the search).
        self.low = min(bounds) if bounds else 1
        self.high = max(tops) + 1 if tops else 0

    # ------------------------------------------------------------------ facts

    @property
    def function_count(self) -> int:
        return len(self._starts)

    def is_function(self, address: int) -> bool:
        return address in self._starts

    def is_executable(self, address: int) -> bool:
        index = bisect.bisect_right(self._exec_lo, address) - 1
        return index >= 0 and address < self._exec_hi[index]

    def is_interior(self, address: int) -> bool:
        """``address`` lies inside a known function's span and is not a function start."""
        if address in self._starts:
            return False
        index = bisect.bisect_right(self._span_lo, address) - 1
        return index >= 0 and address < self._span_hi[index]

    def extern_name(self, address: int) -> Optional[str]:
        return self._externs.get(address)

    # ------------------------------------------------------------------ classification

    def _classify_target(self, target: int) -> Optional[str]:
        if target in self._pure:
            return PURE
        if target in self._starts:
            return FUNC
        if target in self._externs:
            return EXTERN
        if target % self.alignment == 0 and self.is_executable(target) and not self.is_interior(target):
            return CODE
        return None

    def classify(self, value: int) -> Tuple[str, int]:
        """``(kind, target)`` of a pointer-sized value; ``target`` is the code address (``value - 1`` for Thumb)."""
        if not isinstance(value, int) or isinstance(value, bool):
            return OTHER, 0
        if value == 0:
            return NULL, 0
        if value < self.low - 1 or value > self.high:
            return OTHER, 0
        target = value - 1 if self.thumb and value & 1 else value
        kind = self._classify_target(target)
        if kind is None:
            return OTHER, 0
        return kind, target
