"""A bounds-checked, read-only model of the mapped memory of a binary.

The search never sees a file format: the adapter (or a test) describes the
binary as address ranges with their bytes and permissions, plus the pointer
size and byte order.  Every read goes through a :class:`ByteReader` over a
``memoryview`` and is checked: a read outside the mapped ranges raises
:class:`ParseError`, never ``IndexError`` or ``struct.error``.
"""

from __future__ import annotations

import bisect
import struct
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, List, Optional, Tuple

from .errors import AnalysisCancelled, ParseError

__all__ = ["ByteReader", "DEFAULT_WINDOW", "Extent", "MAX_ADDRESS", "MemoryImage", "Region", "Span", "merge_spans",
           "split_executable"]

#: Bytes unpacked per step of :meth:`MemoryImage.slots` (cancellation is polled between steps).
DEFAULT_WINDOW = 1 << 20
#: Highest address a region may reach (64-bit address space).
MAX_ADDRESS = 1 << 64

_FORMATS = ((1, "B"), (2, "H"), (4, "I"), (8, "Q"))


class ByteReader:
    """Bounds-checked fixed-size reads from ``view``, which is mapped at address ``base``."""

    __slots__ = ("_view", "base", "end", "order", "ptrsize", "_structs")

    def __init__(self, view: memoryview, base: int = 0, order: str = "<", ptrsize: int = 8) -> None:
        if not isinstance(view, memoryview):
            raise TypeError("ByteReader needs a memoryview")
        if order not in ("<", ">"):
            raise ValueError(f"unknown byte order {order!r}")
        if ptrsize not in (4, 8):
            raise ParseError(f"unsupported pointer size {ptrsize}")
        if not isinstance(base, int) or isinstance(base, bool):
            raise TypeError("the base address must be an int")
        self._view = view.cast("B") if view.format != "B" or view.ndim != 1 else view
        self.base = base
        self.end = base + len(self._view)
        self.order = order
        self.ptrsize = ptrsize
        self._structs = {size: struct.Struct(order + fmt) for size, fmt in _FORMATS}

    def __len__(self) -> int:
        return len(self._view)

    def contains(self, addr: int, size: int = 1) -> bool:
        """``[addr, addr + size)`` lies inside the view."""
        return isinstance(addr, int) and size >= 0 and self.base <= addr and addr + size <= self.end

    def _check(self, addr: int, size: int) -> int:
        if not isinstance(addr, int) or isinstance(addr, bool) or not isinstance(size, int):
            raise TypeError("addresses and sizes are ints")
        if size < 0:
            raise ParseError(f"negative read size {size}", addr if addr >= 0 else None)
        if addr < self.base or addr + size > self.end:
            raise ParseError(f"read of {size} bytes outside the mapped memory", addr if addr >= 0 else None)
        return addr - self.base

    def _unpack(self, addr: int, size: int) -> int:
        offset = self._check(addr, size)
        return self._structs[size].unpack_from(self._view, offset)[0]

    def read(self, addr: int, size: int) -> bytes:
        offset = self._check(addr, size)
        return bytes(self._view[offset:offset + size])

    def u8(self, addr: int) -> int:
        return self._unpack(addr, 1)

    def u16(self, addr: int) -> int:
        return self._unpack(addr, 2)

    def u32(self, addr: int) -> int:
        return self._unpack(addr, 4)

    def u64(self, addr: int) -> int:
        return self._unpack(addr, 8)

    def ptr(self, addr: int) -> int:
        return self._unpack(addr, self.ptrsize)

    def sptr(self, addr: int) -> int:
        """A pointer-sized signed integer (``ptrdiff_t``)."""
        value = self.ptr(addr)
        bits = 8 * self.ptrsize
        return value - (1 << bits) if value >> (bits - 1) else value

    def window(self, addr: int, size: int) -> memoryview:
        """A read-only view of ``size`` bytes at ``addr`` (no copy)."""
        offset = self._check(addr, size)
        return self._view[offset:offset + size]


@dataclass(frozen=True)
class Region:
    """``data`` mapped at ``start`` with its permissions (``name`` is informational)."""

    start: int
    data: bytes
    name: str = ""
    readable: bool = True
    writable: bool = False
    executable: bool = False

    @property
    def end(self) -> int:
        return self.start + len(self.data)

    def __contains__(self, addr: object) -> bool:
        return isinstance(addr, int) and self.start <= addr < self.end


@dataclass(frozen=True)
class Extent:
    """Mapped memory whose bytes were not read: ``[start, end)`` with its permissions only.

    The adapter reads the bytes of the searched data and describes the rest
    of the binary (code, other data) with extents, so the permission checks
    (is a typeinfo or locator pointer mapped, is a slot target executable)
    work without holding every byte of the binary in memory.
    """

    start: int
    end: int
    readable: bool = True
    writable: bool = False
    executable: bool = False


#: ``(start, end, readable, writable, executable)`` of a mapped span.
Span = Tuple[int, int, bool, bool, bool]


def merge_spans(spans: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Sorted ``[lo, hi)`` spans with overlapping and touching ones merged (empty ones are dropped)."""
    merged: List[Tuple[int, int]] = []
    for lo, hi in sorted((lo, hi) for lo, hi in spans if hi > lo):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def split_executable(spans: Iterable[Span], data: Iterable[Tuple[int, int]]) -> List[Span]:
    """``spans`` with the parts of executable spans that lie in ``data`` (data sections) marked not executable.

    Without ``-z separate-code`` (older binutils, most 32-bit ARM and x86
    Linux builds, firmware) ``.rodata`` and ``.eh_frame`` share the R-X
    segment with ``.text``: their bytes are data, never code.  Empty spans are
    dropped.
    """
    cuts = merge_spans(data)
    out: List[Span] = []
    for lo, hi, readable, writable, executable in spans:
        if hi <= lo:
            continue  # empty (or inverted): nothing to map, also when a data section covers it
        position = lo
        if executable:
            for data_lo, data_hi in cuts:
                if data_hi <= position:
                    continue
                if data_lo >= hi:
                    break
                if data_lo > position:
                    out.append((position, data_lo, readable, writable, True))
                cut = min(data_hi, hi)
                out.append((max(data_lo, position), cut, readable, writable, False))
                position = cut
                if position >= hi:
                    break
        if position < hi:
            out.append((position, hi, readable, writable, executable))
    return out


def _clean_extents(extents: Iterable[Extent]) -> Tuple[Extent, ...]:
    """Sorted, non-overlapping extents inside the 64-bit address space (an overlap keeps the earlier one)."""
    valid = []
    for extent in extents:
        if not isinstance(extent, Extent):
            raise TypeError("MemoryImage takes Extent objects as extents")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (extent.start, extent.end)):
            raise TypeError("an extent spans int addresses")
        if 0 <= extent.start < extent.end <= MAX_ADDRESS:
            valid.append(extent)
    kept: List[Extent] = []
    for extent in sorted(valid, key=lambda e: (e.start, -e.end)):
        if kept and extent.start < kept[-1].end:
            if extent.end > kept[-1].end:
                kept.append(Extent(kept[-1].end, extent.end, extent.readable, extent.writable, extent.executable))
            continue
        kept.append(extent)
    return tuple(kept)


class MemoryImage:
    """Non-overlapping regions sorted by address, read with one pointer size and byte order.

    Overlaps are resolved in address order: a region inside an earlier one is
    dropped, and the overlapping start of a region that extends past an
    earlier one is cut off.  Both are listed in :attr:`dropped`, as are
    regions at negative addresses or past the 64-bit address space; empty
    regions are ignored.  ``extents`` describe mapped memory whose bytes were
    not read (see :class:`Extent`): they count for :meth:`is_mapped`,
    :meth:`is_executable` and :meth:`is_writable`, never for reads.
    """

    def __init__(self, regions: Iterable[Region], *, ptrsize: int = 8, big_endian: bool = False,
                 extents: Iterable[Extent] = ()) -> None:
        if ptrsize not in (4, 8):
            raise ParseError(f"unsupported pointer size {ptrsize}")
        kept: List[Region] = []
        dropped: List[Region] = []
        valid = []
        for region in regions:
            if not isinstance(region, Region):
                raise TypeError("MemoryImage takes Region objects")
            if not isinstance(region.start, int) or isinstance(region.start, bool):
                raise TypeError("a region starts at an int address")
            if not region.data:
                continue
            if region.start < 0 or region.end > MAX_ADDRESS:
                dropped.append(region)
                continue
            valid.append(region)
        for region in sorted(valid, key=lambda r: (r.start, -len(r.data))):
            if kept and region.start < kept[-1].end:
                dropped.append(region)
                if region.end > kept[-1].end:
                    cut = kept[-1].end - region.start
                    kept.append(Region(kept[-1].end, bytes(region.data[cut:]), region.name, region.readable,
                                       region.writable, region.executable))
            else:
                kept.append(region)
        self._regions: Tuple[Region, ...] = tuple(kept)
        self._starts: Tuple[int, ...] = tuple(r.start for r in kept)
        self.dropped: Tuple[Region, ...] = tuple(dropped)
        self.ptrsize = ptrsize
        self.big_endian = bool(big_endian)
        self.order = ">" if big_endian else "<"
        # bytes are immutable, so a view of them needs no copy; anything else is frozen first
        self._readers: Tuple[ByteReader, ...] = tuple(
            ByteReader(memoryview(r.data if isinstance(r.data, bytes) else bytes(r.data)), r.start, self.order,
                       ptrsize) for r in kept)
        self._ptr = struct.Struct(self.order + ("Q" if ptrsize == 8 else "I"))
        self._extents: Tuple[Extent, ...] = _clean_extents(extents)
        self._extent_starts: Tuple[int, ...] = tuple(e.start for e in self._extents)

    # ------------------------------------------------------------------ geometry

    @property
    def regions(self) -> Tuple[Region, ...]:
        return self._regions

    @property
    def extents(self) -> Tuple[Extent, ...]:
        return self._extents

    @property
    def start(self) -> int:
        return self._regions[0].start if self._regions else 0

    @property
    def end(self) -> int:
        return self._regions[-1].end if self._regions else 0

    @property
    def size(self) -> int:
        """Total mapped bytes."""
        return sum(len(r.data) for r in self._regions)

    def _index(self, addr: int) -> int:
        if not isinstance(addr, int) or isinstance(addr, bool):
            return -1
        index = bisect.bisect_right(self._starts, addr) - 1
        if index >= 0 and addr < self._regions[index].end:
            return index
        return -1

    def region_at(self, addr: int) -> Optional[Region]:
        """The region that maps ``addr`` (``None`` when it is unmapped)."""
        index = self._index(addr)
        return self._regions[index] if index >= 0 else None

    def reader_at(self, addr: int) -> Optional[ByteReader]:
        index = self._index(addr)
        return self._readers[index] if index >= 0 else None

    def extent_at(self, addr: int) -> Optional[Extent]:
        """The extent (mapped, bytes not read) that holds ``addr``, if any."""
        if not self._extents or not isinstance(addr, int) or isinstance(addr, bool):
            return None
        index = bisect.bisect_right(self._extent_starts, addr) - 1
        if index >= 0 and addr < self._extents[index].end:
            return self._extents[index]
        return None

    def is_mapped(self, addr: int, size: int = 1) -> bool:
        """``[addr, addr + size)`` lies inside one region or one extent."""
        if not isinstance(size, int) or size < 0:
            return False
        region = self.region_at(addr)
        if region is not None and addr + size <= region.end:
            return True
        extent = self.extent_at(addr)
        return extent is not None and addr + size <= extent.end

    def is_executable(self, addr: int) -> bool:
        region = self.region_at(addr)
        if region is not None:
            return region.executable
        extent = self.extent_at(addr)
        return extent is not None and extent.executable

    def is_writable(self, addr: int) -> bool:
        region = self.region_at(addr)
        if region is not None:
            return region.writable
        extent = self.extent_at(addr)
        return extent is not None and extent.writable

    # ------------------------------------------------------------------ reads

    def _reader(self, addr: int, size: int) -> ByteReader:
        reader = self.reader_at(addr)
        if reader is None:
            raise ParseError(f"read of {size} bytes outside the mapped memory",
                             addr if isinstance(addr, int) and addr >= 0 else None)
        return reader

    def read(self, addr: int, size: int) -> bytes:
        """``size`` bytes at ``addr``; the range must lie inside one region."""
        return self._reader(addr, size).read(addr, size)

    def u32(self, addr: int) -> int:
        return self._reader(addr, 4).u32(addr)

    def u64(self, addr: int) -> int:
        return self._reader(addr, 8).u64(addr)

    def ptr(self, addr: int) -> int:
        return self._reader(addr, self.ptrsize).ptr(addr)

    def sptr(self, addr: int) -> int:
        return self._reader(addr, self.ptrsize).sptr(addr)

    def try_ptr(self, addr: int) -> Optional[int]:
        """The pointer at ``addr``, or ``None`` when it is not mapped."""
        reader = self.reader_at(addr)
        if reader is None or not reader.contains(addr, self.ptrsize):
            return None
        return reader.ptr(addr)

    # ------------------------------------------------------------------ iteration

    def slots(self, start: int, end: int, *, window: int = DEFAULT_WINDOW,
              should_cancel: Optional[Callable[[], bool]] = None) -> Iterator[Tuple[int, int]]:
        """``(address, value)`` of every pointer-aligned, mapped slot in ``[start, end)``, in address order.

        The bytes are unpacked with ``struct.iter_unpack`` over windows of
        ``window`` bytes of a ``memoryview``, so no single C-level call covers a
        large region; ``should_cancel`` is polled before every window and
        :class:`AnalysisCancelled` is raised when it returns true.  Unmapped
        gaps simply produce no slots: the caller sees a jump in the address.
        """
        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError("slot ranges are ints")
        size = self.ptrsize
        window = max(size, (int(window) // size) * size)
        first = max(0, bisect.bisect_right(self._starts, start) - 1)
        for index in range(first, len(self._regions)):
            region = self._regions[index]
            if region.start >= end:
                break
            lo = max(start, region.start)
            lo += (-lo) % size
            hi = min(end, region.end)
            if hi - lo < size:
                continue
            reader = self._readers[index]
            count = (hi - lo) // size
            position = lo
            stop = lo + count * size
            while position < stop:
                if should_cancel is not None and should_cancel():
                    raise AnalysisCancelled("cancelled")
                chunk = min(window, stop - position)
                view = reader.window(position, chunk)
                for offset, (value,) in enumerate(self._ptr.iter_unpack(view)):
                    yield position + offset * size, value
                position += chunk
