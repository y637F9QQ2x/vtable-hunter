"""Find runs of code pointers in data and split them into candidate virtual tables.

A *run* is a maximal sequence of consecutive pointer-aligned slots whose
values are code (a known function, an import, a pure-virtual stub or
undiscovered code).  It ends at a null or non-code slot, at an unmapped
address, at the end of a search range and before a later slot that carries a
symbol.  The search reads the data in windows through
:meth:`MemoryImage.slots` and feeds a state machine slot by slot, so the
run state carries across windows and a run never breaks at a window edge.

``split_runs`` then cuts each run where a later slot is referenced by code
or data or named by a virtual table symbol: that is what separates two
MSVC tables laid out back to back without RTTI.

The search keeps at most ``max_total_slots`` code-pointer slots in memory,
packed at 9 bytes each (:class:`~vtable_hunter.core.model.PackedSlots`);
only the slots of candidate tables become :class:`~vtable_hunter.core.model.Slot`
objects, at most ``MAX_TABLE_SLOTS`` of them in the pipeline, so hostile data
made of code pointers cannot grow the result past a fixed budget.
"""

from __future__ import annotations

import bisect
from array import array
from typing import Callable, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .codemap import CodeMap
from .errors import AnalysisCancelled, LimitError, ParseError
from .memory import DEFAULT_WINDOW, MemoryImage
from .model import (CODE, ITANIUM, MAX_VPTR_OFFSET, Anchor, ItaniumHeader, PackedSlots, RefInfo, Run, ScanRange,
                    Slot, TABLE_KINDS, Table)

__all__ = ["EXCLUDED_SECTIONS", "GOT_SECTIONS", "MAX_HEADER_OFFSET", "MAX_RUN_SLOTS", "MAX_TABLE_SLOTS",
           "MAX_TOTAL_SLOTS", "excluded_section", "explicit_run", "find_runs", "got_section", "itanium_header",
           "msvc_locator", "pointer_spans", "ref_queries", "relro_section", "split_runs", "subtract_ranges"]

#: Largest ``|offset_to_top|`` accepted in an Itanium header.
MAX_HEADER_OFFSET = MAX_VPTR_OFFSET
#: Most code-pointer slots one search keeps in memory (all runs together).
MAX_TOTAL_SLOTS = 1 << 22
#: Longest run the pipeline builds before it starts a new one (tables are capped separately, after splitting).
MAX_RUN_SLOTS = 1 << 16
#: Most code-pointer slots of candidate tables made into Slot objects (all tables together).
MAX_TABLE_SLOTS = 1 << 21
#: Most notes about clipped runs or tables (the rest are counted in one note).
_MAX_CLIP_NOTES = 200
#: Slots examined or made into table slots by ``split_runs`` between two cancellation checks.
_SPLIT_POLL = 4096
#: Sections that hold code, import pointers, initializer lists or metadata, never virtual tables.
EXCLUDED_SECTIONS = (
    ".text", "__text", ".plt", ".plt.got", ".plt.sec", "__stubs", "__stub_helper", ".init", ".fini", ".got",
    ".got.plt", "__got", "__la_symbol_ptr", "__nl_symbol_ptr", "__auth_got", "__auth_ptr", ".idata", ".edata",
    ".pdata", ".xdata", ".reloc", ".tls", ".tdata", ".tbss", ".bss", "__bss", "__common", ".eh_frame", ".eh_frame_hdr",
    ".gcc_except_table", ".dynsym", ".dynstr", ".dynamic", ".rela.dyn", ".rela.plt", ".rel.dyn", ".rel.plt",
    ".gnu.hash", ".hash", ".symtab", ".strtab", ".shstrtab", ".init_array", ".fini_array", ".preinit_array", ".ctors",
    ".dtors", "__mod_init_func", "__mod_term_func", "__init_offsets", ".interp", ".note", ".comment", ".debug",
    "extern", ".extern", ".synthetic_builtins", ".crt")
_EXCLUDED_PREFIXES = (".debug", ".note", ".rela", ".rel.", ".gnu.version", ".gnu_debug", ".comment")
#: Sections of import pointers (GOT, Mach-O symbol pointers).
GOT_SECTIONS = (".got", ".got.plt", "__got", "__auth_got", "__nl_symbol_ptr", "__la_symbol_ptr")


def _tail(lowered: str) -> str:
    """The section part of a Mach-O ``__SEGMENT.__section`` name (the name itself otherwise)."""
    return lowered.rsplit(".", 1)[-1] if lowered.startswith("__") and "." in lowered else lowered


def excluded_section(name: str) -> bool:
    """A section that never holds virtual tables (code, imports, initializer arrays, metadata), by its name."""
    lowered = name.lower()
    return lowered in EXCLUDED_SECTIONS or _tail(lowered) in EXCLUDED_SECTIONS or \
        lowered.startswith(_EXCLUDED_PREFIXES)


def relro_section(name: str) -> bool:
    """``.data.rel.ro*``, Mach-O ``__const`` / ``__auth_const``: read-only after relocation."""
    lowered = name.lower()
    return lowered.startswith(".data.rel.ro") or _tail(lowered) in ("__const", "__auth_const")


def got_section(name: str) -> bool:
    """A section of import pointers (GOT, Mach-O symbol pointers), by its name."""
    lowered = name.lower()
    return lowered in GOT_SECTIONS or _tail(lowered) in GOT_SECTIONS


_CODE_INDEX = TABLE_KINDS.index(CODE)


def itanium_header(image: MemoryImage, start: int) -> Optional[ItaniumHeader]:
    """The ``offset_to_top`` / ``typeinfo`` pair in front of ``start``, when it is plausible.

    ``offset_to_top`` must be zero or negative, a multiple of the pointer size
    and at most 16 MiB away; ``typeinfo`` must be null or point to mapped,
    non-executable memory (an RTTI record).
    """
    size = image.ptrsize
    at = start - 2 * size
    if at < 0:
        return None
    reader = image.reader_at(at)
    if reader is None or not reader.contains(at, 2 * size):
        return None
    offset = reader.sptr(at)
    typeinfo = reader.ptr(at + size)
    if offset > 0 or offset % size or -offset > MAX_HEADER_OFFSET:
        return None
    if typeinfo and (not image.is_mapped(typeinfo) or image.is_executable(typeinfo)):
        return None
    return ItaniumHeader(at, offset, typeinfo)


def msvc_locator(image: MemoryImage, start: int) -> int:
    """The non-code data pointer in front of ``start`` (where MSVC puts the RTTI locator), else 0."""
    value = image.try_ptr(start - image.ptrsize) if start >= image.ptrsize else None
    if not value or not image.is_mapped(value) or image.is_executable(value):
        return 0
    return value


class _Builder:
    """The run state machine: slots are fed one at a time, in address order, and packed (see PackedSlots)."""

    def __init__(self, image: MemoryImage, abi: str, max_slots: int, max_runs: int, runs: List[Run],
                 notes: List[str], *, split_long: bool = False, max_total_slots: int = MAX_TOTAL_SLOTS) -> None:
        self.image = image
        self.abi = abi
        self.max_slots = max_slots
        self.max_runs = max_runs
        self.runs = runs
        self.notes = notes
        self.split_long = split_long
        self.max_total_slots = max_total_slots
        self.kept = 0
        self.clip_notes = 0
        self.first = 0
        self.values: List[int] = []
        self.codes = bytearray()
        self.skipping = False
        self.section = ""
        self.kind = ""

    @property
    def current(self) -> bool:
        """A run is being built."""
        return bool(self.values)

    def _clip_note(self, text: str) -> None:
        self.clip_notes += 1
        if self.clip_notes <= _MAX_CLIP_NOTES:
            self.notes.append(text)

    def add(self, address: int, value: int, kind: str, target: int) -> None:
        if self.skipping:
            return
        if len(self.values) >= self.max_slots:
            first = self.first
            self.flush()
            if not self.split_long:
                self._clip_note(f"a run of more than {self.max_slots} code pointers at {first:#x} was clipped to "
                                f"{self.max_slots} slots")
                self.skipping = True
                return
            # a run is not a table: cut it and go on (references and symbols still split the tables)
            self._clip_note(f"a run of more than {self.max_slots} code pointers at {first:#x} was cut into several "
                            "runs")
        if self.kept >= self.max_total_slots:
            raise LimitError(f"stopped after keeping {self.max_total_slots} code-pointer slots (the memory budget "
                             "of one search)")
        if not self.values:
            self.first = address
        self.kept += 1
        self.values.append(value)
        self.codes.append(TABLE_KINDS.index(kind) | (4 if target != value else 0))

    def drop(self) -> None:
        self.values = []
        self.codes = bytearray()

    def flush(self) -> None:
        self.skipping = False
        if not self.values:
            return
        values, codes = self.values, bytes(self.codes)
        self.drop()
        if len(values) < 2 and codes[0] & 3 == _CODE_INDEX:
            self.kept -= 1  # dropped, so it no longer counts against the budget
            return  # one undiscovered-code pointer is no evidence of a table
        start = self.first
        size = self.image.ptrsize
        header = itanium_header(self.image, start) if self.abi == ITANIUM else None
        locator = msvc_locator(self.image, start) if self.abi != ITANIUM else 0
        if len(self.runs) >= self.max_runs:  # only a run that is really left out makes the note
            raise LimitError(f"stopped after {self.max_runs} runs of code pointers")
        slots = PackedSlots(start, size, array("Q", values), codes)
        self.runs.append(Run(start, start + len(values) * size, slots, self.section, self.kind, header, locator))


def _clean_ranges(ranges: Iterable[ScanRange]) -> List[ScanRange]:
    """Sorted ranges with overlaps removed (a slot is searched once)."""
    out: List[ScanRange] = []
    covered = -1
    ranges = list(ranges)
    if not all(isinstance(rng, ScanRange) for rng in ranges):
        raise TypeError("ranges are ScanRange objects")
    for rng in sorted(ranges, key=lambda r: (r.start, r.end)):
        start = max(rng.start, covered)
        if rng.end <= start:
            continue
        out.append(ScanRange(start, rng.end, rng.section, rng.kind))
        covered = rng.end
    return out


def find_runs(image: MemoryImage, ranges: Sequence[ScanRange], codemap: CodeMap, *, abi: str,
              symbol_addresses: Iterable[int] = (), max_slots: int = 4096, max_runs: int = 1 << 20,
              max_scan_slots: int = 1 << 28, max_total_slots: int = MAX_TOTAL_SLOTS, split_long: bool = False,
              window: int = DEFAULT_WINDOW, should_cancel: Optional[Callable[[], bool]] = None,
              notes: Optional[List[str]] = None) -> List[Run]:
    """Every run of code pointers in ``ranges`` (see the module documentation).

    A run longer than ``max_slots`` is clipped there and the rest of it is
    skipped or, with ``split_long``, cut into several runs.  Caps
    (``max_runs``, ``max_scan_slots`` slots read, ``max_total_slots`` slots
    kept) end the search early with a note in ``notes`` instead of an error.
    """
    if max_slots < 1 or max_runs < 1 or max_scan_slots < 1 or max_total_slots < 1:
        raise ValueError("the caps are at least 1")
    notes = notes if notes is not None else []
    symbols: Set[int] = {a for a in symbol_addresses if isinstance(a, int)}
    runs: List[Run] = []
    builder = _Builder(image, abi, max_slots, max_runs, runs, notes, split_long=split_long,
                       max_total_slots=max_total_slots)
    size = image.ptrsize
    scanned = 0
    low = codemap.low - 1
    high = codemap.high
    classify = codemap.classify
    try:
        for rng in _clean_ranges(ranges):
            builder.flush()
            builder.section = rng.section
            builder.kind = rng.kind
            previous = None
            for address, value in image.slots(rng.start, rng.end, window=window, should_cancel=should_cancel):
                scanned += 1
                if scanned > max_scan_slots:
                    raise LimitError(f"stopped after reading {max_scan_slots} pointer slots")
                if previous is not None and address != previous + size:
                    builder.flush()  # an unmapped gap
                previous = address
                if value < low or value > high:
                    if builder.current or builder.skipping:
                        builder.flush()
                    continue
                kind, target = classify(value)
                if kind not in TABLE_KINDS:
                    if builder.current or builder.skipping:
                        builder.flush()
                    continue
                if address in symbols and builder.current:
                    builder.flush()  # a symbol starts a new object
                builder.add(address, value, kind, target)
            builder.flush()
    except LimitError as stop:  # a cap ends the search early: what was found is kept, with a note
        builder.drop()
        notes.append(stop.message)
    if builder.clip_notes > _MAX_CLIP_NOTES:
        notes.append(f"{builder.clip_notes - _MAX_CLIP_NOTES} more runs were clipped or cut")
    return runs


def subtract_ranges(ranges: Iterable[ScanRange], excluded: Iterable[Tuple[int, int]]) -> List[ScanRange]:
    """``ranges`` without the ``[start, end)`` spans of ``excluded`` (malformed spans are ignored)."""
    spans: List[Tuple[int, int]] = []
    for span in excluded:
        if not isinstance(span, tuple) or len(span) != 2:
            continue
        lo, hi = span
        if isinstance(lo, int) and isinstance(hi, int) and not isinstance(lo, bool) and not isinstance(hi, bool) \
                and hi > lo:
            spans.append((lo, hi))
    merged: List[Tuple[int, int]] = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    ends = [hi for _lo, hi in merged]
    out: List[ScanRange] = []
    for rng in ranges:
        if not isinstance(rng, ScanRange):
            raise TypeError("ranges are ScanRange objects")
        start = rng.start
        index = bisect.bisect_right(ends, start)
        while index < len(merged) and merged[index][0] < rng.end:
            lo, hi = merged[index]
            if lo > start:
                out.append(ScanRange(start, lo, rng.section, rng.kind))
            start = max(start, hi)
            index += 1
        if start < rng.end:
            out.append(ScanRange(start, rng.end, rng.section, rng.kind))
    return out


def explicit_run(image: MemoryImage, codemap: CodeMap, start: int, *, abi: str, symbol_addresses: Iterable[int] = (),
                 max_slots: int = 4096, notes: Optional[List[str]] = None) -> Run:
    """The run that starts exactly at ``start`` (Type VTable Here): undiscovered code is accepted from one slot.

    A table that goes on past ``max_slots`` keeps its first ``max_slots``
    slots, with a note in ``notes``.  Raises :class:`ParseError` when
    ``start`` holds no code pointer.
    """
    if not isinstance(start, int) or isinstance(start, bool):
        raise TypeError("the start is an int")
    size = image.ptrsize
    if start < 0 or start % size:
        raise ParseError(f"a table starts at a {size}-byte aligned address", start if start >= 0 else None)
    symbols = {a for a in symbol_addresses if isinstance(a, int)}
    slots: List[Slot] = []
    address = start
    region = image.region_at(start)
    while region is not None and address + size <= region.end and len(slots) < max_slots:
        kind, target = codemap.classify(image.ptr(address))
        if kind not in TABLE_KINDS or (slots and address in symbols):
            break
        slots.append(Slot(address, image.ptr(address), kind, target))
        address += size
    if not slots:
        raise ParseError("no code pointer starts there", start)
    if notes is not None and len(slots) >= max_slots and region is not None and address + size <= region.end \
            and address not in symbols and codemap.classify(image.ptr(address))[0] in TABLE_KINDS:
        notes.append(f"the table at {start:#x} has more than {max_slots} slots; only the first {max_slots} are kept")
    header = itanium_header(image, start) if abi == ITANIUM else None
    locator = msvc_locator(image, start) if abi != ITANIUM else 0
    name = region.name if region is not None else ""
    return Run(start, start + len(slots) * size, tuple(slots), name, "raw", header, locator)


def ref_queries(runs: Iterable[Run]) -> List[Tuple[int, int]]:
    """``(start, byte length)`` per run for one ranged reference query each (the Itanium header included)."""
    out = []
    for run in runs:
        start = run.header.address if run.header is not None else run.start
        out.append((start, run.end - start))
    return out


def _merge_refs(first: RefInfo, second: Optional[RefInfo]) -> RefInfo:
    if second is None:
        return first
    return RefInfo(tuple(sorted(set(first.code_sites) | set(second.code_sites))),
                   tuple(sorted(set(first.data_sources) | set(second.data_sources))),
                   tuple(sorted(set(first.got_sources) | set(second.got_sources))))


def split_runs(runs: Iterable[Run], refs: Mapping[int, RefInfo], anchors: Mapping[int, Anchor], *,
               max_tables: int = 1 << 20, max_slots: Optional[int] = None, notes: Optional[List[str]] = None,
               should_cancel: Optional[Callable[[], bool]] = None,
               max_total_slots: Optional[int] = None) -> List[Table]:
    """Cut every run at the later slots that a reference or an anchor marks as the start of another table.

    ``refs`` maps an address to the references to it; ``anchors`` maps a
    table address (an Itanium anchor's address point) to its anchor.  A table
    longer than ``max_slots`` keeps its first ``max_slots`` slots, with a note;
    the tables hold at most ``max_total_slots`` slots together (a note says
    where the search stopped).  ``should_cancel`` is polled every 64 runs
    and every ``_SPLIT_POLL`` slots examined or made into table slots.
    """
    if max_tables < 1:
        raise ValueError("max_tables is at least 1")
    if max_slots is not None and max_slots < 1:
        raise ValueError("max_slots is at least 1")
    tables: List[Table] = []
    clipped = 0
    made = 0
    work = 0
    empty = RefInfo()
    run_list = runs if isinstance(runs, list) else list(runs)

    def poll() -> None:
        if should_cancel is not None and should_cancel():
            raise AnalysisCancelled("cancelled")

    def clip_summary() -> None:
        """The count of clipped tables past the listed ones (on every return path)."""
        if notes is not None and clipped > _MAX_CLIP_NOTES:
            notes.append(f"{clipped - _MAX_CLIP_NOTES} more tables were clipped")

    def more_after(position: int) -> bool:
        """A run with slots follows ``position`` (so a table cap leaves something out)."""
        return any(len(run_list[later].slots) for later in range(position + 1, len(run_list)))

    for count, run in enumerate(run_list):
        if not count % 64:
            poll()
        length = len(run.slots)
        if not length:
            continue
        size = (run.end - run.start) // length
        cuts: List[Tuple[int, str]] = [(0, "run start")]
        for index in range(1, length):  # the slots are contiguous: their addresses need no Slot objects
            work += 1
            if work >= _SPLIT_POLL:
                work = 0
                poll()
            address = run.start + index * size
            info = refs.get(address)
            if address in anchors:
                cuts.append((index, "symbol"))
            elif info is not None and info.code_sites:
                cuts.append((index, "code reference"))
            elif info is not None and info.data_sources:
                cuts.append((index, "data reference"))
        for number, (index, reason) in enumerate(cuts):
            stop = cuts[number + 1][0] if number + 1 < len(cuts) else length
            address = run.start + index * size
            if max_slots is not None and stop - index > max_slots:
                clipped += 1
                if notes is not None and clipped <= _MAX_CLIP_NOTES:
                    notes.append(f"the table at {address:#x} has {stop - index} slots; only the first {max_slots} "
                                 "are kept")
                stop = index + max_slots
            if max_total_slots is not None and made + stop - index > max_total_slots:
                if notes is not None:
                    notes.append(f"stopped after {len(tables)} candidate tables with {made} slots (the memory budget "
                                 "of one search)")
                clip_summary()
                return tables
            slots: List[Slot] = []
            for part in range(index, stop, _SPLIT_POLL):  # Slot objects are made in polled steps
                end = min(stop, part + _SPLIT_POLL)
                slots.extend(run.slots[part:end])
                work += end - part
                if work >= _SPLIT_POLL:
                    work %= _SPLIT_POLL
                    poll()
            made += stop - index
            info = refs.get(address, empty)
            header = run.header if index == 0 else None
            if header is not None:
                info = _merge_refs(info, refs.get(header.address))
            tables.append(Table(address, address + (stop - index) * size, tuple(slots), run.section, run.kind,
                                header, anchors.get(address), info, reason, run.locator if index == 0 else 0))
            if len(tables) >= max_tables:
                # a note only when the cap leaves a table out: another cut of this run, or another run
                if notes is not None and (number + 1 < len(cuts) or more_after(count)):
                    notes.append(f"stopped after {max_tables} candidate tables (Maximum tables)")
                clip_summary()
                return tables
    clip_summary()
    return tables


def pointer_spans(iat: Iterable[int], crt: Mapping[str, int], ptrsize: int) -> List[Tuple[int, int]]:
    """The import address table slots ``iat`` (merged) and the CRT initializer tables ``crt`` bounds.

    ``crt`` maps ``xc_a``, ``xc_z`` ... ``xt_z`` to the addresses of those
    symbols; a pair whose end precedes its start, or lies more than 1 MiB
    after it, is ignored.
    """
    spans: List[Tuple[int, int]] = []
    for address in sorted(set(iat)):
        if spans and address <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], address + ptrsize))
        else:
            spans.append((address, address + ptrsize))
    for prefix in ("xc", "xi", "xp", "xt"):
        first, last = crt.get(prefix + "_a"), crt.get(prefix + "_z")
        if first is not None and last is not None and first <= last <= first + (1 << 20):
            spans.append((first, last + ptrsize))
    return spans
