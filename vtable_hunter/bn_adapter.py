"""Binary Ninja glue: gather the facts the core needs from a view, and write the plan back in one undo step."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import binaryninja as bn

from .core.codemap import MAX_FUNCTIONS, CodeMap
from .core.errors import AnalysisCancelled
from .core.hunt import Hunter
from .core.ilwalk import Walker
from .core.memory import Extent, MemoryImage, Region, merge_spans, split_executable
from .core.model import (CODE, CONST, DATA, FILL, FUNC, ITANIUM, MSVC, RAW, RELRO, STATE_EMPTY, STATE_NONE,
                         STATE_OURS, STATE_POINTER, STATE_STRUCT, STATE_USER, SYM_DATA, TYPE_ABSENT, TYPE_EMPTY,
                         TYPE_OTHER, TYPE_OURS, TYPE_STRUCT, CtorCall, ExistingType, HuntOptions, HuntResult, RefInfo,
                         ScanRange, Symbol, Table, TablePlan, VptrStore)
from .core.names import is_default_name, is_pure_virtual, split_scope
from .core.report import merge_comment, name_text
from .core.scan import excluded_section, got_section, relro_section, subtract_ranges
from .undo import _UndoState, _undo_group

__all__ = [
    "ApplyOptions", "ApplySummary", "LOGGER_NAME", "STATE_KEY", "STATE_VERSION", "TAG_ICON", "TAG_TYPE",
    "apply_plan", "code_map", "collect_facts", "collect_refs", "excluded_spans", "existing_types", "function_names",
    "hunt_view", "image_from_view", "load_state", "log", "scan_ranges", "show_message", "show_report", "type_state",
    "ui_enabled", "view_abi", "view_arch", "view_symbols",
]

LOGGER_NAME = "VTable Hunter"
#: The per-view state: the tables and type names this plugin wrote, with a fingerprint of each type.
STATE_KEY = "vtable_hunter.state"
STATE_VERSION = 1
TAG_TYPE = "VTable Hunter"
TAG_ICON = "VT"
#: Most bytes of the binary read for one search (the searched data, the GOT and the table headers).
MAX_IMAGE_BYTES = 256 << 20
#: ... and at most this many times the length of the file (plus 1 MiB), so aliased segments cost nothing extra.
IMAGE_FILE_FACTOR = 2
#: Bytes read per call of ``bv.read`` (cancellation is polled between the calls).
READ_WINDOW = 16 << 20
#: References fetched per ranged query.
MAX_REF_ITEMS = 4096
#: Slots covered by one ranged reference query (a query that returns MAX_REF_ITEMS is split and asked again).
REF_CHUNK_SLOTS = 64
#: Functions whose Medium Level IL is read.
MAX_WALK_FUNCTIONS = 20_000
#: Medium Level IL instructions read per function.
MAX_IL_INSTRUCTIONS = 100_000
#: Calls recorded per function.
MAX_CALLS_PER_FUNCTION = 256
#: Vptr stores recorded per function, and in all (also the most calls recorded in all).
MAX_STORES_PER_FUNCTION = 4096
MAX_STORES = 1 << 20
#: Deepest IL expression evaluated.
MAX_EXPR_DEPTH = 16
#: Entries read back from the stored state.
MAX_STATE_ENTRIES = 1_000_000
MAX_LOGGED_ERRORS = 20
#: The address span read per symbol query (larger for very large views, so there are at most about 4096 queries).
SYMBOL_WINDOW = 1 << 24
#: Pointers the IL walk reads from the view on demand (outside the bytes read up front).
MAX_ON_DEMAND = 65536
#: Data variables examined inside one table before it is written.
MAX_INNER_VARS = 64
#: Items (or slot types) written between two cancellation checks while applying.
SLOT_POLL = 256
#: Slots typed between two progress updates of the table loop.
TYPING_POLL = 1024

Progress = Optional[Callable[[str], None]]
Cancelled = Optional[Callable[[], bool]]
Notes = Optional[List[str]]

#: The bounds of the MSVC CRT initializer and terminator tables (merged into .rdata by the linker).
_CRT_BOUNDS = ("xc_a", "xc_z", "xi_a", "xi_z", "xp_a", "xp_z", "xt_a", "xt_z")


# --------------------------------------------------------------------------- logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def _warn(notes: Notes, text: str) -> None:
    log("warn", text)
    if notes is not None:
        notes.append(text)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


def _check_cancel(cancelled: Cancelled) -> None:
    if cancelled is not None and cancelled():
        raise AnalysisCancelled("cancelled")


# --------------------------------------------------------------------------- view geometry


def view_arch(bv) -> Tuple[int, bool]:
    """``(pointer size, big endian)`` of the view (8 / little endian when unknown)."""
    size = getattr(bv, "address_size", None)
    if size not in (4, 8):
        size = getattr(getattr(bv, "arch", None), "address_size", None)
    if size not in (4, 8):
        size = 8
    return int(size), getattr(bv, "endianness", None) == bn.Endianness.BigEndian


def _arch_name(bv) -> str:
    return str(getattr(getattr(bv, "arch", None), "name", "") or "").lower()


def _code_alignment(bv) -> Tuple[int, bool]:
    """``(instruction alignment, Thumb interworking)`` of the view's architecture."""
    name = _arch_name(bv)
    thumb = name.startswith("thumb") or (name.startswith("arm") and not name.startswith("arm64"))
    alignment = getattr(getattr(bv, "arch", None), "instr_alignment", 1)
    if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment < 1:
        alignment = 1
    return (min(alignment, 2) if thumb else alignment), thumb


def _view_format(bv) -> str:
    for view in (bv, getattr(bv, "parent_view", None)):
        name = str(getattr(view, "view_type", "") or "")
        if name and name.lower() != "raw":
            return name
    return str(getattr(bv, "view_type", "") or "")


def view_abi(bv, msvc_names: int = 0, itanium_names: int = 0) -> str:
    """MSVC for Windows binaries (unless their symbols are Itanium-mangled, as with MinGW), Itanium otherwise."""
    platform = str(getattr(getattr(bv, "platform", None), "name", "") or "").lower()
    windows = _view_format(bv).lower() in ("pe", "coff") or platform.startswith("windows")
    return MSVC if windows and itanium_names <= msvc_names else ITANIUM


def _segment_spans(bv) -> List[Tuple[int, int, bool, bool, bool]]:
    """``(start, end of the file-backed part, readable, writable, executable)`` of every segment.

    A zero-filled ``.bss`` tail holds no tables, so only the file-backed start
    of a segment (its ``data_length``) counts; a view without segments is one
    span.
    """
    spans = []
    for segment in list(getattr(bv, "segments", None) or []):
        start, end = segment.start, segment.end
        length = end - start
        backed = getattr(segment, "data_length", None)
        if isinstance(backed, int) and not isinstance(backed, bool) and 0 <= backed < length:
            length = backed
        spans.append((start, start + max(0, length), bool(getattr(segment, "readable", True)),
                      bool(getattr(segment, "writable", False)), bool(getattr(segment, "executable", False))))
    if not spans:
        spans = [(bv.start, bv.end, True, True, False)]
    return spans


def _data_spans(bv) -> List[Tuple[int, int]]:
    """The merged spans of the data sections: never code, also in an R-X segment (no ``-z separate-code``)."""
    sections = dict(getattr(bv, "sections", None) or {})
    if not sections:
        return []
    semantics = bn.SectionSemantics
    data_kinds = (semantics.ReadOnlyDataSectionSemantics, semantics.ReadWriteDataSectionSemantics)
    spans = [(section.start, section.end) for section in sections.values()
             if getattr(section, "semantics", None) in data_kinds]
    spans += [(rng.start, rng.end) for rng in scan_ranges(bv, True)]
    return merge_spans(spans)


def _file_length(bv) -> Optional[int]:
    """The length of the file behind ``bv`` (its raw parent view), when known."""
    for view in (getattr(bv, "parent_view", None), bv):
        if view is None:
            continue
        try:
            length = len(view)
        except Exception:  # a view without a length
            continue
        if isinstance(length, int) and not isinstance(length, bool) and length > 0:
            return length
    return None


def _read_span(bv, start: int, length: int, cancelled: Cancelled) -> bytes:
    """``length`` bytes at ``start``, read in windows of READ_WINDOW bytes (fewer when the view ends early)."""
    chunks: List[bytes] = []
    position, end = start, start + length
    while position < end:
        _check_cancel(cancelled)
        size = min(READ_WINDOW, end - position)
        data = bytes(bv.read(position, size) or b"")
        chunks.append(data)
        if len(data) < size:
            break
        position += size
    return b"".join(chunks)


def image_from_view(bv, max_bytes: int = MAX_IMAGE_BYTES, *, wanted: Optional[Sequence[Tuple[int, int]]] = None,
                    notes: Optional[List[str]] = None, progress: Progress = None,
                    cancelled: Cancelled = None) -> MemoryImage:
    """The file-backed memory of ``bv`` as a :class:`MemoryImage`.

    Every readable segment is mapped (see :func:`_segment_spans`), its data
    sections not executable (:func:`_data_spans`).  Without
    ``wanted`` all of its bytes are read; with ``wanted`` only the bytes of
    those ``[start, end)`` spans are, and the rest of the binary is described
    by permission-only extents.  At most ``max_bytes`` bytes, and at most
    twice the length of the file plus 1 MiB, are read, in windows, with
    cancellation polled between the reads; a span over the budget is not
    read, with a warning and a note.
    """
    ptrsize, big_endian = view_arch(bv)
    spans = split_executable(_segment_spans(bv), _data_spans(bv))
    file_length = _file_length(bv)
    budget = max_bytes if file_length is None else min(max_bytes, IMAGE_FILE_FACTOR * file_length + (1 << 20))
    extents = [Extent(lo, hi, True, writable, executable) for lo, hi, readable, writable, executable in spans
               if readable and hi > lo]
    wanted_spans = None if wanted is None else merge_spans((lo, hi) for lo, hi in wanted)
    pieces: List[Tuple[int, int, bool, bool]] = []
    for lo, hi, readable, writable, executable in spans:
        if not readable or hi <= lo:
            continue
        if wanted_spans is None:
            pieces.append((lo, hi, writable, executable))
            continue
        for want_lo, want_hi in wanted_spans:
            start, end = max(lo, want_lo), min(hi, want_hi)
            if start < end:
                pieces.append((start, end, writable, executable))
    regions: List[Region] = []
    total = 0
    for index, (lo, hi, writable, executable) in enumerate(pieces):
        length = hi - lo
        if total + length > budget:
            text = (f"the memory to search is larger than {budget:#x} bytes; the {length:#x} bytes at {lo:#x} "
                    "are not searched")
            log("warn", text)
            if notes is not None:
                notes.append(text)
            continue
        if progress is not None and len(pieces) > 1:
            progress(f"Reading memory ({index + 1}/{len(pieces)})")
        data = _read_span(bv, lo, length, cancelled)
        total += len(data)
        regions.append(Region(lo, data, "", True, writable, executable))
    return MemoryImage(regions, ptrsize=ptrsize, big_endian=big_endian, extents=extents)


def _segment_flags(bv, address: int) -> Tuple[bool, bool]:
    for segment in getattr(bv, "segments", None) or []:
        if segment.start <= address < segment.end:
            return bool(getattr(segment, "writable", False)), bool(getattr(segment, "executable", False))
    return False, False


def scan_ranges(bv, writable: bool = False) -> List[ScanRange]:
    """The data sections to search.

    Read-only data and RELRO sections (``.rdata``, ``.rodata``,
    ``.data.rel.ro``, ``__const``) are searched; writable data only when
    ``writable``.  Code, GOT/IAT, initializer arrays and metadata sections
    are never searched.  A view without sections (raw firmware) is searched
    through its non-executable segments, or every segment when all of them
    are executable.
    """
    sections = dict(getattr(bv, "sections", None) or {})
    out: List[ScanRange] = []
    semantics = bn.SectionSemantics
    for name, section in sorted(sections.items(), key=lambda item: (item[1].start, str(item[0]))):
        text = str(name)
        kind_of = getattr(section, "semantics", semantics.DefaultSectionSemantics)
        if kind_of in (semantics.ReadOnlyCodeSectionSemantics, semantics.ExternalSectionSemantics):
            continue
        if excluded_section(text) or section.end <= section.start:
            continue
        seg_writable, seg_executable = _segment_flags(bv, section.start)
        if relro_section(text):
            kind = RELRO
        elif kind_of == semantics.ReadOnlyDataSectionSemantics:
            kind = CONST
        elif kind_of == semantics.ReadWriteDataSectionSemantics:
            kind = DATA
        elif seg_executable:
            continue  # a section of an executable segment with no data semantics: code
        else:
            kind = DATA if seg_writable else CONST
        if kind == DATA and not writable:
            continue
        out.append(ScanRange(section.start, section.end, text, kind))
    if sections:
        return out
    segments = [s for s in getattr(bv, "segments", None) or [] if getattr(s, "readable", True)]
    data = [s for s in segments if not getattr(s, "executable", False)]
    return [ScanRange(s.start, s.end, f"segment_{s.start:x}", RAW) for s in (data or segments) if s.end > s.start]


def _got_ranges(bv) -> List[Tuple[int, int]]:
    sections = dict(getattr(bv, "sections", None) or {})
    return [(s.start, s.end) for name, s in sections.items() if got_section(str(name))]


def _in_ranges(ranges: Sequence[Tuple[int, int]], address: int) -> bool:
    return any(lo <= address < hi for lo, hi in ranges)


# --------------------------------------------------------------------------- symbols and code


def _symbol_spans(bv) -> List[Tuple[int, int]]:
    """The address spans of the segments and sections, merged (where symbols are read from)."""
    spans = []
    items = list(getattr(bv, "segments", None) or []) + list(dict(getattr(bv, "sections", None) or {}).values())
    for item in items:
        lo, hi = getattr(item, "start", None), getattr(item, "end", None)
        if isinstance(lo, int) and isinstance(hi, int) and hi > lo:
            spans.append((lo, hi))
    return merge_spans(spans)


def _all_symbols(bv, cancelled: Cancelled = None) -> Iterator:
    """Every symbol of the view, read one address window at a time (cancellation is polled between windows)."""
    getter = getattr(bv, "get_symbols", None)
    yielded = False
    if callable(getter):
        try:
            spans = _symbol_spans(bv)
            if spans:
                window = max(SYMBOL_WINDOW, -(-sum(hi - lo for lo, hi in spans) // 4096))
                for lo, hi in spans:
                    for start in range(lo, hi, window):
                        _check_cancel(cancelled)
                        for symbol in getter(start, min(window, hi - start)):
                            yielded = True
                            yield symbol
            else:
                for symbol in getter():
                    yielded = True
                    yield symbol
            return
        except AnalysisCancelled:
            raise
        except Exception as exc:  # an API difference: fall back to the name dictionary
            log("debug", f"get_symbols failed: {exc}")
            if yielded:
                return
    for symbols in dict(getattr(bv, "symbols", None) or {}).values():
        yield from (symbols if isinstance(symbols, list) else [symbols])


@dataclass
class SymbolFacts:
    symbols: List[Symbol] = field(default_factory=list)
    externs: Dict[int, str] = field(default_factory=dict)
    pure: List[int] = field(default_factory=list)
    msvc_names: int = 0
    itanium_names: int = 0
    #: Import address table slots (they hold import pointers, never virtual tables).
    iat: List[int] = field(default_factory=list)
    #: ``xc_a`` ... ``xt_z``: the bounds of the MSVC CRT initializer and terminator tables.
    crt: Dict[str, int] = field(default_factory=dict)


def view_symbols(bv, *, cancelled: Cancelled = None, notes: Notes = None) -> SymbolFacts:
    """Data symbols (anchors and run boundaries), import and extern names, local pure-virtual stubs, IAT slots."""
    facts = SymbolFacts()
    kinds = bn.SymbolType
    for count, symbol in enumerate(_all_symbols(bv, cancelled)):
        if not count % 8192:
            _check_cancel(cancelled)
        if count >= MAX_FUNCTIONS:
            _warn(notes, f"only the first {MAX_FUNCTIONS} symbols are read")
            break
        address = getattr(symbol, "address", None)
        if not isinstance(address, int):
            continue
        kind = getattr(symbol, "type", None)
        raw = str(getattr(symbol, "raw_name", "") or getattr(symbol, "name", "") or "")
        full = str(getattr(symbol, "full_name", "") or raw)
        short = str(getattr(symbol, "short_name", "") or full)
        if raw.startswith("?"):
            facts.msvc_names += 1
        elif raw.startswith(("_Z", "__Z")):
            facts.itanium_names += 1
        if kind == kinds.DataSymbol:
            facts.symbols.append(Symbol(address, full[:4096], raw[:4096], SYM_DATA))
            bound = raw[:16].lstrip("_")
            if bound in _CRT_BOUNDS:
                facts.crt[bound] = address
        elif kind == kinds.ImportAddressSymbol:
            facts.iat.append(address)
        elif kind in (kinds.ExternalSymbol, kinds.ImportedFunctionSymbol):
            facts.externs[address] = short[:256]
        elif kind in (kinds.FunctionSymbol, kinds.LibraryFunctionSymbol):
            if is_pure_virtual(raw) or is_pure_virtual(short):
                facts.pure.append(address)
    return facts


def excluded_spans(facts: SymbolFacts, ptrsize: int) -> List[Tuple[int, int]]:
    """Spans that hold pointers but never tables: import address table slots and the CRT initializer tables.

    The linker merges both into ``.rdata`` in PE files, where no section name
    tells them apart; their symbols (an import address symbol on every IAT
    slot, ``__xc_a`` to ``__xt_z`` from a PDB) do.
    """
    spans: List[Tuple[int, int]] = []
    for address in sorted(set(facts.iat)):
        if spans and address <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], address + ptrsize))
        else:
            spans.append((address, address + ptrsize))
    for prefix in ("xc", "xi", "xp", "xt"):
        first, last = facts.crt.get(prefix + "_a"), facts.crt.get(prefix + "_z")
        if first is not None and last is not None and first <= last <= first + (1 << 20):
            spans.append((first, last + ptrsize))
    return spans


def code_map(bv, facts: SymbolFacts, *, progress: Progress = None, cancelled: Cancelled = None,
             notes: Notes = None) -> CodeMap:
    """Function starts and spans, executable segments, imports and pure-virtual stubs of the view."""
    starts: List[int] = []
    spans: List[Tuple[int, int]] = []
    functions = getattr(bv, "functions", None) or []
    for count, func in enumerate(functions):
        if not count % 4096:
            _check_cancel(cancelled)
            if progress is not None and count:
                progress(f"Reading functions ({count})")
        if count >= MAX_FUNCTIONS:
            _warn(notes, f"only the first {MAX_FUNCTIONS} functions are used")
            break
        start = func.start
        starts.append(start)
        try:
            ranges = list(func.address_ranges)
            spans.extend((r.start, r.end) for r in ranges)
            if not ranges:
                spans.append((func.lowest_address, func.highest_address + 1))
        except Exception:  # an older API without address ranges
            try:
                spans.append((func.lowest_address, func.highest_address + 1))
            except Exception as exc:
                log("debug", f"no address range for the function at {start:#x}: {exc}")
    executable = [(s.start, s.end) for s in getattr(bv, "segments", None) or [] if getattr(s, "executable", False)]
    data = _data_spans(bv)
    if data:
        kept = subtract_ranges([ScanRange(lo, hi, "", RAW) for lo, hi in executable if hi >= lo], data)
        executable = [(rng.start, rng.end) for rng in kept]
    alignment, thumb = _code_alignment(bv)
    return CodeMap(starts, spans, executable, facts.externs, pure=facts.pure, alignment=alignment, thumb=thumb)


# --------------------------------------------------------------------------- references


def _refs_between(bv, lo: int, hi: int, got: Sequence[Tuple[int, int]], code: Dict[int, Set[Tuple[int, int]]],
                  data: Dict[int, Set[int]], via_got: Dict[int, Set[int]]) -> bool:
    """Collect the code and data references to ``[lo, hi)``; True when a query returned MAX_REF_ITEMS items."""
    full = False
    seen = 0
    for ref in bv.get_code_refs(lo, hi - lo, max_items=MAX_REF_ITEMS):
        seen += 1
        func = getattr(ref, "function", None)
        site = ref.address
        for target in bv.get_code_refs_from(site, func, getattr(ref, "arch", None)):
            if lo <= target < hi:
                code.setdefault(target, set()).add((site, func.start if func is not None else 0))
    full = full or seen >= MAX_REF_ITEMS
    seen = 0
    for source in bv.get_data_refs(lo, hi - lo, max_items=MAX_REF_ITEMS):
        seen += 1
        for target in bv.get_data_refs_from(source):
            if lo <= target < hi:
                data.setdefault(target, set()).add(source)
                if _in_ranges(got, source):
                    via_got.setdefault(target, set()).add(source)
    return full or seen >= MAX_REF_ITEMS


def collect_refs(bv, queries: Iterable[Tuple[int, int]], *, progress: Progress = None, cancelled: Cancelled = None,
                 notes: Optional[List[str]] = None) -> Dict[int, RefInfo]:
    """Code and data references to every slot of the queried runs.

    Each run is asked in chunks of REF_CHUNK_SLOTS slots; a chunk whose
    query returns MAX_REF_ITEMS references is split in two and asked again,
    down to one slot, so a busy table cannot hide the references to the
    tables after it.  A slot that alone has more references is noted.
    """
    got = _got_ranges(bv)
    ptrsize = view_arch(bv)[0]
    chunk = REF_CHUNK_SLOTS * ptrsize
    code: Dict[int, Set[Tuple[int, int]]] = {}
    data: Dict[int, Set[int]] = {}
    via_got: Dict[int, Set[int]] = {}
    queries = list(queries)
    asked = 0
    truncated = unread = 0
    for count, (start, length) in enumerate(queries):
        if not count % 64:
            _check_cancel(cancelled)
            if progress is not None and count:
                progress(f"Reading references ({count}/{len(queries)} runs)")
        end = start + length
        pending = [(lo, min(lo + chunk, end)) for lo in range(start, end, chunk)]
        pending.reverse()
        while pending:
            lo, hi = pending.pop()
            asked += 1
            if not asked % 256:
                _check_cancel(cancelled)
            try:
                full = _refs_between(bv, lo, hi, got, code, data, via_got)
            except AnalysisCancelled:
                raise
            except Exception as exc:  # one unreadable range must not stop the search
                log("debug", f"references to {lo:#x} not read: {exc}")
                unread += 1
                continue
            if not full:
                continue
            middle = lo + max(1, (hi - lo) // (2 * ptrsize)) * ptrsize
            if hi - lo > ptrsize and lo < middle < hi:
                pending += [(middle, hi), (lo, middle)]
            else:
                truncated += 1
    if truncated and notes is not None:
        notes.append(f"{truncated} table slots have more than {MAX_REF_ITEMS} references; only the first "
                     f"{MAX_REF_ITEMS} of each were read")
    if unread:
        _warn(notes, f"references to {unread} table slot ranges could not be read")
    out: Dict[int, RefInfo] = {}
    for address in set(code) | set(data):
        out[address] = RefInfo(tuple(sorted(code.get(address, ()))), tuple(sorted(data.get(address, ()))),
                               tuple(sorted(via_got.get(address, ()))))
    return out


# --------------------------------------------------------------------------- Medium Level IL evidence


class _Loader:
    """Pointers the IL walk folds: from the image, else read from the view on demand (cached and capped).

    Only the GOT and mapped memory that is not writable are read: a value
    there is what the code loads at run time.
    """

    def __init__(self, bv, image: MemoryImage, got: Sequence[Tuple[int, int]]) -> None:
        self.bv = bv
        self.image = image
        self.got = got
        self.cache: Dict[int, Optional[int]] = {}
        self.refused = 0
        self.format = struct.Struct(image.order + ("Q" if image.ptrsize == 8 else "I"))

    def load(self, address: int) -> Optional[int]:
        image = self.image
        if not (_in_ranges(self.got, address) or (image.is_mapped(address, image.ptrsize) and
                                                   not image.is_writable(address))):
            return None
        value = image.try_ptr(address)
        if value is not None:
            return value
        if address in self.cache:
            return self.cache[address]
        if len(self.cache) >= MAX_ON_DEMAND:
            self.refused += 1
            return None
        try:
            data = bytes(self.bv.read(address, image.ptrsize) or b"")
        except Exception:  # an unreadable address is no pointer
            data = b""
        found = self.format.unpack(data)[0] if len(data) == image.ptrsize else None
        self.cache[address] = found
        return found


def _functions_to_walk(bv, tables: Sequence[Table], *, cancelled: Cancelled = None, notes: Notes = None) -> List[int]:
    starts: Set[int] = set()
    unread = 0
    for count, table in enumerate(tables):
        if not count % 256:
            _check_cancel(cancelled)
        starts.update(function for _site, function in table.refs.code_sites if function)
        for source in table.refs.got_sources:
            try:
                for ref in bv.get_code_refs(source, None, max_items=MAX_REF_ITEMS):
                    func = getattr(ref, "function", None)
                    if func is not None:
                        starts.add(func.start)
            except Exception as exc:
                log("debug", f"references to the GOT entry {source:#x} not read: {exc}")
                unread += 1
    if unread:
        _warn(notes, f"code references to {unread} GOT entries could not be read")
    return sorted(starts)


def collect_facts(bv, tables: Sequence[Table], image: MemoryImage, *, progress: Progress = None,
                  cancelled: Cancelled = None) -> Tuple[List[VptrStore], List[CtorCall], List[str]]:
    """The vptr stores and calls in the Medium Level IL of every function that references a table."""
    targets = {table.address for table in tables}
    got = _got_ranges(bv)
    loader = _Loader(bv, image, got)
    notes: List[str] = []
    order = _functions_to_walk(bv, tables, cancelled=cancelled, notes=notes)
    if len(order) > MAX_WALK_FUNCTIONS:
        notes.append(f"only the first {MAX_WALK_FUNCTIONS} of {len(order)} functions that reference tables were "
                     "read for vptr stores")
        order = order[:MAX_WALK_FUNCTIONS]
    stores: List[VptrStore] = []
    calls: List[CtorCall] = []
    clipped = 0
    crowded = 0
    unreadable = calls_left = 0
    for count, start in enumerate(order):
        _check_cancel(cancelled)
        if progress is not None and not count % 64:
            progress(f"Reading constructors ({count}/{len(order)} functions)")
        if len(stores) >= MAX_STORES or len(calls) >= MAX_STORES:
            notes.append(f"stopped reading the IL after {MAX_STORES} vptr stores or calls ({count} of {len(order)} "
                         "functions were read)")
            break
        func = bv.get_function_at(start)
        if func is None:
            continue
        try:
            mlil = func.mlil
            if mlil is None:
                continue
            try:
                parameters = list(func.parameter_vars)
            except Exception as exc:  # no parameters known
                log("debug", f"no parameters for {start:#x}: {exc}")
                parameters = []
            walker = Walker(start, parameters, targets, image.ptrsize, loader.load, should_cancel=cancelled,
                            max_instructions=MAX_IL_INSTRUCTIONS, max_calls=MAX_CALLS_PER_FUNCTION,
                            max_stores=MAX_STORES_PER_FUNCTION, max_depth=MAX_EXPR_DEPTH)
            found, called, truncated = walker.walk(mlil.instructions)
        except AnalysisCancelled:
            raise
        except Exception as exc:  # IL the core cannot describe: skip the function
            log("debug", f"the IL of {start:#x} was not read: {exc}")
            unreadable += 1
            continue
        clipped += truncated
        crowded += walker.clipped
        calls_left += walker.calls_clipped
        stores.extend(found[:MAX_STORES - len(stores)])
        calls.extend(called[:MAX_STORES - len(calls)])
    if clipped:
        notes.append(f"{clipped} functions have more than {MAX_IL_INSTRUCTIONS} IL instructions; only their start "
                     "was read")
    if crowded:
        notes.append(f"{crowded} functions store table addresses more than {MAX_STORES_PER_FUNCTION} times; only "
                     "the first stores were read")
    if calls_left:
        _warn(notes, f"at least {calls_left} calls past {MAX_CALLS_PER_FUNCTION} per function were not read")
    if unreadable:
        _warn(notes, f"the IL of {unreadable} functions could not be read")
    if loader.refused:
        _warn(notes, f"at least {loader.refused} IL loads were not read (cap {MAX_ON_DEMAND})")
    return stores, calls, notes


# --------------------------------------------------------------------------- what the view holds


def _type_class(type_obj) -> object:
    return getattr(type_obj, "type_class", None)


def _components(name) -> Tuple[str, ...]:
    parts = getattr(name, "name", None)
    if isinstance(parts, (list, tuple)):
        return tuple(str(part) for part in parts)
    text = str(name)
    return tuple(text.split("::")) if text else ()


def _members(type_obj) -> int:
    try:
        return len(list(getattr(type_obj, "members", None) or []))
    except Exception:
        return 0


def _is_vtable_name(name: Tuple[str, ...]) -> bool:
    return len(name) >= 2 and name[-1].startswith("VTable")


def _fingerprint(type_obj) -> str:
    """A short digest of a structure's width and member offsets and names ("" when it cannot be read)."""
    try:
        members = [(int(m.offset), str(m.name)) for m in (getattr(type_obj, "members", None) or [])]
        width = int(getattr(type_obj, "width", 0) or 0)
    except Exception:  # an unreadable type matches nothing
        return ""
    text = f"{width}|" + ";".join(f"{offset}:{name}" for offset, name in members)
    return hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=12).hexdigest()


class _Ownership:
    """The types an earlier run defined, recognized by name AND by an unchanged definition.

    A type of that name that the user extended, or defined anew after an
    Undo, no longer matches the fingerprint stored with the name, so it is
    treated like anybody else's type: kept.  (A state without fingerprints,
    as written by hand, is trusted by name.)
    """

    def __init__(self, state: Mapping[str, object]) -> None:
        names = state.get("types", ()) if isinstance(state, Mapping) else ()
        self.names: Set[str] = {name for name in (names or ()) if isinstance(name, str)}  # type: ignore[union-attr]
        prints = state.get("fingerprints") if isinstance(state, Mapping) else None
        self.prints: Optional[Dict[str, str]] = dict(prints) if isinstance(prints, dict) else None

    def owns(self, name: str, type_obj) -> bool:
        if name not in self.names:
            return False
        if self.prints is None:
            return True
        expected = self.prints.get(name)
        return bool(expected) and expected == _fingerprint(type_obj)


def _ownership(state) -> _Ownership:
    return state if isinstance(state, _Ownership) else _Ownership(state if isinstance(state, Mapping) else
                                                                  {"types": list(state or ())})


def _structure_of(bv, type_obj) -> Tuple[Optional[object], Tuple[str, ...]]:
    """The structure ``type_obj`` is or names (``None`` when it is neither), and the name it is referenced by."""
    name: Tuple[str, ...] = ()
    target = type_obj
    if _type_class(type_obj) == bn.TypeClass.NamedTypeReferenceClass:
        name = _components(type_obj.name)
        target = bv.get_type_by_name(type_obj.name)
    if target is not None and _type_class(target) == bn.TypeClass.StructureTypeClass:
        return target, name
    return None, name


def _width(bv, type_obj) -> int:
    try:
        structure, _name = _structure_of(bv, type_obj)
        width = getattr(structure if structure is not None else type_obj, "width", 0)
        return int(width) if isinstance(width, int) and width > 0 else 0
    except Exception:  # an unreadable type covers nothing
        return 0


def _guarding(bv, var, ours: _Ownership) -> Optional[ExistingType]:
    """The kept state that a data variable (other than an analysis-made non-structure) imposes, else None."""
    try:
        structure, name = _structure_of(bv, var.type)
    except Exception:  # an unreadable type: keep it
        return ExistingType(0, STATE_USER)
    if structure is not None and _members(structure):
        owned = bool(name) and ours.owns("::".join(name), structure)
        return ExistingType(0, STATE_OURS if owned else STATE_STRUCT, name, _members(structure))
    if not getattr(var, "auto_discovered", False):
        return ExistingType(0, STATE_USER, name)
    return None


def _covering_var(bv, address: int) -> Tuple[Optional[object], bool]:
    """The data variable at ``address``, or one that starts before it and covers it (then True)."""
    try:
        var = bv.get_data_var_at(address)
    except Exception:
        var = None
    if var is not None:
        start = getattr(var, "address", address)
        return var, isinstance(start, int) and start != address
    finder = getattr(bv, "get_previous_data_var_start_before", None)
    if not callable(finder):
        return None, False
    try:
        start = finder(address)
        if not isinstance(start, int) or start >= address:
            return None, False
        var = bv.get_data_var_at(start)
        if var is not None and start + _width(bv, var.type) > address:
            return var, True
    except Exception as exc:  # no neighbour known
        log("debug", f"the data variable before {address:#x} was not read: {exc}")
    return None, False


def _guard_inside(bv, address: int, end: int, ours: _Ownership) -> Optional[ExistingType]:
    """A data variable that starts inside ``(address, end)`` and must not be overwritten by a wider type."""
    finder = getattr(bv, "get_next_data_var_start_after", None)
    if not callable(finder):
        return None
    position = address
    try:
        for _step in range(MAX_INNER_VARS):
            position = finder(position)
            if not isinstance(position, int) or not address < position < end:
                return None
            var = bv.get_data_var_at(position)
            if var is not None:
                kept = _guarding(bv, var, ours)
                if kept is not None:
                    return kept
    except Exception as exc:  # no neighbour known
        log("debug", f"the data variables after {address:#x} were not read: {exc}")
    return None


def existing_types(bv, addresses: Iterable[int], state: Mapping[str, object], *, cancelled: Cancelled = None,
                   ends: Optional[Mapping[int, int]] = None) -> Dict[int, ExistingType]:
    """What the view holds at each address (see :data:`vtable_hunter.core.model.STATES`).

    A table that starts inside a data variable with a structure type or a
    user type, or (with ``ends``) that would cover the start of one, is kept
    like a table that carries such a type itself.  Only a type of an earlier
    run at the address itself gets the class its state records (``recorded``).
    """
    ours = _ownership(state)
    written = state.get("tables") if isinstance(state, Mapping) else None
    written = written if isinstance(written, Mapping) else {}
    classes = bn.TypeClass
    out: Dict[int, ExistingType] = {}
    for count, address in enumerate(sorted(set(addresses))):
        if not count % 4096:
            _check_cancel(cancelled)
        var, inside = _covering_var(bv, address)
        if var is not None and inside:  # a neighbour's type keeps the table but names no class
            kept = _guarding(bv, var, ours)
            out[address] = ExistingType(address, kept.state, kept.type_name, kept.members) if kept is not None \
                else ExistingType(address, STATE_POINTER)
            continue
        found = _existing_at(bv, address, var, ours, classes)
        end = ends.get(address) if ends else None
        if end is not None and found.state in (STATE_NONE, STATE_POINTER, STATE_EMPTY):  # it would be written
            kept = _guard_inside(bv, address, end, ours)
            if kept is not None:  # nor does the type of a variable inside the table
                found = ExistingType(address, kept.state, kept.type_name, kept.members)
        elif found.state == STATE_OURS:
            found = ExistingType(address, found.state, found.type_name, found.members,
                                 _state_class(written.get(address), found.type_name))
        out[address] = found
    return out


def _state_class(entry: object, type_name: Tuple[str, ...]) -> Tuple[str, ...]:
    """The class of a stored ``(class, slots, confidence)`` entry as components; ``()`` when unreadable."""
    text = entry[0] if isinstance(entry, (tuple, list)) and entry and isinstance(entry[0], str) else ""
    if text and text == "::".join(type_name[:-1]):
        return tuple(type_name[:-1])
    return (split_scope(text) or ()) if text else ()


def _existing_at(bv, address: int, var, ours: _Ownership, classes) -> ExistingType:
    if var is None:
        return ExistingType(address)
    type_obj = var.type
    auto = bool(getattr(var, "auto_discovered", False))
    kind = _type_class(type_obj)
    if kind == classes.NamedTypeReferenceClass:
        name = _components(type_obj.name)
        target = bv.get_type_by_name(type_obj.name)
        if target is not None and _type_class(target) == classes.StructureTypeClass:
            members = _members(target)
            if members:
                state_name = STATE_OURS if ours.owns("::".join(name), target) else STATE_STRUCT
                return ExistingType(address, state_name, name, members)
            if _is_vtable_name(name):
                return ExistingType(address, STATE_EMPTY, name)
        elif target is None and _is_vtable_name(name):
            return ExistingType(address, STATE_EMPTY, name)
        return ExistingType(address, STATE_POINTER if auto else STATE_USER, name)
    if kind == classes.StructureTypeClass and _members(type_obj):
        return ExistingType(address, STATE_STRUCT, (), _members(type_obj))
    return ExistingType(address, STATE_POINTER if auto else STATE_USER)


def type_state(bv, state: Mapping[str, object]) -> Callable[[Tuple[str, ...]], str]:
    """``name -> absent/empty/struct/other/ours`` for the planner (cached; never raises)."""
    ours = _ownership(state)
    cache: Dict[Tuple[str, ...], str] = {}

    def check(name: Tuple[str, ...]) -> str:
        key = tuple(name)
        if key not in cache:
            try:
                found = bv.get_type_by_name(bn.QualifiedName(list(key)))
                if found is None:
                    cache[key] = TYPE_ABSENT
                elif _type_class(found) == bn.TypeClass.StructureTypeClass:
                    if not _members(found):
                        cache[key] = TYPE_EMPTY
                    else:
                        cache[key] = TYPE_OURS if ours.owns("::".join(key), found) else TYPE_STRUCT
                else:
                    cache[key] = TYPE_OTHER
            except Exception:  # treat an unreadable type as taken
                cache[key] = TYPE_OTHER
        return cache[key]

    return check


def function_names(bv, targets: Iterable[int], *, cancelled: Cancelled = None) -> Dict[int, str]:
    """The current name of each address that has a symbol (the demangled short form where there is one)."""
    out: Dict[int, str] = {}
    for count, target in enumerate(targets):
        if not count % 4096:
            _check_cancel(cancelled)
        symbol = bv.get_symbol_at(target)
        if symbol is not None:
            name = getattr(symbol, "short_name", None) or getattr(symbol, "name", "")
            if name:
                out[target] = str(name)[:4096]
    return out


# --------------------------------------------------------------------------- per-view state


def _query(bv, key: str) -> Tuple[bool, object]:
    try:
        return True, bv.query_metadata(key)
    except Exception:  # not stored
        return False, None


def load_state(bv) -> Dict[str, object]:
    """``{"tables": {address: (class, slots, confidence)}, "types": [names]}``; empty when missing or corrupt.

    A state that records fingerprints also returns ``"fingerprints": {name: digest}``.
    """
    empty: Dict[str, object] = {"tables": {}, "types": []}
    found, value = _query(bv, STATE_KEY)
    if not found:
        return empty
    try:
        if not isinstance(value, dict) or value.get("version") != STATE_VERSION or \
                isinstance(value.get("version"), bool):
            log("debug", f"ignored the stored {STATE_KEY}: unknown version")
            return empty
        tables: Dict[int, Tuple[str, int, int]] = {}
        for item in list(value.get("tables") or [])[:MAX_STATE_ENTRIES]:
            if isinstance(item, (list, tuple)) and len(item) == 4 and isinstance(item[0], int) and \
                    not isinstance(item[0], bool) and isinstance(item[1], str) and \
                    all(isinstance(v, int) and not isinstance(v, bool) for v in item[2:]):
                tables[item[0]] = (item[1], item[2], item[3])
        types = sorted({item for item in list(value.get("types") or [])[:MAX_STATE_ENTRIES] if isinstance(item, str)})
        out: Dict[str, object] = {"tables": tables, "types": types}
        prints = value.get("fingerprints")
        if isinstance(prints, dict):
            out["fingerprints"] = {name: digest for name, digest in list(prints.items())[:MAX_STATE_ENTRIES]
                                   if isinstance(name, str) and isinstance(digest, str)}
        return out
    except Exception as exc:  # a corrupt value must never break a command
        log("debug", f"ignored the stored {STATE_KEY}: {exc}")
        return empty


def _store_state(bv, written: Sequence[TablePlan], defined: Mapping[str, str], *,
                 old: Optional[Mapping[str, object]] = None, cancelled: Cancelled = None,
                 progress: Progress = None) -> None:
    """Record the written tables and the types defined (with fingerprints); names whose type is gone or changed
    since are dropped.  ``old``: the state read at the start of the run; only its names are read back."""
    if old is None:
        old = load_state(bv)
    tables = dict(old.get("tables") or {})  # type: ignore[call-overload]
    for plan in written:
        tables[plan.address] = ("::".join(plan.class_name), len(plan.slots), plan.confidence)
    prints: Dict[str, str] = dict(old.get("fingerprints") or {})  # type: ignore[call-overload]
    kept: Dict[str, str] = {name: digest for name, digest in defined.items() if digest}
    earlier = sorted(set(old.get("types") or ()) - set(kept))  # type: ignore[call-overload]
    for count, name in enumerate(earlier):
        if not count % SLOT_POLL:
            _check_cancel(cancelled)
            if progress is not None:
                progress(f"Saving state ({count}/{len(earlier)})")
        digest = prints.get(name)
        parts = split_scope(name)
        if not digest or parts is None:
            continue
        try:
            alive = bv.get_type_by_name(bn.QualifiedName(list(parts)))
        except Exception:  # an unreadable type is not ours any more
            alive = None
        if alive is not None and _fingerprint(alive) == digest:
            kept[name] = digest
    _check_cancel(cancelled)
    kept = dict(sorted(kept.items()))
    bv.store_metadata(STATE_KEY, {"version": STATE_VERSION,
                                  "tables": [[a, c, s, f] for a, (c, s, f) in sorted(tables.items())],
                                  "types": sorted(kept), "fingerprints": kept})


# --------------------------------------------------------------------------- the whole search


def hunt_view(bv, *, min_confidence: int = 60, min_slots: int = 2, max_tables: int = 100_000,
              scan_writable: bool = False, explicit_start: Optional[int] = None, progress: Progress = None,
              cancelled: Cancelled = None) -> HuntResult:
    """Gather the facts of ``bv`` and run the core search (``explicit_start``: Type VTable Here).

    Raises :class:`ParseError` when ``explicit_start`` holds no code pointer.
    """
    say = progress or (lambda _text: None)
    notes: List[str] = []
    say("Reading symbols")
    facts = view_symbols(bv, cancelled=cancelled, notes=notes)
    say("Reading the code map")
    codes = code_map(bv, facts, progress=progress, cancelled=cancelled, notes=notes)
    ptrsize = view_arch(bv)[0]
    abi = view_abi(bv, facts.msvc_names, facts.itanium_names)
    if explicit_start is not None:
        options = HuntOptions(abi, 0, 1, explicit_start=explicit_start)
        ranges: List[ScanRange] = [ScanRange(explicit_start, explicit_start, "", RAW)]
        # only the longest table that can start there (and its header) is read
        wanted = [(max(0, explicit_start - 4 * ptrsize), explicit_start + (options.max_slots_per_table + 4) * ptrsize)]
    else:
        options = HuntOptions(abi, min_confidence, min_slots, max_tables)
        ranges = subtract_ranges(scan_ranges(bv, scan_writable), excluded_spans(facts, ptrsize))
        # the searched data (with room for an Itanium header in front) and the GOT, for loads in the IL
        wanted = [(max(0, r.start - 2 * ptrsize), r.end) for r in ranges] + _got_ranges(bv)
    say("Reading memory")
    image = image_from_view(bv, wanted=wanted, notes=notes, progress=progress, cancelled=cancelled)
    hunter = Hunter(image, codes, ranges, facts.symbols, options, should_cancel=cancelled, progress=progress)
    hunter.notes.extend(notes)
    runs = hunter.runs()
    say(f"Reading references to {len(runs)} runs")
    ref_notes: List[str] = []
    refs = collect_refs(bv, hunter.ref_queries(), progress=progress, cancelled=cancelled, notes=ref_notes)
    hunter.notes.extend(ref_notes)
    tables = hunter.tables(refs)
    stores, calls, fact_notes = collect_facts(bv, tables, image, progress=progress, cancelled=cancelled)
    hunter.notes.extend(fact_notes)
    say("Reading the existing types")
    state = load_state(bv)
    known = existing_types(bv, set(hunter.store_targets()) | set(hunter.anchor_addresses()), state,
                           cancelled=cancelled, ends={table.address: table.end for table in tables})
    names = function_names(bv, hunter.slot_targets(), cancelled=cancelled)
    return hunter.finish(stores, calls, known, names, type_state=type_state(bv, state))


# --------------------------------------------------------------------------- writing the plan


@dataclass(frozen=True)
class ApplyOptions:
    create_functions: bool = True
    name_functions: bool = True
    comment_tables: bool = True
    tag_tables: bool = True


@dataclass
class ApplySummary:
    tables: int = 0
    filled: int = 0
    types_defined: int = 0
    types_kept: int = 0
    classes_defined: int = 0
    data_vars: int = 0
    symbols: int = 0
    names_kept: int = 0
    functions_created: int = 0
    functions_named: int = 0
    comments: int = 0
    tags: int = 0
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False
    defined: List[str] = field(default_factory=list)

    def rows(self) -> List[Tuple[str, str]]:
        rows = [("Tables typed", self.tables), ("Empty *::VTable types filled", self.filled),
                ("VTable types defined", self.types_defined), ("Class structures defined", self.classes_defined),
                ("Existing types kept", self.types_kept), ("Data variables typed", self.data_vars),
                ("Symbols named", self.symbols), ("Existing names kept", self.names_kept),
                ("Functions created", self.functions_created), ("Functions named", self.functions_named),
                ("Comments", self.comments), ("Tags", self.tags),
                (f"Errors (see the log; the first {MAX_LOGGED_ERRORS} are listed)", self.errors)]
        return [(label, str(value)) for label, value in rows]


def _error(summary: ApplySummary, text: str) -> None:
    summary.errors += 1
    if summary.errors <= MAX_LOGGED_ERRORS:
        log("warn", text)
    elif summary.errors == MAX_LOGGED_ERRORS + 1:
        log("warn", f"more errors follow; only the first {MAX_LOGGED_ERRORS} are logged")


def _name(bv, address: int, name: str, symbol_type, summary: ApplySummary) -> bool:
    """Name ``address`` unless a name that is not an analysis default is there; True when named."""
    current = bv.get_symbol_at(address)
    if current is not None:
        if current.name == name:
            return False
        if not (getattr(current, "auto", False) and is_default_name(current.name)):
            summary.names_kept += 1
            return False
    bv.define_user_symbol(bn.Symbol(symbol_type, address, name))
    return True


class _Types:
    """Type objects for one apply run."""

    def __init__(self, bv, ptrsize: int, abi: str, ours) -> None:
        self.bv = bv
        self.ptrsize = ptrsize
        self.ours = _ownership(ours)
        #: Fingerprints of the types this run defined, by name.
        self.defined: Dict[str, str] = {}
        conventions = getattr(getattr(bv, "arch", None), "calling_conventions", None) or {}
        self.thiscall = conventions.get("thiscall") if abi == MSVC and ptrsize == 4 and \
            _arch_name(bv) == "x86" else None

    def qualified(self, name: Tuple[str, ...]):
        return bn.QualifiedName(list(name))

    def reference(self, name: Tuple[str, ...]):
        qualified = self.qualified(name)
        type_id = None
        try:
            type_id = self.bv.get_type_id(qualified) or None
        except Exception:  # not defined yet: a forward reference by name
            type_id = None
        return bn.Type.named_type_reference(bn.NamedTypeReferenceClass.StructNamedTypeClass, qualified, type_id)

    def pointer(self, target):
        return bn.Type.pointer(self.bv.arch, target, width=self.ptrsize)

    def this_parameter(self, class_name: Tuple[str, ...]):
        return bn.FunctionParameter(self.pointer(self.reference(class_name)), "this")

    def slot(self, plan: TablePlan, index: int):
        """A pointer to the slot function's own type with ``this`` typed as the class (generic when unknown)."""
        slot = plan.slots[index]
        func = self.bv.get_function_at(slot.target) if slot.kind in (FUNC, CODE) else None
        function_type = getattr(func, "type", None) if func is not None else None
        this = self.this_parameter(plan.this_class)
        if function_type is not None and _type_class(function_type) == bn.TypeClass.FunctionTypeClass:
            params = list(function_type.parameters)
            if params and not _points_to_named(params[0].type):
                params[0] = this
            elif not params:
                params = [this]
            variable = getattr(function_type.has_variable_arguments, "value", False)
            built = bn.Type.function(function_type.return_value, params, function_type.calling_convention,
                                     bool(variable))
        else:
            built = bn.Type.function(bn.Type.void(), [this], self.thiscall)
        return self.pointer(built)

    def structure(self, members: Sequence[Tuple[int, object, str]], width: int):
        builder = bn.StructureBuilder.create()
        for offset, member_type, member in members:
            builder.insert(offset, member_type, member)
        builder.width = width
        return bn.Type.structure_type(builder)

    def merged(self, found, members: Sequence[Tuple[int, object, str]]):
        """``found`` (a structure of an earlier run) with the members it lacks added where their bytes are free.

        Every member it has is kept, and so is its width (it only grows to fit
        an added member); ``None`` when nothing is missing.
        """
        builder = found.mutable_copy()
        taken = [(m.offset, m.offset + max(1, int(getattr(m.type, "width", 0) or 0))) for m in builder.members]
        width = builder.width
        added = False
        for offset, member_type, member in members:
            if any(lo < offset + self.ptrsize and offset < hi for lo, hi in taken):
                continue
            builder.insert(offset, member_type, member)
            taken.append((offset, offset + self.ptrsize))
            width = max(width, offset + self.ptrsize)
            added = True
        if not added:
            return None
        builder.width = width
        return bn.Type.structure_type(builder)

    def safe_to_define(self, name: Tuple[str, ...]) -> bool:
        """Never replace a structure with members that this plugin did not define unchanged (a last check)."""
        found = self.bv.get_type_by_name(self.qualified(name))
        if found is None:
            return True
        if _type_class(found) != bn.TypeClass.StructureTypeClass:
            return False  # another kind of type took the name
        return not _members(found) or self.ours.owns("::".join(name), found)

    def define(self, name: Tuple[str, ...], type_obj) -> None:
        """Define ``name`` and remember the fingerprint of what the view now holds under it."""
        qualified = self.qualified(name)
        self.bv.define_user_type(qualified, type_obj)
        try:
            stored = self.bv.get_type_by_name(qualified)
        except Exception:  # not readable back: no fingerprint, so a later run keeps it
            stored = None
        digest = _fingerprint(stored) if stored is not None else ""
        joined = "::".join(name)
        if digest and split_scope(joined) == tuple(name):  # later runs look it up from the text
            self.defined[joined] = digest


def _points_to_named(type_obj) -> bool:
    if _type_class(type_obj) != bn.TypeClass.PointerTypeClass:
        return False
    target = getattr(type_obj, "target", None)
    return _type_class(target) in (bn.TypeClass.NamedTypeReferenceClass, bn.TypeClass.StructureTypeClass)


def _tag(bv, address: int, text: str) -> None:
    if bv.get_tag_type(TAG_TYPE) is None:
        bv.create_tag_type(TAG_TYPE, TAG_ICON)
    bv.add_tag(address, TAG_TYPE, text, user=True)


def _apply_table(bv, plan: TablePlan, types: _Types, options: ApplyOptions, summary: ApplySummary,
                 cancelled: Cancelled = None) -> None:
    name = plan.type_name
    if not types.safe_to_define(name):
        summary.types_kept += 1
        return
    members = []
    for index in range(len(plan.slots)):
        if index and not index % SLOT_POLL:
            _check_cancel(cancelled)
        members.append((index * types.ptrsize, types.slot(plan, index), plan.member_names[index]))
    types.define(name, types.structure(members, len(plan.slots) * types.ptrsize))
    summary.types_defined += 1
    summary.defined.append("::".join(name))
    if plan.status == FILL:
        summary.filled += 1  # the data already references this exact type
    else:
        known = bv.get_data_var_at(plan.address)
        if known is None or getattr(known, "auto_discovered", False):
            bv.define_user_data_var(plan.address, types.reference(name))
            summary.data_vars += 1
    label = "::".join(plan.class_name) + ("::vtable" if not plan.vptr_offset else f"::vtable_{plan.vptr_offset:x}")
    if _name(bv, plan.address, label, bn.SymbolType.DataSymbol, summary):
        summary.symbols += 1
    summary.tables += 1
    if options.comment_tables:
        existing = bv.get_comment_at(plan.address) or ""
        merged = merge_comment(existing, plan.comment)
        if merged != existing:
            bv.set_comment_at(plan.address, merged)
            summary.comments += 1
    if options.tag_tables:
        _tag(bv, plan.address, f"{name_text(plan.class_name)}: {len(plan.slots)} slots, confidence "
                               f"{plan.confidence}")
        summary.tags += 1


def _apply_class(bv, cls, types: _Types, summary: ApplySummary) -> None:
    """Define a class structure, or add the missing vptr members to the unchanged one an earlier run defined."""
    members = [(offset, types.pointer(types.reference(name) if name else bn.Type.void()),
                "vtable" if not offset else f"vtable_{offset:x}") for offset, _t, name in cls.vptrs]
    found = bv.get_type_by_name(types.qualified(cls.name))
    structure = found is not None and _type_class(found) == bn.TypeClass.StructureTypeClass
    if structure and _members(found):
        if not types.ours.owns("::".join(cls.name), found):
            summary.types_kept += 1  # somebody else's, or ours but changed since: never touched
            return
        built = types.merged(found, members)
        if built is None:
            return  # every vptr member is there already
    elif found is None or structure:  # absent, or an empty structure to fill
        built = types.structure(members, cls.size)
    else:  # another kind of type took the name meanwhile
        summary.types_kept += 1
        return
    types.define(cls.name, built)
    summary.classes_defined += 1
    summary.defined.append("::".join(cls.name))


def _create_functions(bv, result: HuntResult, summary: ApplySummary, cancelled: Cancelled,
                      progress: Progress = None) -> None:
    """Create a function at every undiscovered slot target, in the mode its pointer selects (ARM or Thumb)."""
    platform = getattr(bv, "platform", None)
    if platform is None:
        log("warn", "the view has no platform; functions are not created")
        return
    associated = getattr(platform, "get_associated_platform_by_address", None)
    thumb = set(result.thumb_targets)
    total = len(result.functions_to_create)
    for index, target in enumerate(result.functions_to_create):
        if not index % 64:
            _check_cancel(cancelled)
        if progress is not None and not index % SLOT_POLL:
            progress(f"Creating functions ({index}/{total})")
        try:
            func_platform, address = platform, target
            if callable(associated):
                # the slot value: odd for Thumb code, which the associated (thumb2) platform decodes
                found_platform, found_address = associated(target + 1 if target in thumb else target)
                if found_platform is not None and isinstance(found_address, int):
                    func_platform, address = found_platform, found_address
            if bv.get_function_at(address, func_platform) is None and \
                    bv.create_user_function(address, func_platform) is not None:
                summary.functions_created += 1
        except Exception as exc:
            _error(summary, f"could not create a function at {target:#x}: {exc}")


def apply_plan(bv, result: HuntResult, options: ApplyOptions, *, progress: Progress = None,
               cancelled: Cancelled = None) -> ApplySummary:
    """Write every table of ``result`` marked apply or fill, in one undo step.

    Class structures are defined first, then the VTable structures (one
    function-pointer member per slot), data variables, symbols, comments and
    tags; functions are created at undiscovered slot targets and default
    names are replaced.  The state (with a fingerprint of every type defined)
    is stored last, inside the same step.  Cancelling (or an error) inside
    reverts everything.  Cancellation is polled, and ``progress`` set, per
    phase and every SLOT_POLL items or slots.
    """
    summary = ApplySummary()
    writing = result.writing
    state = load_state(bv)
    types = _Types(bv, result.ptrsize, result.abi, _Ownership(state))
    undo: Optional[_UndoState] = None

    def say(text: str) -> None:
        if progress is not None:
            progress(text)

    try:
        with _undo_group(bv) as undo:
            try:
                if options.create_functions and result.functions_to_create:
                    _create_functions(bv, result, summary, cancelled, progress)
                for index, cls in enumerate(result.classes):
                    _check_cancel(cancelled)
                    if not index % SLOT_POLL:
                        say(f"Defining classes ({index}/{len(result.classes)})")
                    if not cls.define:
                        continue
                    try:
                        _apply_class(bv, cls, types, summary)
                    except AnalysisCancelled:
                        raise
                    except Exception as exc:
                        _error(summary, f"could not define the class {name_text(cls.name)}: {exc}")
                typed_slots = 0
                for index, plan in enumerate(writing):
                    if not index % 64 or (typed_slots + len(plan.slots)) // TYPING_POLL != typed_slots // TYPING_POLL:
                        _check_cancel(cancelled)
                        say(f"Typing tables ({index}/{len(writing)})")
                    typed_slots += len(plan.slots)
                    try:
                        _apply_table(bv, plan, types, options, summary, cancelled)
                    except AnalysisCancelled:
                        raise
                    except Exception as exc:
                        _error(summary, f"could not type the table at {plan.address:#x}: {exc}")
                if options.name_functions:
                    for index, entry in enumerate(result.function_names):
                        if not index % SLOT_POLL:
                            _check_cancel(cancelled)
                            say(f"Naming functions ({index}/{len(result.function_names)})")
                        try:
                            if bv.get_function_at(entry.address) is not None and \
                                    _name(bv, entry.address, entry.name, bn.SymbolType.FunctionSymbol, summary):
                                summary.functions_named += 1
                        except Exception as exc:
                            _error(summary, f"could not name the function at {entry.address:#x}: {exc}")
                say("Saving state")
                try:  # inside the undo step, so that Undo forgets the types of this run too
                    _store_state(bv, writing, types.defined, old=state, cancelled=cancelled, progress=progress)
                except AnalysisCancelled:
                    raise
                except Exception as exc:
                    _error(summary, f"could not store {STATE_KEY}: {exc}")
            except AnalysisCancelled:
                summary.cancelled = True
                raise
    except AnalysisCancelled:
        summary.reverted = bool(undo is not None and undo.reverted)
    return summary
