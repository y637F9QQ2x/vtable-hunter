"""Immutable records shared by the search, the hierarchy inference, the scoring and the plan."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from typing import Dict, Iterator, Optional, Sequence, Tuple, Union

__all__ = [
    "ABIS", "APPLY", "Anchor", "BASE_GLOBAL", "BASE_KINDS", "BASE_LOCAL", "BASE_NEW", "BASE_PARAM", "BELOW", "CODE",
    "CONST", "ClassPlan", "CtorCall", "DATA", "EXTERN", "Edge", "ExistingType", "FILL", "FUNC", "FunctionName",
    "HuntOptions", "HuntResult", "ITANIUM", "ItaniumHeader", "KEPT_OURS", "KEPT_TYPED", "KEPT_USER", "KNOWN_KINDS",
    "MAX_VPTR_OFFSET", "MSVC", "NULL", "OTHER", "PURE", "PackedSlots", "RANGE_KINDS", "RAW", "RELRO", "RefInfo", "Run",
    "SHARED",
    "SLOT_KINDS", "STATE_EMPTY", "STATE_NONE", "STATE_OURS", "STATE_POINTER", "STATE_STRUCT", "STATE_USER", "STATES",
    "STATUSES", "SYM_DATA", "SYM_EXTERN", "SYM_FUNCTION", "SYM_IMPORT", "SYMBOL_KINDS", "ScanRange", "Slot", "Symbol",
    "TABLE_KINDS", "TOO_SHORT", "TYPE_ABSENT", "TYPE_EMPTY", "TYPE_OTHER", "TYPE_OURS", "TYPE_STRUCT", "Table",
    "TablePlan", "VptrStore", "WRITING_STATUSES", "decode_state", "vptr_offset_ok",
]

#: Largest vptr offset inside an object (a secondary vptr, a base passed to a constructor, an Itanium
#: offset-to-top) that is believed: offsets come from the binary, and a class is never sized past this.
MAX_VPTR_OFFSET = 1 << 24


def vptr_offset_ok(offset: object, ptrsize: int) -> bool:
    """``offset`` is a plausible non-negative vptr offset: an int, pointer-aligned and at most ``MAX_VPTR_OFFSET``."""
    return isinstance(offset, int) and not isinstance(offset, bool) and 0 <= offset <= MAX_VPTR_OFFSET and \
        ptrsize > 0 and not offset % ptrsize

# --------------------------------------------------------------------------- slot kinds

#: The start of a known function.
FUNC = "func"
#: An import or extern address (a virtual method implemented in another module).
EXTERN = "extern"
#: A pure-virtual (or deleted-virtual) stub.
PURE = "pure"
#: An aligned address in executable memory that is not inside a known function (undiscovered code).
CODE = "code"
#: Zero.
NULL = "null"
#: Anything else (data pointers, small integers, the inside of a function).
OTHER = "other"
SLOT_KINDS = (FUNC, EXTERN, PURE, CODE, NULL, OTHER)
#: Slot kinds a virtual function table is made of.
TABLE_KINDS = (FUNC, EXTERN, PURE, CODE)
#: Slot kinds that point to code analysis already knows.
KNOWN_KINDS = (FUNC, EXTERN, PURE)

# --------------------------------------------------------------------------- search ranges

CONST = "const"
RELRO = "relro"
DATA = "data"
RAW = "raw"
RANGE_KINDS = (CONST, RELRO, DATA, RAW)

# --------------------------------------------------------------------------- symbols and ABIs

SYM_FUNCTION = "function"
SYM_IMPORT = "import"
SYM_EXTERN = "extern"
SYM_DATA = "data"
SYMBOL_KINDS = (SYM_FUNCTION, SYM_IMPORT, SYM_EXTERN, SYM_DATA)

MSVC = "msvc"
ITANIUM = "itanium"
ABIS = (MSVC, ITANIUM)

# --------------------------------------------------------------------------- what a stored-to pointer is

#: A parameter of the function (``this`` of a constructor or destructor).
BASE_PARAM = "param"
#: A local (stack) object of the function: an inlined constructor of a local.
BASE_LOCAL = "local"
#: The result of a call (a fresh allocation): an inlined constructor of a heap object.
BASE_NEW = "new"
#: A global object.
BASE_GLOBAL = "global"
BASE_KINDS = ("", BASE_PARAM, BASE_LOCAL, BASE_NEW, BASE_GLOBAL)

# --------------------------------------------------------------------------- what the view holds at a table

STATE_NONE = "none"
#: An analysis-generated (auto) data variable that is not a structure: replaced.
STATE_POINTER = "pointer"
#: A reference to an empty or unresolved ``*::VTable`` structure: that exact type is filled.
STATE_EMPTY = "empty"
#: A structure with members (built-in RTTI, PDB, another plugin, the user): kept.
STATE_STRUCT = "struct"
#: A user-defined type that is not a structure: kept.
STATE_USER = "user"
#: Typed by an earlier run of this plugin: kept (idempotent reruns).
STATE_OURS = "ours"
STATES = (STATE_NONE, STATE_POINTER, STATE_EMPTY, STATE_STRUCT, STATE_USER, STATE_OURS)

#: What a named type is in the view (see ``build_plan``'s ``type_state``).
TYPE_ABSENT = "absent"
TYPE_EMPTY = "empty"
TYPE_STRUCT = "struct"
TYPE_OTHER = "other"
TYPE_OURS = "ours"

# --------------------------------------------------------------------------- table statuses

APPLY = "apply"
FILL = "fill"
BELOW = "below-threshold"
TOO_SHORT = "too-short"
KEPT_TYPED = "kept-typed"
KEPT_USER = "kept-user"
KEPT_OURS = "kept-ours"
#: References an empty type that another table fills.
SHARED = "shared"
STATUSES = (APPLY, FILL, BELOW, TOO_SHORT, KEPT_TYPED, KEPT_USER, KEPT_OURS, SHARED)
#: Statuses whose tables are typed by Find and Apply.
WRITING_STATUSES = (APPLY, FILL)


def _int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")


def _components(value: object, name: str) -> None:
    if not isinstance(value, tuple) or not all(isinstance(part, str) for part in value):
        raise TypeError(f"{name} must be a tuple of str")


@dataclass(frozen=True, slots=True)
class Symbol:
    """A symbol of the view: ``kind`` is one of :data:`SYMBOL_KINDS`; ``raw_name`` is the mangled form."""

    address: int
    name: str
    raw_name: str = ""
    kind: str = SYM_DATA

    def __post_init__(self) -> None:
        _int(self.address, "address")
        if not isinstance(self.name, str) or not isinstance(self.raw_name, str):
            raise TypeError("symbol names are str")
        if self.kind not in SYMBOL_KINDS:
            raise ValueError(f"unknown symbol kind {self.kind!r}")


@dataclass(frozen=True, slots=True)
class ScanRange:
    """``[start, end)`` of a section to search; ``kind`` is one of :data:`RANGE_KINDS`."""

    start: int
    end: int
    section: str = ""
    kind: str = CONST

    def __post_init__(self) -> None:
        _int(self.start, "start")
        _int(self.end, "end")
        if self.end < self.start:
            raise ValueError("a range ends after it starts")
        if self.kind not in RANGE_KINDS:
            raise ValueError(f"unknown range kind {self.kind!r}")


@dataclass(frozen=True, slots=True)
class Slot:
    """The pointer-sized ``value`` at ``address``, classified as ``kind`` (``target``: the code it reaches)."""

    address: int
    value: int
    kind: str
    target: int = 0

    def __post_init__(self) -> None:
        if self.kind not in SLOT_KINDS:
            raise ValueError(f"unknown slot kind {self.kind!r}")


class PackedSlots:
    """The slots of a run, packed: each costs 9 bytes, and a :class:`Slot` is made only when it is read.

    ``values`` are the pointer values in address order from ``start``, one
    every ``size`` bytes; ``codes`` hold, per slot, the index of its kind in
    :data:`TABLE_KINDS` plus 4 when its target is ``value - 1`` (ARM Thumb).
    Indexing gives a :class:`Slot`, slicing a tuple of them; equality and the
    hash are those of the tuple of slots.
    """

    __slots__ = ("start", "size", "_values", "_codes")

    def __init__(self, start: int, size: int, values: "array[int]", codes: bytes) -> None:
        if len(values) != len(codes):
            raise ValueError("one code per value")
        self.start = start
        self.size = size
        self._values = values
        self._codes = bytes(codes)

    def __len__(self) -> int:
        return len(self._values)

    def _slot(self, index: int) -> Slot:
        value, code = self._values[index], self._codes[index]
        return Slot(self.start + index * self.size, value, TABLE_KINDS[code & 3], value - 1 if code & 4 else value)

    def __getitem__(self, index: Union[int, slice]) -> Union[Slot, Tuple[Slot, ...]]:
        if isinstance(index, slice):
            return tuple(self._slot(i) for i in range(*index.indices(len(self))))
        size = len(self)
        if index < 0:
            index += size
        # out of range: the array raises IndexError, as a tuple would
        return self._slot(index if 0 <= index < size else size)

    def __iter__(self) -> Iterator[Slot]:
        return (self._slot(i) for i in range(len(self)))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (PackedSlots, tuple, list)):
            return len(self) == len(other) and tuple(self) == tuple(other)
        return NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self))

    def __repr__(self) -> str:
        return f"PackedSlots({len(self)} slots at {self.start:#x})"


@dataclass(frozen=True, slots=True)
class ItaniumHeader:
    """The offset-to-top and typeinfo slots in front of an Itanium virtual table."""

    address: int
    offset_to_top: int
    typeinfo: int


@dataclass(frozen=True, slots=True)
class Run:
    """Consecutive code-pointer slots found in one search range (``end`` is exclusive).

    The search stores ``slots`` as :class:`PackedSlots`; any sequence of :class:`Slot` works.
    """

    start: int
    end: int
    slots: Sequence[Slot]
    section: str = ""
    kind: str = CONST
    header: Optional[ItaniumHeader] = None
    #: MSVC: the non-code data pointer in front of the run (a possible RTTI complete object locator), else 0.
    locator: int = 0


@dataclass(frozen=True, slots=True)
class RefInfo:
    """References to one address: ``(site, function start)`` of code, and data addresses pointing to it."""

    code_sites: Tuple[Tuple[int, int], ...] = ()
    data_sources: Tuple[int, ...] = ()
    #: The subset of ``data_sources`` that are GOT (import pointer) entries.
    got_sources: Tuple[int, ...] = ()

    @property
    def referenced(self) -> bool:
        return bool(self.code_sites or self.data_sources)


@dataclass(frozen=True, slots=True)
class Anchor:
    """A symbol that names a virtual table: the table starts at ``address + address_point_delta``."""

    address: int
    symbol: str
    components: Tuple[str, ...]
    scheme: str
    for_base: Tuple[str, ...] = ()
    address_point_delta: int = 0

    def __post_init__(self) -> None:
        _int(self.address, "address")
        _components(self.components, "components")
        _components(self.for_base, "for_base")

    @property
    def table_address(self) -> int:
        return self.address + self.address_point_delta


@dataclass(frozen=True, slots=True)
class Table:
    """A candidate virtual table: a run, or the part of a run between two references or anchors."""

    address: int
    end: int
    slots: Tuple[Slot, ...]
    section: str = ""
    kind: str = CONST
    header: Optional[ItaniumHeader] = None
    anchor: Optional[Anchor] = None
    refs: RefInfo = RefInfo()
    split_reason: str = "run start"
    locator: int = 0


@dataclass(frozen=True, slots=True)
class VptrStore:
    """``function`` stores the address of ``table`` at ``[base + offset]`` (the ``order``-th IL instruction).

    ``base`` identifies the pointer within the function; ``base_param`` is
    the index of the parameter it derives from, or -1; ``base_kind`` says
    what the pointer is when known (one of :data:`BASE_KINDS`).
    """

    function: int
    site: int
    order: int
    base: int
    base_param: int
    offset: int
    table: int
    base_kind: str = ""


@dataclass(frozen=True, slots=True)
class CtorCall:
    """``function`` calls ``callee`` with ``base + offset`` as the first argument."""

    function: int
    site: int
    order: int
    callee: int
    base: int
    offset: int
    base_param: int = -1


@dataclass(frozen=True, slots=True)
class ExistingType:
    """What the view holds at a table: ``state`` is one of :data:`STATES`; ``type_name`` the referenced name.

    ``recorded``: the class that the stored state of an earlier run names for
    the table it typed at this very address.  It is given only with that
    run's own type (:data:`STATE_OURS`) applied at this address, never with a
    state taken from a data variable that covers the table or starts inside it.
    """

    address: int
    state: str = STATE_NONE
    type_name: Tuple[str, ...] = ()
    members: int = 0
    recorded: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError(f"unknown state {self.state!r}")
        _components(self.type_name, "type_name")
        _components(self.recorded, "recorded")


@dataclass(frozen=True, slots=True)
class Edge:
    """The class of table ``derived`` derives from the class of table ``base`` at ``offset``."""

    derived: int
    base: int
    offset: int
    evidence: str
    strength: int
    support: int = 1


@dataclass(frozen=True, slots=True)
class TablePlan:
    """What to do with one candidate table, and why."""

    address: int
    end: int
    slots: Tuple[Slot, ...]
    status: str
    confidence: int
    evidence: Tuple[str, ...]
    class_name: Tuple[str, ...]
    type_name: Tuple[str, ...]
    this_class: Tuple[str, ...]
    member_names: Tuple[str, ...]
    primary: int
    vptr_offset: int = 0
    bases: Tuple[Tuple[Tuple[str, ...], int, str], ...] = ()
    comment: Tuple[str, ...] = ()
    section: str = ""
    kind: str = CONST
    anchor: str = ""
    existing: str = STATE_NONE

    @property
    def writes(self) -> bool:
        return self.status in WRITING_STATUSES


@dataclass(frozen=True, slots=True)
class ClassPlan:
    """A class structure: a typed vptr per ``(offset, table, VTable type name or ())``; ``size`` in bytes."""

    name: Tuple[str, ...]
    primary: int
    vptrs: Tuple[Tuple[int, int, Tuple[str, ...]], ...]
    size: int
    define: bool = True


@dataclass(frozen=True, slots=True)
class FunctionName:
    """Name the (default-named) function at ``address`` ``name``: slot ``index`` of ``table``."""

    address: int
    name: str
    table: int
    index: int


@dataclass(frozen=True, slots=True)
class HuntOptions:
    """Search and planning options (``explicit_start``: a table forced to start there, as in Type VTable Here)."""

    abi: str = ITANIUM
    min_confidence: int = 60
    min_slots: int = 2
    max_tables: int = 100_000
    max_slots_per_table: int = 4096
    explicit_start: Optional[int] = None

    def __post_init__(self) -> None:
        if self.abi not in ABIS:
            raise ValueError(f"unknown ABI {self.abi!r}")
        for name in ("min_confidence", "min_slots", "max_tables", "max_slots_per_table"):
            _int(getattr(self, name), name)
        if not 0 <= self.min_confidence <= 100:
            raise ValueError("min_confidence is 0 to 100")
        if self.min_slots < 1 or self.max_tables < 1 or self.max_slots_per_table < 1:
            raise ValueError("min_slots, max_tables and max_slots_per_table are at least 1")
        if self.explicit_start is not None:
            _int(self.explicit_start, "explicit_start")


@dataclass(frozen=True, slots=True)
class HuntResult:
    """Everything one search found and planned."""

    tables: Tuple[TablePlan, ...] = ()
    classes: Tuple[ClassPlan, ...] = ()
    edges: Tuple[Edge, ...] = ()
    function_names: Tuple[FunctionName, ...] = ()
    functions_to_create: Tuple[int, ...] = ()
    stats: Dict[str, int] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()
    ptrsize: int = 8
    abi: str = ITANIUM
    #: The members of ``functions_to_create`` that slots reach through an odd (ARM Thumb) pointer.
    thumb_targets: Tuple[int, ...] = ()

    def table_at(self, address: int) -> Optional[TablePlan]:
        for plan in self.tables:
            if plan.address == address:
                return plan
        return None

    @property
    def writing(self) -> Tuple[TablePlan, ...]:
        return tuple(plan for plan in self.tables if plan.writes)


def decode_state(value: object, version: int, max_entries: int) -> Optional[Dict[str, object]]:
    """The per-view state as stored (``{"version", "tables", "types", "fingerprints"}``), checked entry by entry.

    Returns ``{"tables": {address: (class, slots, confidence)}, "types":
    [names]}`` plus ``"fingerprints": {name: digest}`` when stored, or
    ``None`` when ``value`` is no state of ``version``.  Malformed entries are
    skipped; at most ``max_entries`` of each kind are read.
    """
    if not isinstance(value, dict) or value.get("version") != version or isinstance(value.get("version"), bool):
        return None
    tables: Dict[int, Tuple[str, int, int]] = {}
    for item in list(value.get("tables") or [])[:max_entries]:
        if isinstance(item, (list, tuple)) and len(item) == 4 and isinstance(item[0], int) and \
                not isinstance(item[0], bool) and isinstance(item[1], str) and \
                all(isinstance(v, int) and not isinstance(v, bool) for v in item[2:]):
            tables[item[0]] = (item[1], item[2], item[3])
    types = sorted({item for item in list(value.get("types") or [])[:max_entries] if isinstance(item, str)})
    out: Dict[str, object] = {"tables": tables, "types": types}
    prints = value.get("fingerprints")
    if isinstance(prints, dict):
        out["fingerprints"] = {name: digest for name, digest in list(prints.items())[:max_entries]
                               if isinstance(name, str) and isinstance(digest, str)}
    return out
