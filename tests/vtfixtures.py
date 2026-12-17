"""Synthetic C++ layouts with ground truth, built in memory (no compiled binaries are bundled).

A :class:`Scenario` lays out code (functions as address ranges), data
sections with virtual tables the way MSVC ``/GR-`` and GCC/Clang
``-fno-rtti`` place them, constructor and destructor bodies (as abstract
operations: store a table at ``[this + offset]``, load it through a GOT
entry, call another constructor with ``this + offset``), symbols and decoys
(jump tables, initializer arrays, C function-pointer structs, strings,
stray code pointers).  It produces the core's inputs directly (``image``,
``codemap``, ``ranges``, ``facts``) and, through ``tests/bnviews.py``, a fake
Binary Ninja view with Medium Level IL for the same bodies.
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from vtable_hunter.core.codemap import CodeMap
from vtable_hunter.core.memory import MemoryImage, Region
from vtable_hunter.core.model import (CONST, DATA, ITANIUM, MSVC, RELRO, SYM_DATA, CtorCall, RefInfo, ScanRange,
                                      Symbol, VptrStore)

STORE = "store"
GOT_STORE = "got_store"
CALL = "call"
#: MLIL styles of a body (see bnviews.mlil_for).
STYLE_COPY = 0
STYLE_STRUCT = 1
STYLE_DIRECT = 2
#: What a body's operations work on: ``this`` (parameter 0), a fresh heap object (the result of ``operator
#: new``) or a local object on the stack: the last two are constructors inlined into their callers.
OBJ_THIS = "param"
OBJ_NEW = "new"
OBJ_LOCAL = "local"


@dataclass
class Body:
    """A constructor or destructor: ``ops`` in program order on ``obj`` (``this``, parameter 0, by default)."""

    function: int
    ops: List[tuple] = field(default_factory=list)
    style: int = STYLE_COPY
    obj: str = OBJ_THIS


@dataclass
class TruthTable:
    address: int
    end: int
    cls: str
    offset: int
    primary: int


@dataclass
class DataSection:
    name: str
    base: int
    kind: str
    data: bytearray = field(default_factory=bytearray)
    writable: bool = False

    @property
    def end(self) -> int:
        return self.base + len(self.data)


class Scenario:
    """A synthetic binary (see the module documentation)."""

    def __init__(self, abi: str = MSVC, ptrsize: int = 8, big_endian: bool = False, thumb: bool = False, *,
                 code_base: Optional[int] = None, seed: int = 0) -> None:
        self.abi = abi
        self.ptrsize = ptrsize
        self.big_endian = big_endian
        self.thumb = thumb
        self.rng = random.Random(seed)
        self.code_base = code_base if code_base is not None else (0x140001000 if ptrsize == 8 else 0x401000)
        self.code_size = 0
        self.functions: Dict[int, int] = {}
        self.function_names: Dict[int, str] = {}
        self.undiscovered: Set[int] = set()
        self.externs: Dict[int, str] = {}
        self.sections: List[DataSection] = []
        self.symbols: List[Tuple[int, str, str]] = []
        self.bodies: List[Body] = []
        self.truth: List[TruthTable] = []
        self.truth_edges: Set[Tuple[int, int, int]] = set()
        self.code_refs: List[Tuple[int, int, int]] = []
        self.data_refs: List[Tuple[int, int]] = []
        self.pure_stub: Optional[int] = None
        self.allocator_stub: Optional[int] = None
        self.consumer_stub: Optional[int] = None
        self.decoys: List[Tuple[int, int, str]] = []
        self._got: Optional[DataSection] = None
        self.fmt = (">" if big_endian else "<") + ("Q" if ptrsize == 8 else "I")

    # ------------------------------------------------------------------ code

    def function(self, size: int = 0x40, name: Optional[str] = None, *, discovered: bool = True) -> int:
        size = max(0x20, size)
        start = self.code_base + self.code_size
        self.code_size += (size + 0xF) & ~0xF
        if discovered:
            self.functions[start] = size
        else:
            self.undiscovered.add(start)
        if name:
            self.function_names[start] = name
        return start

    @property
    def extern_base(self) -> int:
        """The synthetic extern area (below the code), where a loader places imported symbols."""
        return self.code_base - 0x1000

    def extern(self, name: str) -> int:
        address = self.extern_base + 0x10 * len(self.externs)
        self.externs[address] = name
        return address

    def pure(self) -> int:
        """The pure-virtual stub: a local ``_purecall`` (MSVC) or the extern ``__cxa_pure_virtual`` (Itanium)."""
        if self.pure_stub is None:
            self.pure_stub = self.function(0x20, "_purecall") if self.abi == MSVC else self.extern("__cxa_pure_virtual")
        return self.pure_stub

    def allocator(self) -> int:
        """``operator new``: the function whose result an inlined heap construction writes to."""
        if self.allocator_stub is None:
            self.allocator_stub = self.function(0x20, "operator_new")
        return self.allocator_stub

    def consumer(self) -> int:
        """A function that a local object is passed to by address after its construction (``use(&obj)``)."""
        if self.consumer_stub is None:
            self.consumer_stub = self.function(0x20, "use_object")
        return self.consumer_stub

    def code_value(self, target: int) -> int:
        """The pointer value that reaches ``target`` (the Thumb bit is set for local code)."""
        if self.thumb and target not in self.externs:
            return target | 1
        return target

    # ------------------------------------------------------------------ data

    def section(self, name: str, kind: str, *, writable: bool = False) -> DataSection:
        """A new data section 256 KiB after the previous one (room to grow; ``regions`` checks for overlaps)."""
        last = max([s.base + 0x40000 for s in self.sections] + [self.code_base + 0x100000])
        base = (last + 0xFFF) & ~0xFFF
        section = DataSection(name, base, kind, bytearray(), writable)
        self.sections.append(section)
        return section

    def got(self) -> DataSection:
        if self._got is None:
            self._got = self.section(".got", DATA, writable=True)
        return self._got

    def put(self, section: DataSection, values: Sequence[int]) -> int:
        """Append pointer-sized ``values``; the address of the first."""
        while len(section.data) % self.ptrsize:
            section.data.append(0)
        address = section.end
        for value in values:
            section.data += struct.pack(self.fmt, value & ((1 << (8 * self.ptrsize)) - 1))
        return address

    def blob(self, section: DataSection, data: bytes) -> int:
        while len(section.data) % self.ptrsize:
            section.data.append(0)
        address = section.end
        section.data += data
        return address

    def table(self, section: DataSection, cls: str, targets: Sequence[int], *, offset: int = 0,
              primary: Optional[int] = None, header: bool = True, symbol: Optional[str] = None,
              raw_symbol: Optional[str] = None) -> int:
        """Lay out a virtual table (with the Itanium offset-to-top/typeinfo pair when the ABI has it)."""
        if self.abi == ITANIUM and header:
            start = self.put(section, [-offset, 0])
            address = section.end
        else:
            start = address = section.end
        self.put(section, [self.code_value(t) for t in targets])
        self.truth.append(TruthTable(address, address + len(targets) * self.ptrsize, cls, offset,
                                     primary if primary is not None else address))
        if symbol is not None or raw_symbol is not None:
            self.symbols.append((start if self.abi == ITANIUM else address, symbol or "", raw_symbol or ""))
        return address

    def got_entry(self, target: int) -> int:
        slot = self.put(self.got(), [target])
        self.data_refs.append((slot, target))
        return slot

    # ------------------------------------------------------------------ bodies

    def body(self, ops: Sequence[tuple], style: int = STYLE_COPY, name: Optional[str] = None,
             obj: str = OBJ_THIS) -> int:
        if obj == OBJ_NEW:
            self.allocator()
        elif obj == OBJ_LOCAL:
            self.consumer()
        start = self.function(0x20 + 0x10 * len(ops), name)
        self.bodies.append(Body(start, list(ops), style, obj))
        return start

    @staticmethod
    def site(body: Body, index: int) -> int:
        return body.function + 8 + 8 * index

    # ------------------------------------------------------------------ core inputs

    def regions(self) -> List[Region]:
        code = Region(self.code_base, b"\xcc" * max(self.code_size, 0x10), ".text", True, False, True)
        assert self.code_base + self.code_size <= min([s.base for s in self.sections] or [1 << 64]), "code overflow"
        spans = sorted((s.base, s.end) for s in self.sections)
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "fixture sections overlap"
        out = [code]
        for section in self.sections:
            if section.data:
                out.append(Region(section.base, bytes(section.data), section.name, True, section.writable, False))
        return out

    def image(self) -> MemoryImage:
        return MemoryImage(self.regions(), ptrsize=self.ptrsize, big_endian=self.big_endian)

    def codemap(self) -> CodeMap:
        spans = [(start, start + size) for start, size in self.functions.items()]
        pure = [a for a, n in self.function_names.items() if n == "_purecall"]
        return CodeMap(self.functions, spans, [(self.code_base, self.code_base + max(self.code_size, 0x10))],
                       self.externs, pure=pure, alignment=2 if self.thumb else 1, thumb=self.thumb)

    def ranges(self) -> List[ScanRange]:
        return [ScanRange(s.base, s.end, s.name, s.kind) for s in self.sections if s is not self._got and s.data]

    def core_symbols(self) -> List[Symbol]:
        return [Symbol(address, name, raw, SYM_DATA) for address, name, raw in self.symbols]

    def got_value(self, slot: int) -> int:
        for section in self.sections:
            if section.base <= slot < section.end:
                offset = slot - section.base
                return struct.unpack(self.fmt, bytes(section.data[offset:offset + self.ptrsize]))[0]
        raise KeyError(slot)

    def facts(self) -> Tuple[Dict[int, RefInfo], List[VptrStore], List[CtorCall]]:
        """What a perfect reading of the IL gives: references, vptr stores and constructor calls."""
        code: Dict[int, Set[Tuple[int, int]]] = {}
        data: Dict[int, Set[int]] = {}
        got: Dict[int, Set[int]] = {}
        stores: List[VptrStore] = []
        calls: List[CtorCall] = []
        for body in self.bodies:
            # this is parameter 0; a heap or local object is a pointer of its own (base 1, no parameter)
            base, param = (0, 0) if body.obj == OBJ_THIS else (1, -1)
            for index, op in enumerate(body.ops):
                site = self.site(body, index)
                if op[0] == STORE:
                    _kind, offset, table = op
                    code.setdefault(table, set()).add((site, body.function))
                    stores.append(VptrStore(body.function, site, index, base, param, offset, table, body.obj))
                elif op[0] == GOT_STORE:
                    _kind, offset, slot, delta = op
                    code.setdefault(slot, set()).add((site, body.function))
                    stores.append(VptrStore(body.function, site, index, base, param, offset,
                                            self.got_value(slot) + delta, body.obj))
                elif op[0] == CALL:
                    _kind, callee, offset = op
                    calls.append(CtorCall(body.function, site, index, callee, base, offset, param))
        for site, target, function in self.code_refs:
            code.setdefault(target, set()).add((site, function))
        got_section = self._got
        for source, target in self.data_refs:
            data.setdefault(target, set()).add(source)
            if got_section is not None and got_section.base <= source < got_section.end:
                got.setdefault(target, set()).add(source)
        refs = {address: RefInfo(tuple(sorted(code.get(address, ()))), tuple(sorted(data.get(address, ()))),
                                 tuple(sorted(got.get(address, ())))) for address in set(code) | set(data)}
        return refs, stores, calls


# --------------------------------------------------------------------------- hand-made scenarios


def msvc_pair(ptrsize: int = 8) -> Tuple[Scenario, Dict[str, int]]:
    """MSVC ``/GR-``: Base (3 slots, one pure) and Derived (4 slots) laid out back to back, with ctors and dtors."""
    sc = Scenario(MSVC, ptrsize)
    rdata = sc.section(".rdata", CONST)
    pure = sc.pure()
    f = [sc.function() for _ in range(6)]
    sc.put(rdata, [0])
    base = sc.table(rdata, "Base", [f[0], pure, f[1]])
    derived = sc.table(rdata, "Derived", [f[0], f[2], f[1], f[3]])
    sc.put(rdata, [0])
    base_ctor = sc.body([(STORE, 0, base)], STYLE_COPY if ptrsize == 8 else STYLE_STRUCT)
    derived_ctor = sc.body([(CALL, base_ctor, 0), (STORE, 0, derived)], STYLE_COPY if ptrsize == 8 else STYLE_STRUCT)
    base_dtor = sc.body([(STORE, 0, base)])
    derived_dtor = sc.body([(STORE, 0, derived), (CALL, base_dtor, 0)])
    sc.truth_edges.add((derived, base, 0))
    return sc, dict(base=base, derived=derived, base_ctor=base_ctor, derived_ctor=derived_ctor, base_dtor=base_dtor,
                    derived_dtor=derived_dtor, f0=f[0], f1=f[1], f2=f[2], f3=f[3], pure=pure)


def itanium_mi(ptrsize: int = 8, *, got: bool = True) -> Tuple[Scenario, Dict[str, int]]:
    """Itanium ``-fno-rtti``: A, B and C : A, B (secondary vptr at +16), C's ctor loads its table through the GOT."""
    sc = Scenario(ITANIUM, ptrsize)
    relro = sc.section(".data.rel.ro", RELRO, writable=True)
    pure = sc.pure()
    f = [sc.function() for _ in range(8)]
    a = sc.table(relro, "A", [f[0], f[1]])
    b = sc.table(relro, "B", [pure, f[2]])
    second = 2 * ptrsize
    c = sc.table(relro, "C", [f[0], f[3], f[4]])
    c_b = sc.table(relro, "C", [f[5], f[2]], offset=second, primary=c)
    sc.put(relro, [0])
    a_ctor = sc.body([(STORE, 0, a)])
    b_ctor = sc.body([(STORE, 0, b)])
    if got:
        slot = sc.got_entry(c - 2 * ptrsize)
        c_ops = [(CALL, a_ctor, 0), (CALL, b_ctor, second), (GOT_STORE, 0, slot, 2 * ptrsize), (STORE, second, c_b)]
    else:
        c_ops = [(CALL, a_ctor, 0), (CALL, b_ctor, second), (STORE, 0, c), (STORE, second, c_b)]
    c_ctor = sc.body(c_ops)
    sc.truth_edges |= {(c, a, 0), (c_b, b, second)}
    return sc, dict(a=a, b=b, c=c, c_b=c_b, a_ctor=a_ctor, b_ctor=b_ctor, c_ctor=c_ctor, pure=pure, f0=f[0],
                    f2=f[2], second=second)


def add_decoys(sc: Scenario, section, rng: random.Random, count: int = 12) -> None:
    """Jump tables, initializer arrays, C function-pointer structs, strings and stray code pointers."""
    for number in range(count):
        kind = number % 5
        start = sc.function(0x200)
        if kind == 0:  # a jump table into a function body
            address = sc.put(section, [0] + [sc.code_value(start + 0x10 + 0x18 * i) for i in range(6)] + [0])
            user = sc.function()
            sc.code_refs.append((user + 4, address + sc.ptrsize, user))
            sc.decoys.append((address, section.end, "jump table"))
        elif kind == 1:  # an initializer array (referenced at its sentinels)
            funcs = [sc.function() for _ in range(rng.randint(2, 5))]
            first = sc.put(section, [0])
            sc.put(section, [sc.code_value(f) for f in funcs])
            last = sc.put(section, [0])
            user = sc.function()
            sc.code_refs += [(user + 4, first, user), (user + 12, last, user)]
            sc.decoys.append((first, section.end, "initializer array"))
        elif kind == 2:  # a C struct of function pointers stored at offset 8 of an object
            funcs = [sc.function() for _ in range(3)]
            sc.put(section, [0])
            address = sc.put(section, [sc.code_value(funcs[0]), sc.code_value(funcs[1]), 0,
                                       section.base, sc.code_value(funcs[2]), 0])
            sc.body([(STORE, 8, address)])
            sc.decoys.append((address, section.end, "ops struct"))
        elif kind == 3:  # text
            text = bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz ._%") for _ in range(rng.randint(8, 40))) + b"\0"
            address = sc.blob(section, text)
            sc.decoys.append((address, section.end, "string"))
        else:  # a lone code pointer between data
            address = sc.put(section, [0x1234, sc.code_value(sc.function()), 0x5678])
            sc.decoys.append((address, section.end, "stray pointer"))
        sc.put(section, [0])


# --------------------------------------------------------------------------- random class forests


@dataclass
class FakeClass:
    name: str
    parent: Optional["FakeClass"]
    parent2: Optional["FakeClass"]
    slots: List[int]
    secondary: List[int] = field(default_factory=list)
    primary_table: int = 0
    secondary_table: int = 0
    ctor: int = 0
    dtor: int = 0
    root: Optional["FakeClass"] = None
    #: ``__declspec(novtable)`` / ``ATL_NO_VTABLE``: its constructor stores no vptr and it has no table.
    novtable: bool = False


def forest(abi: str, ptrsize: int = 8, *, big_endian: bool = False, thumb: bool = False, classes: int = 200,
           seed: int = 0, decoys: int = 20, got: bool = False, adversarial: bool = False) -> Scenario:
    """``classes`` random classes (single and multiple inheritance, pure slots, inlined base constructors).

    Every call-based base relation is recorded in ``truth_edges``.  With
    ``adversarial`` the layout also has what optimized builds do: 40% of the
    leaf classes are only constructed inline, into the result of ``operator
    new`` or into a local, 30% of the destructors store no vptr, some abstract
    roots are ``novtable`` (no table at all), identical functions are folded
    into one shared slot target, and 10% of the slot targets were not found by
    analysis.
    """
    rng = random.Random(seed)
    sc = Scenario(abi, ptrsize, big_endian, thumb, seed=seed)
    section = sc.section(".rdata" if abi == MSVC else ".data.rel.ro", CONST if abi == MSVC else RELRO,
                         writable=abi != MSVC)
    pure = sc.pure()
    folded = [sc.function(0x20) for _ in range(3)] if adversarial else []

    def target() -> int:
        """A new slot function (adversarial: sometimes a folded shared one, or one analysis did not find)."""
        if adversarial:
            choice = rng.random()
            if choice < 0.1:
                return rng.choice(folded)
            if choice < 0.2:
                return sc.function(discovered=False)
        return sc.function()

    made: List[FakeClass] = []
    for number in range(classes):
        parent = rng.choice(made) if made and rng.random() < 0.7 else None
        parent2 = None
        if parent is not None and rng.random() < 0.15:
            roots = [c for c in made if c.parent is None and c.parent2 is None and c is not parent.root and
                     c is not parent]
            parent2 = rng.choice(roots) if roots else None
        if parent is None:
            slots = [pure if rng.random() < 0.15 else target() for _ in range(rng.randint(1, 8))]
        else:
            slots = []
            for inherited in parent.slots:
                if inherited == pure:
                    slots.append(target() if rng.random() < 0.85 else pure)
                else:
                    slots.append(target() if rng.random() < 0.3 else inherited)
            slots += [target() for _ in range(rng.randint(0, 3))]
        cls = FakeClass(f"C{number}", parent, parent2, slots)
        cls.root = parent.root if parent is not None else cls
        cls.novtable = adversarial and parent is None and pure in slots and rng.random() < 0.3
        if parent2 is not None:
            cls.secondary = [target() if rng.random() < 0.5 else t for t in parent2.slots]
            cls.secondary = [target() if t == pure else t for t in cls.secondary]
        made.append(cls)
    order = list(made)
    rng.shuffle(order)
    second = 2 * ptrsize
    for cls in order:
        if rng.random() < 0.25:
            sc.put(section, [0])
        if not cls.novtable:
            cls.primary_table = sc.table(section, cls.name, cls.slots)
        if cls.parent2 is not None:
            cls.secondary_table = sc.table(section, cls.name, cls.secondary, offset=second, primary=cls.primary_table)
    sc.put(section, [0])
    parents = {id(c.parent) for c in made} | {id(c.parent2) for c in made}
    # constructors and destructors, bases first
    for cls in made:
        inline = cls.parent is not None and cls.parent2 is None and rng.random() < 0.15
        style = rng.choice((STYLE_COPY, STYLE_STRUCT, STYLE_DIRECT))
        own: List[tuple] = []
        if cls.novtable:
            pass  # a novtable constructor stores nothing
        elif got and abi == ITANIUM and rng.random() < 0.3:
            slot = sc.got_entry(cls.primary_table - 2 * ptrsize)
            own.append((GOT_STORE, 0, slot, 2 * ptrsize))
        else:
            own.append((STORE, 0, cls.primary_table))
        if cls.parent2 is not None:
            own.append((STORE, second, cls.secondary_table))
        ctor_ops: List[tuple] = []
        dtor_tail: List[tuple] = []
        if cls.parent is not None:
            if inline:
                if not cls.parent.novtable:
                    ctor_ops.append((STORE, 0, cls.parent.primary_table))
                    dtor_tail.append((STORE, 0, cls.parent.primary_table))
            else:
                ctor_ops.append((CALL, cls.parent.ctor, 0))
                dtor_tail.append((CALL, cls.parent.dtor, 0))
                if not cls.parent.novtable and not cls.novtable:
                    sc.truth_edges.add((cls.primary_table, cls.parent.primary_table, 0))
        if cls.parent2 is not None:
            ctor_ops.append((CALL, cls.parent2.ctor, second))
            dtor_tail.insert(0, (CALL, cls.parent2.dtor, second))
            if not cls.parent2.novtable:
                sc.truth_edges.add((cls.secondary_table, cls.parent2.primary_table, second))
        obj = OBJ_THIS
        if adversarial and id(cls) not in parents and not cls.novtable and rng.random() < 0.4:
            obj = OBJ_NEW if rng.random() < 0.5 else OBJ_LOCAL  # only ever constructed inline by its users
        cls.ctor = sc.body(ctor_ops + own, style, obj=obj)
        bare_dtor = adversarial and rng.random() < 0.3  # the vptr store was removed as a dead store
        cls.dtor = sc.body((own if not bare_dtor else []) + dtor_tail, style)
    if decoys:
        add_decoys(sc, section, rng, decoys)
    return sc
