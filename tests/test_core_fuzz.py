"""Seeded mutation fuzzing: hostile input only ever produces ParseError (or a result), never a crash or a hang.

Every parser gets at least 2000 mutations: the memory image (through the run
search, at several window sizes, and the whole pipeline, with mutated facts,
symbols, code maps, region shapes, search ranges and type states), the byte
reader, symbol names, the code map, the hierarchy inference and the reports.
With ``VTABLE_HUNTER_PERF=1`` each iteration must also finish under a CPU-time
bound (never in the default run), and a watchdog ends the process with a
traceback instead of letting a real hang block the run.
"""

from __future__ import annotations

import contextlib
import faulthandler
import os
import random
import struct
import time

import pytest

from vtable_hunter.core import names, report
from vtable_hunter.core.codemap import CodeMap
from vtable_hunter.core.errors import ParseError
from vtable_hunter.core.hierarchy import MAX_OVERWRITES, infer
from vtable_hunter.core.hunt import MAX_VBASE_WORDS, Hunter, hunt, hunt_at
from vtable_hunter.core.memory import DEFAULT_WINDOW, ByteReader, MemoryImage, Region, merge_spans, split_executable
from vtable_hunter.core.model import (APPLY, CONST, FUNC, ITANIUM, MAX_VPTR_OFFSET, MSVC, STATES, SYM_DATA,
                                      TABLE_KINDS, TYPE_ABSENT, TYPE_EMPTY, TYPE_OTHER, TYPE_OURS, TYPE_STRUCT,
                                      CtorCall, Edge, ExistingType, HuntOptions, HuntResult, RefInfo, ScanRange, Slot,
                                      Symbol, Table, TablePlan, VptrStore, vptr_offset_ok)
from vtable_hunter.core.names import MAX_COMPONENT_CHARS, MAX_COMPONENTS
from vtable_hunter.core.scan import explicit_run, find_runs, itanium_header

from vtfixtures import Scenario, forest, itanium_mi, msvc_pair

ITERATIONS = 2000
#: CPU seconds one iteration may take (an algorithmic regression, not a slow machine, exceeds it).
ITERATION_SECONDS = 2.0
#: Wall-clock seconds after which a hung test ends the process with a traceback.
WATCHDOG_SECONDS = 600
STAMPS = (0, 1, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 1 << 63, -16 & 0xFFFFFFFFFFFFFFFF,
          -(1 << 30) & 0xFFFFFFFFFFFFFFFF)
HOSTILE_OFFSETS = (0, 8, 16, -8, 3, 12, 1 << 40, MAX_VPTR_OFFSET, MAX_VPTR_OFFSET + 8, 0x7FFFFFFFFFFF0000)
HOSTILE_PIECES = ("A", "::", "<", ">", "{for `", "'}", "`", "\x00", "\n", "\u202e", "x" * 300, "??_7", "@@6B@",
                  "_vtable_for_", "vtable for ", "_ZTV3Foo", "|", "#", "(anonymous namespace)", "B<int>")
TYPE_STATES = (TYPE_ABSENT, TYPE_EMPTY, TYPE_STRUCT, TYPE_OTHER, TYPE_OURS, "bogus", None)


@contextlib.contextmanager
def watchdog(seconds: int = WATCHDOG_SECONDS):
    faulthandler.dump_traceback_later(seconds, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def _bases():
    out = []
    for sc in (msvc_pair()[0], msvc_pair(4)[0], itanium_mi()[0], itanium_mi(4, got=False)[0],
               forest(MSVC, classes=12, seed=3, decoys=5), forest("itanium", 4, big_endian=True, classes=12, seed=4),
               forest("itanium", 4, thumb=True, classes=12, seed=5, decoys=5)):
        refs, stores, calls = sc.facts()
        code_values = sorted(sc.functions)
        out.append((sc, sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), refs, stores, calls, code_values))
    return out


BASES = _bases()


def mutate(image: MemoryImage, rng: random.Random, code_values) -> MemoryImage:
    regions = []
    for region in image.regions:
        data = bytearray(region.data)
        if data and not region.executable:
            for _ in range(rng.randint(1, 16)):
                position = rng.randrange(len(data))
                choice = rng.random()
                if choice < 0.4:
                    data[position] ^= 1 << rng.randrange(8)
                elif choice < 0.8:
                    position -= position % image.ptrsize
                    value = rng.choice(STAMPS + tuple(code_values[:8]) + (rng.getrandbits(64),))
                    if rng.random() < 0.3 and code_values:
                        value = rng.choice(code_values) + rng.randrange(-3, 4)
                    packed = struct.pack(image.order + ("Q" if image.ptrsize == 8 else "I"),
                                         value & ((1 << (8 * image.ptrsize)) - 1))
                    data[position:position + image.ptrsize] = packed[:len(data) - position]
                else:
                    data[position] = rng.getrandbits(8)
            if rng.random() < 0.08:
                del data[rng.randrange(len(data)):]
        regions.append(Region(region.start, bytes(data), region.name, region.readable, region.writable,
                              region.executable))
    # region shapes: overlaps, empty regions, negative starts and ends past the 64-bit address space
    for _ in range(rng.choice((0, 0, 0, 1, 3, 12))):
        shape = rng.random()
        anchor = rng.choice(regions).start if regions else 0
        if shape < 0.4:
            regions.append(Region(anchor + rng.randrange(-64, 64), bytes(rng.getrandbits(8) for _ in range(64)),
                                  writable=rng.random() < 0.5, executable=rng.random() < 0.2))
        elif shape < 0.55:
            regions.append(Region(anchor + rng.randrange(256), b""))
        elif shape < 0.7:
            regions.append(Region(-rng.randrange(1, 1 << 20), bytes(32)))
        elif shape < 0.85:
            regions.append(Region((1 << 64) - rng.randrange(1, 64), bytes(64)))
        else:
            regions.append(Region(anchor, bytes(rng.getrandbits(8) for _ in range(rng.randrange(1, 512)))))
    return MemoryImage(regions, ptrsize=image.ptrsize, big_endian=image.big_endian)


def mutate_codemap(sc, base: CodeMap, rng: random.Random) -> CodeMap:
    """Removed or extra function starts, other alignments, the Thumb flag flipped, hostile extern names."""
    if rng.random() < 0.5:
        return base
    starts = [s for s in sc.functions if rng.random() > 0.2]
    starts += [rng.choice((rng.getrandbits(32), sc.code_base + rng.randrange(sc.code_size or 16),
                           rng.choice(sc.sections).base + rng.randrange(64) if sc.sections else 0))
               for _ in range(rng.randint(0, 6))]
    spans = [(s, s + sc.functions.get(s, 0x20)) for s in starts]
    execs = [(sc.code_base, sc.code_base + max(sc.code_size, 0x10))]
    if rng.random() < 0.2 and sc.sections:  # data marked executable
        section = rng.choice(sc.sections)
        execs.append((section.base, section.base + max(1, len(section.data))))
    externs = dict(sc.externs)
    for _ in range(rng.randint(0, 3)):
        externs[rng.getrandbits(32)] = "".join(rng.choice(HOSTILE_PIECES) for _ in range(3))
    pure = [a for a, n in sc.function_names.items() if n == "_purecall"] + [rng.getrandbits(32)]
    return CodeMap(starts, spans, execs, externs, pure=pure, alignment=rng.choice((1, 2, 3, 4, 0)),
                   thumb=sc.thumb if rng.random() < 0.8 else not sc.thumb)


def mutate_symbols(sc, symbols, rng: random.Random, targets):
    """Anchors at random, negative or huge addresses, with control characters, 64+ components and {for} bases."""
    out = list(symbols) if rng.random() < 0.8 else []
    for _ in range(rng.randint(0, 8)):
        address = rng.choice(list(targets) + [0, -8, (1 << 64) + 8, rng.getrandbits(64)] +
                             [t + rng.choice((-16, -8, 8, 16)) for t in targets])
        pieces = "".join(rng.choice(HOSTILE_PIECES) for _ in range(rng.randint(1, 6)))
        name = rng.choice((
            pieces,
            "_vtable_for_" + pieces + "{for `" + pieces + "'}",
            "vtable for " + "::".join(["N"] * rng.randint(1, 70)),
            "::".join(pieces for _ in range(rng.randint(1, 3))) + "::`vftable'{for `" + pieces + "'}",
            "??_7" + "@".join("Z" * rng.randint(1, 3) for _ in range(rng.randint(1, 70))) + "@@6B@",
            "_ZTV" + str(len(pieces)) + pieces,
        ))
        out.append(Symbol(address, name, rng.choice(("", name)), SYM_DATA))
    if rng.random() < 0.3:
        rng.shuffle(out)
    return out


def mutate_ranges(ranges, rng: random.Random):
    out = list(ranges)
    for _ in range(rng.choice((0, 0, 1, 2))):
        start = rng.choice((0, rng.getrandbits(32), (1 << 64) - 64, rng.getrandbits(64)))
        out.append(ScanRange(start, start + rng.choice((0, 8, 64, 1 << 20, 1 << 65)), "fuzz", "raw"))
    return out


def mutate_facts(rng: random.Random, refs, stores, calls, targets):
    pool = list(targets) + [rng.getrandbits(32) for _ in range(4)]
    refs = dict(refs)
    for _ in range(rng.randint(0, 6)):
        refs[rng.choice(pool)] = RefInfo(((rng.getrandbits(32), rng.choice(pool)),), (rng.getrandbits(16),),
                                         (rng.getrandbits(16),) if rng.random() < 0.3 else ())
    stores = list(stores)
    for _ in range(rng.randint(0, 12)):
        stores.append(VptrStore(rng.choice(pool), rng.getrandbits(16), rng.randrange(-3, 50), rng.randrange(4),
                                rng.choice((-1, 0, 1)), rng.choice(HOSTILE_OFFSETS), rng.choice(pool),
                                rng.choice(("", "param", "local", "new", "global", "junk"))))
    primaries = [s for s in stores if s.offset == 0]
    for _ in range(rng.randint(0, 4) if primaries else 0):  # secondary candidates beside a primary store
        first = rng.choice(primaries)
        stores.append(VptrStore(first.function, first.site + 4, first.order + 1, first.base, first.base_param,
                                rng.choice(HOSTILE_OFFSETS[1:]), rng.choice(pool)))
    calls = list(calls)
    for _ in range(rng.randint(0, 12)):
        calls.append(CtorCall(rng.choice(pool), rng.getrandbits(16), rng.randrange(-3, 50), rng.choice(pool),
                              rng.randrange(4), rng.choice(HOSTILE_OFFSETS), rng.choice((-1, 0))))
    if rng.random() < 0.3:
        rng.shuffle(stores)
    return refs, stores, calls


def _check_limits(result: HuntResult) -> None:
    assert all(cls.size <= MAX_VPTR_OFFSET + result.ptrsize for cls in result.classes)
    assert all(vptr_offset_ok(offset, result.ptrsize) for cls in result.classes for offset, _a, _n in cls.vptrs)
    assert all(vptr_offset_ok(edge.offset, result.ptrsize) for edge in result.edges)
    for plan in result.tables:
        assert 0 <= plan.vptr_offset <= MAX_VPTR_OFFSET
        for name in (plan.class_name, plan.type_name if plan.writes else ()):
            assert len(name) <= MAX_COMPONENTS and all(len(part) <= MAX_COMPONENT_CHARS for part in name), name
    for cls in result.classes:
        assert 1 <= len(cls.name) < MAX_COMPONENTS and all(len(part) <= MAX_COMPONENT_CHARS for part in cls.name)


@pytest.mark.parametrize("seed", range(4))
def test_mutated_images_and_facts_through_the_pipeline(seed):
    rng = random.Random(seed * 7919 + 13)
    started = time.process_time()
    with watchdog():
        for _ in range(ITERATIONS // 4 + 1):
            begun = time.process_time()
            sc, image, cmap, ranges, symbols, refs, stores, calls, code_values = rng.choice(BASES)
            mutated = mutate(image, rng, code_values)
            targets = [t.address for t in sc.truth]
            codes = mutate_codemap(sc, cmap, rng)
            hostile_symbols = mutate_symbols(sc, symbols, rng, targets)
            search = mutate_ranges(ranges, rng)
            refs2, stores2, calls2 = mutate_facts(rng, refs, stores, calls, targets)
            existing = {}
            for _ in range(2):  # also the class a stored state records (a hostile one included)
                name = rng.choice((("A", "VTable"), (), ("\x00|`",) * 3))
                existing[rng.choice(targets)] = ExistingType(0, rng.choice(STATES), name, 0,
                                                             rng.choice(((), name[:-1], ("B",))))
            options = HuntOptions(sc.abi, rng.randrange(0, 101), rng.randint(1, 4), rng.randint(1, 50),
                                  rng.choice((1, 2, 64, 4096)))
            # a search over data never raises: only an explicit start may be refused (ParseError)
            result = hunt(mutated, codes, search, hostile_symbols, options, refs=refs2, stores=stores2, calls=calls2,
                          existing=existing, function_names={v: rng.choice(("sub_1", "A::b", "\x00\n|`"))
                                                             for v in code_values[:3]},
                          type_state=lambda _name: rng.choice(TYPE_STATES))
            assert isinstance(result, HuntResult) and len(result.tables) <= options.max_tables
            _check_limits(result)
            text = report.markdown(result, "fuzz")
            assert len(text) < 4_000_000 and isinstance(report.plaintext(result, "fuzz"), str)
            start = rng.choice(targets + [0, 3, image.start, rng.getrandbits(64)])
            try:
                explicit = hunt_at(start, mutated, codes, hostile_symbols, options, refs=refs2)
                assert len(explicit.tables) <= 1
                _check_limits(explicit)
            except ParseError:
                pass
            try:
                explicit_run(mutated, codes, start, abi=sc.abi)
            except ParseError:
                pass
            # windows of any size give the same runs
            max_slots = rng.choice((1, 3, 4096))
            split_long = rng.random() < 0.5
            window = rng.choice((8, 16, 24, 40, DEFAULT_WINDOW))
            runs = find_runs(mutated, search, codes, abi=sc.abi, max_slots=max_slots, split_long=split_long,
                             window=window)
            assert all(run.slots for run in runs)
            assert runs == find_runs(mutated, search, codes, abi=sc.abi, max_slots=max_slots, split_long=split_long,
                                     window=DEFAULT_WINDOW)
            if os.environ.get("VTABLE_HUNTER_PERF") == "1":
                assert time.process_time() - begun < ITERATION_SECONDS
    if os.environ.get("VTABLE_HUNTER_PERF") == "1":
        assert time.process_time() - started < 120


WIDTHS = {"u8": 1, "u16": 2, "u32": 4, "u64": 8}
FORMATS = {1: "B", 2: "H", 4: "I", 8: "Q"}


def test_byte_reader_random_reads():
    rng = random.Random(99)
    for _ in range(ITERATIONS):
        length = rng.choice((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 64, 256))
        data = bytes(rng.getrandbits(8) for _ in range(length))
        base = rng.choice((0, 0x1000, 1 << 40))
        order = rng.choice("<>")
        ptrsize = rng.choice((4, 8))
        reader = ByteReader(memoryview(data), base, order, ptrsize)
        address = base + rng.randrange(-16, length + 16)
        method = rng.choice(("read", "window", "u8", "u16", "u32", "u64", "ptr", "sptr"))
        if method in ("read", "window"):
            size = rng.randrange(-4, length + 16)
            try:
                value = getattr(reader, method)(address, size)
            except ParseError:
                assert size < 0 or not reader.contains(address, size)
            else:
                assert size >= 0 and reader.contains(address, size)
                assert bytes(value) == data[address - base:address - base + size]
            continue
        width = WIDTHS.get(method, ptrsize)
        try:
            value = getattr(reader, method)(address)
        except ParseError:
            assert not reader.contains(address, width), (method, address - base, length)
        else:
            assert reader.contains(address, width)
            expected = struct.unpack_from(order + FORMATS[width], data, address - base)[0]
            if method == "sptr" and expected >> (8 * width - 1):
                expected -= 1 << (8 * width)
            assert value == expected


def test_symbol_names_never_raise():
    rng = random.Random(5)
    seeds = ["??_7Foo@Bar@@6B@", "??_7D@@6BB@@@", "Foo::`vftable'{for `Bar'}", "const A::`vftable'", "_ZTV3Foo",
             "_ZTVN2ns3FooE", "_ZTVSt9exception", "vtable for a::b<c>", "_vtable_for_X", "_vtable_for_X{for `Y'}",
             "Foo::bar(int) const", "sub_401000", "__imp___purecall", "~Foo"]
    # non-ASCII digits (Arabic-Indic, fullwidth, Devanagari, superscript) pass str.isdigit but are no length
    alphabet = "?@_$`'{}<>()[]:,. 0123456789abcXYZ\x00\n\u00e9\u200b\ud7ff\u4e2d\u0660\uff10\u0967\u00b2"
    for number in range(ITERATIONS):
        text = list(rng.choice(seeds))
        for _ in range(rng.randint(0, 8)):
            choice = rng.random()
            position = rng.randrange(len(text) + 1)
            if choice < 0.4:
                text.insert(position, rng.choice(alphabet))
            elif choice < 0.7 and text:
                del text[min(position, len(text) - 1)]
            elif text:
                text[min(position, len(text) - 1)] = rng.choice(alphabet)
        candidate = "".join(text)
        if number % 97 == 0:
            candidate = candidate * rng.randint(100, 2000)
        parsed = names.parse_vtable_symbol(candidate)
        assert parsed is None or (parsed.components and all(parsed.components) and
                                  len(parsed.components) <= MAX_COMPONENTS and all(parsed.for_base) and
                                  len(parsed.for_base) <= MAX_COMPONENTS)
        assert isinstance(names.is_pure_virtual(candidate), bool) and isinstance(names.is_default_name(candidate), bool)
        assert len(names.short_member(candidate)) <= names.MAX_MEMBER_CHARS
        assert len(names.sanitize_component(candidate, 64, number)) <= 64
        names.member_name(number % 7, candidate, set())


def _offset_word(value: int) -> bool:
    """A pointer-aligned virtual base or vcall offset of at most MAX_VPTR_OFFSET (64-bit words)."""
    offset = value - (1 << 64) if value >> 63 else value
    return not offset % 8 and abs(offset) <= MAX_VPTR_OFFSET


def test_virtual_base_anchors_on_hostile_groups():
    """Random words in front of an Itanium header: an anchor moves past them only onto a verified address point.

    The oracle: a ``_ZTV`` symbol on a group whose 1 to MAX_VBASE_WORDS
    leading words are all aligned offsets (no code pointer), followed by an
    offset-to-top of 0 and a null or data typeinfo, anchors the first slot;
    any other word in front, a nonzero offset-to-top or a code typeinfo
    leaves the symbol where it says.  Every anchor anywhere obeys the rules of
    the scan, whatever the symbol address.
    """
    rng = random.Random(43)
    mask = (1 << 64) - 1
    with watchdog():
        for number in range(ITERATIONS):
            sc = Scenario(ITANIUM)
            relro = sc.section(".data.rel.ro", CONST)
            f = [sc.function() for _ in range(3)]
            sc.put(relro, [0x77])  # not code: no run starts before the group
            words = (-8 & mask, 0, 8, 16, 24, 0x1000, -32 & mask, MAX_VPTR_OFFSET, -MAX_VPTR_OFFSET & mask,  # offsets
                     4, 12, MAX_VPTR_OFFSET + 8, 1 << 40, relro.base, f[2], mask)                      # anything else
            good = rng.random() < 0.5
            count = rng.choice((1, 2, 3, rng.randint(1, MAX_VBASE_WORDS), MAX_VBASE_WORDS, MAX_VBASE_WORDS + 1,
                                rng.randint(0, MAX_VBASE_WORDS + 4)))
            front = [rng.choice(words[:9] if good else words) for _ in range(count)]
            offset_to_top = 0 if good or rng.random() < 0.5 else rng.choice((-16 & mask, 8, 4))
            typeinfo = rng.choice((0, relro.base)) if good or rng.random() < 0.5 else f[2]
            group = sc.put(relro, front + [offset_to_top, typeinfo])
            point = sc.put(relro, [f[0], f[1]])
            sc.put(relro, [0x77])
            at = rng.choice((group, group, group, group + 8, group + 4, point - 16, point, relro.base, f[0],
                             relro.base + 0x100000))
            sc.symbols.append((at, "", rng.choice(("_ZTV1A", "_ZTVN2ns1AE"))))
            if rng.random() < 0.2:
                sc.symbols.append((group + 8 * rng.randrange(count + 3), "vtable for B", ""))
            image, cmap = sc.image(), sc.codemap()
            hunter = Hunter(image, cmap, sc.ranges(), sc.core_symbols(), HuntOptions(ITANIUM))
            anchors = hunter.anchors()
            run_starts = {run.start for run in hunter.runs()}
            for table, anchor in anchors.items():
                assert anchor.address_point_delta == table - anchor.address
                if table in (anchor.address, anchor.address + 16):
                    continue
                # moved past virtual base / vcall offsets: a run start with an offset-to-top 0 header behind them
                skipped = (table - anchor.address) // 8 - 2
                assert not (table - anchor.address) % 8 and 1 <= skipped <= MAX_VBASE_WORDS, (number, hex(table))
                assert table in run_starts
                header = itanium_header(image, table)
                assert header is not None and header.offset_to_top == 0 and header.address == table - 16
                for k in range(skipped):
                    value = image.try_ptr(anchor.address + 8 * k)
                    assert value is not None and _offset_word(value) and cmap.classify(value)[0] not in TABLE_KINDS
            if at == group and count and point in run_starts:  # (no word in front: the plain two-word header)
                well_formed = count <= MAX_VBASE_WORDS and all(_offset_word(w) and w != f[2] for w in front) \
                    and offset_to_top == 0 and typeinfo != f[2]
                found = anchors.get(point)
                assert (found is not None and found.address == group) == well_formed, (number, count, front)


def test_split_executable_on_random_spans():
    """Executable spans cut at data sections: the pieces tile each span, executable exactly outside the data."""
    rng = random.Random(47)
    for _ in range(ITERATIONS):
        spans = []
        for _ in range(rng.randint(0, 5)):
            lo = rng.randrange(0x400)
            spans.append((lo, lo + rng.randrange(-16, 0x200), rng.random() < 0.9, rng.random() < 0.5,
                          rng.random() < 0.6))
        data = [(lo, lo + rng.randrange(-16, 0x100)) for lo in (rng.randrange(0x500) for _ in range(rng.randint(0, 6)))]
        out = split_executable(spans, data)
        cuts = merge_spans(data)
        assert all(lo < hi for lo, hi, *_flags in out)  # no empty or inverted piece
        position = 0
        for lo, hi, readable, writable, executable in spans:
            covered = lo
            while covered < hi:
                piece = out[position]
                position += 1
                assert piece[0] == covered and piece[1] <= hi and piece[2:4] == (readable, writable)
                inside = any(a <= piece[0] < b for a, b in cuts)
                assert piece[4] == (executable and not inside)
                if executable:  # one side of every data boundary
                    assert not any(piece[0] < edge < piece[1] for a, b in cuts for edge in (a, b))
                covered = piece[1]
        assert position == len(out)


def test_code_maps_from_hostile_inputs():
    rng = random.Random(11)
    junk = (-1, "x", None, True, 1 << 70, 3.5)
    for _ in range(ITERATIONS):
        starts = [rng.choice((rng.getrandbits(20), rng.choice(junk))) for _ in range(rng.randint(0, 8))]
        spans = [rng.choice(((rng.getrandbits(20), rng.getrandbits(20)), (1, 2, 3), "ab", (rng.choice(junk), 4)))
                 for _ in range(rng.randint(0, 8))]
        execs = [(rng.getrandbits(20), rng.getrandbits(21)) for _ in range(rng.randint(0, 3))]
        externs = {rng.choice((rng.getrandbits(20), rng.choice(junk))): rng.choice(("__cxa_pure_virtual", "f", None))
                   for _ in range(rng.randint(0, 3))}
        cmap = CodeMap(starts, spans, execs, externs, pure=[rng.getrandbits(20)], alignment=rng.choice((1, 2, 4, 0, -3)),
                       thumb=rng.random() < 0.5)
        for _ in range(4):
            kind, target = cmap.classify(rng.choice((rng.getrandbits(21), 0, rng.getrandbits(64), -1)))
            assert kind in ("func", "extern", "pure", "code", "null", "other") and isinstance(target, int)


def _acyclic(edges) -> bool:
    parents = {}
    for edge in edges:
        parents.setdefault(edge.derived, []).append(edge.base)
    state = {}
    for start in list(parents):
        stack = [(start, iter(parents.get(start, ())))]
        state[start] = 1
        while stack:
            node, children = stack[-1]
            child = next(children, None)
            if child is None:
                state[node] = 2
                stack.pop()
            elif state.get(child) == 1:
                return False
            elif child not in state:
                state[child] = 1
                stack.append((child, iter(parents.get(child, ()))))
    return True


def test_hierarchy_inference_on_random_facts():
    rng = random.Random(23)
    with watchdog():
        for number in range(ITERATIONS):
            begun = time.process_time()
            big = number % 50 == 0  # sometimes enough tables and stores to reach the caps
            count = rng.randint(1, 80 if big else 8)
            ptrsize = rng.choice((4, 8))
            tables = {}
            for index in range(count):
                address = 0x1000 + 0x1000 * index
                slots = tuple(Slot(address + ptrsize * i, value, rng.choice((FUNC, "pure", "code")), value)
                              for i, value in enumerate(rng.choice((0x10, 0x20, 0x30, 0x40))
                                                        for _ in range(rng.randint(1, 64 if big else 4))))
                tables[address] = Table(address, address + ptrsize * len(slots), slots)
            functions = [0x900000 + 0x10 * i for i in range(rng.randint(1, 6))]
            stores = [VptrStore(rng.choice(functions), 0, rng.randrange(10), rng.randrange(2), rng.choice((0, -1)),
                                rng.choice((0, 0, ptrsize) + HOSTILE_OFFSETS), rng.choice(list(tables) + [0x5]))
                      for _ in range(rng.randint(0, 14))]
            if big:  # one location overwritten by many different tables in a row
                stores += [VptrStore(functions[0], 0, 100 + i, 0, 0, 0, rng.choice(list(tables)))
                           for i in range(rng.randint(MAX_OVERWRITES - 2, 4 * MAX_OVERWRITES))]
            calls = [CtorCall(rng.choice(functions), 0, rng.randrange(10), rng.choice(functions), rng.randrange(2),
                              rng.choice((0, ptrsize) + HOSTILE_OFFSETS), 0) for _ in range(rng.randint(0, 10))]
            edges, groups, notes = infer(tables, stores, calls, max_edges=rng.choice((1, 4, 64)), ptrsize=ptrsize)
            assert _acyclic(edges) and all(e.derived != e.base for e in edges)
            assert all(vptr_offset_ok(e.offset, ptrsize) for e in edges)
            assert all(secondary in tables and primary in tables and offset > 0 and vptr_offset_ok(offset, ptrsize)
                       for secondary, (primary, offset) in groups.items())
            assert len(notes) <= 201
            if os.environ.get("VTABLE_HUNTER_PERF") == "1":
                assert time.process_time() - begun < ITERATION_SECONDS


def test_hierarchy_stays_acyclic_once_the_cycle_budget_is_spent(monkeypatch):
    """Random call graphs (cycles included) with a tiny shared cycle-check budget: still no cycle, no crash."""
    from vtable_hunter.core import hierarchy

    rng = random.Random(53)
    with watchdog():
        for _ in range(ITERATIONS):
            monkeypatch.setattr(hierarchy, "MAX_CYCLE_WORK", rng.choice((0, 0, 1, 2, 4, 16, 1 << 25)))
            count = rng.randint(2, 12)
            tables = {}
            stores = []
            functions = [0x900000 + 0x100 * i for i in range(count)]
            for index in range(count):
                address = 0x1000 + 0x1000 * index
                slots = tuple(Slot(address + 8 * i, 0x10 + rng.randrange(6), FUNC, 0x10 + rng.randrange(6))
                              for i in range(rng.randint(1, 4)))
                tables[address] = Table(address, address + 8 * len(slots), slots)
                stores.append(VptrStore(functions[index], 0, 50, 0, 0, 0, address))
            calls = []
            for _ in range(rng.randint(1, 3 * count)):
                caller, callee = rng.choice(functions), rng.choice(functions)
                offset = rng.choice((0, 8, 16, 24))
                order = rng.randrange(40)
                calls.append(CtorCall(caller, order, order, callee, 0, offset, 0))
                if offset:  # the caller's table also overwrites that location after the call
                    stores.append(VptrStore(caller, order + 1, order + 1, 0, 0, offset,
                                            0x1000 + 0x1000 * functions.index(caller)))
            edges, _groups, notes = infer(tables, stores, calls, max_edges=rng.choice((4, 64)), ptrsize=8)
            assert _acyclic(edges) and all(e.derived != e.base for e in edges)
            assert all(vptr_offset_ok(e.offset, 8) for e in edges) and len(notes) <= 201


def test_reports_and_comments_with_hostile_names():
    rng = random.Random(31)
    pieces = ("|", "`", "\n", "\r", "#", "*", "<script>", "\x00", "\u202e", "a" * 300, "::", "[x](y)", "\\")
    for _ in range(ITERATIONS):
        name = tuple("".join(rng.choice(pieces) for _ in range(rng.randint(0, 4))) for _ in range(rng.randint(1, 3)))
        evidence = tuple("".join(rng.choice(pieces) for _ in range(3)) for _ in range(rng.randint(0, 3)))
        plan = TablePlan(0x100, 0x108, (Slot(0x100, 1, FUNC, 1),), APPLY, rng.randrange(101), evidence, name,
                         name + ("VTable",), name, ("m",), 0x100, rng.choice((0, 16)), ((name, 8, evidence[0] if
                                                                                         evidence else ""),))
        result = HuntResult((plan,), (), (Edge(0x100, 0x100, 0, "".join(rng.choice(pieces) for _ in range(2)), 3),),
                            (), (), {"functions": 1}, evidence)
        text = report.markdown(result, "".join(rng.choice(pieces) for _ in range(3)))
        for line in text.split("\n"):
            if line.startswith("| `0x100`"):
                assert line.count("|") - line.count("\\|") == 8
        assert "\x00" not in text and "\r" not in text and "<script>" not in text
        lines = report.comment_lines(plan)
        merged = report.merge_comment("".join(rng.choice(pieces) for _ in range(4)), lines)
        assert all(len(line) <= 240 + len(report.COMMENT_PREFIX) + 1 for line in merged.split("\n")
                   if line.startswith(report.COMMENT_PREFIX))
        assert report.strip_comment(merged) == report.strip_comment(report.merge_comment(merged, []))
