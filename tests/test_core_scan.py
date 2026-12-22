"""core.scan: run boundaries, Itanium headers, MSVC locators, splitting, caps and cancellation."""

from __future__ import annotations

import struct

import pytest

from vtable_hunter.core.codemap import CodeMap
from vtable_hunter.core.errors import AnalysisCancelled, ParseError
from vtable_hunter.core.memory import MemoryImage, Region
from vtable_hunter.core.model import (CODE, CONST, DATA, FUNC, ITANIUM, MSVC, PURE, Anchor, ItaniumHeader, RefInfo,
                                      Run, ScanRange, Slot)
from vtable_hunter.core.scan import (excluded_section, explicit_run, find_runs, got_section, itanium_header,
                                     msvc_locator, ref_queries, relro_section, split_runs, subtract_ranges)

TEXT = 0x1000
DATA_BASE = 0x4000
F = [TEXT + 0x40 * i for i in range(16)]
PURE_STUB = 0x9010


def codemap(**kwargs) -> CodeMap:
    return CodeMap(F, [(f, f + 0x20) for f in F], [(TEXT, TEXT + 0x1000)], {PURE_STUB: "__cxa_pure_virtual"}, **kwargs)


def image(values, ptrsize: int = 8, big: bool = False, extra=()):
    fmt = (">" if big else "<") + ("Q" if ptrsize == 8 else "I")
    data = b"".join(struct.pack(fmt, v & ((1 << (8 * ptrsize)) - 1)) for v in values)
    return MemoryImage([Region(TEXT, b"\xcc" * 0x1000, ".text", executable=True),
                        Region(DATA_BASE, data, ".rdata")] + list(extra), ptrsize=ptrsize, big_endian=big)


def rng(values, ptrsize=8, kind=CONST):
    return [ScanRange(DATA_BASE, DATA_BASE + len(values) * ptrsize, ".rdata", kind)]


def runs_of(values, abi=MSVC, **kwargs):
    ptrsize = kwargs.pop("ptrsize", 8)
    return find_runs(image(values, ptrsize), rng(values, ptrsize), codemap(), abi=abi, **kwargs)


def test_runs_end_at_null_other_and_range_end():
    values = [0, F[0], F[1], 0, F[2], 0x55, F[3], F[4], F[5]]
    runs = runs_of(values)
    assert [(r.start, len(r.slots)) for r in runs] == [(DATA_BASE + 8, 2), (DATA_BASE + 32, 1), (DATA_BASE + 48, 3)]
    assert runs[0].end == DATA_BASE + 24 and all(s.kind == FUNC for s in runs[0].slots)
    assert runs[0].section == ".rdata" and runs[0].kind == CONST


def test_runs_break_at_symbols_and_unmapped_gaps():
    values = [F[0], F[1], F[2], F[3]]
    runs = runs_of(values, symbol_addresses=[DATA_BASE + 16, "junk"])
    assert [(r.start, len(r.slots)) for r in runs] == [(DATA_BASE, 2), (DATA_BASE + 16, 2)]
    gap = MemoryImage([Region(TEXT, b"\xcc" * 0x1000, executable=True),
                       Region(DATA_BASE, struct.pack("<2Q", F[0], F[1])),
                       Region(DATA_BASE + 0x20, struct.pack("<2Q", F[2], F[3]))], ptrsize=8)
    found = find_runs(gap, [ScanRange(DATA_BASE, DATA_BASE + 0x40)], codemap(), abi=MSVC)
    assert [(r.start, len(r.slots)) for r in found] == [(DATA_BASE, 2), (DATA_BASE + 0x20, 2)]


def test_lone_undiscovered_code_is_dropped_but_pairs_are_kept():
    lone = runs_of([0, TEXT + 0x800, 0, TEXT + 0x800, TEXT + 0x900, 0, TEXT + 0x810, F[0]])
    assert [(r.start, [s.kind for s in r.slots]) for r in lone] == [
        (DATA_BASE + 24, [CODE, CODE]), (DATA_BASE + 48, [CODE, FUNC])]


def test_pure_and_thumb_slots():
    runs = runs_of([F[0], PURE_STUB, 0])
    assert [s.kind for s in runs[0].slots] == [FUNC, PURE]
    thumb = find_runs(image([F[0] | 1, F[1] | 1], 4), rng([0, 0], 4), codemap(thumb=True, alignment=2), abi=ITANIUM)
    assert [s.target for s in thumb[0].slots] == [F[0], F[1]]


def test_big_endian_32_bit():
    runs = find_runs(image([0, 0, F[0], F[1], 0], 4, True), rng([0] * 5, 4), codemap(), abi=ITANIUM)
    assert runs[0].start == DATA_BASE + 8 and runs[0].header == ItaniumHeader(DATA_BASE, 0, 0)


def test_itanium_header_rules():
    secondary = image([F[0], 0, -16, 0, F[1], 0])
    assert itanium_header(secondary, DATA_BASE + 32) == ItaniumHeader(DATA_BASE + 16, -16, 0)
    for values, start in (([5 * 8, 0, F[0]], 16), ([-12, 0, F[0]], 16), ([-(1 << 25), 0, F[0]], 16),
                          ([0, TEXT + 4, F[0]], 16), ([0, 0x7777777, F[0]], 16)):
        assert itanium_header(image(values), DATA_BASE + start) is None
    rtti = image([0, DATA_BASE + 32, F[0], 0, 0x1111])
    assert itanium_header(rtti, DATA_BASE + 16).typeinfo == DATA_BASE + 32
    assert itanium_header(image([F[0]]), DATA_BASE) is None  # nothing mapped in front
    assert itanium_header(image([F[0]]), 8) is None  # in front of address 0
    straddle = MemoryImage([Region(0x100, bytes(8)), Region(0x108, bytes(8))], ptrsize=8)
    assert itanium_header(straddle, 0x110) is None


def test_msvc_locator_evidence():
    with_col = image([DATA_BASE + 0x40, F[0], F[1], 0, 0, 0, 0, 0, 0x1234])
    runs = find_runs(with_col, rng([0] * 9), codemap(), abi=MSVC)
    assert runs[0].locator == DATA_BASE + 0x40 and runs[0].header is None
    assert msvc_locator(with_col, DATA_BASE + 8) == DATA_BASE + 0x40
    assert msvc_locator(with_col, DATA_BASE) == 0  # nothing mapped in front
    assert msvc_locator(with_col, 4) == 0
    assert msvc_locator(image([TEXT, F[0]]), DATA_BASE + 8) == 0  # code in front is no locator


def test_long_runs_are_clipped_with_a_note():
    notes = []
    values = [F[i % 16] for i in range(10)] + [0, F[0], F[1]]
    runs = runs_of(values, max_slots=4, notes=notes)
    assert [(r.start, len(r.slots)) for r in runs] == [(DATA_BASE, 4), (DATA_BASE + 88, 2)]
    assert "clipped to 4 slots" in notes[0]


def test_caps_end_the_search_with_notes():
    notes = []
    values = [F[0], 0, F[1], 0, F[2], 0]
    assert len(runs_of(values, max_runs=2, notes=notes)) == 2 and "2 runs" in notes[0]
    notes = []
    # the run in progress when the cap hits is dropped: its end is unknown
    assert len(runs_of(values, max_scan_slots=3, notes=notes)) == 1 and "3 pointer slots" in notes[0]
    assert runs_of(values) and runs_of(values, notes=None)
    for bad in (dict(max_slots=0), dict(max_runs=0), dict(max_scan_slots=0)):
        with pytest.raises(ValueError):
            runs_of(values, **bad)


def test_exactly_max_runs_is_no_truncation():
    notes = []
    values = [F[0], 0, F[1], 0]
    assert len(runs_of(values, max_runs=2, notes=notes)) == 2 and notes == []
    notes = []
    # a lone pointer to undiscovered code after the cap is dropped anyway, so nothing is left out
    assert len(runs_of(values + [TEXT + 0x800, 0], max_runs=2, notes=notes)) == 2 and notes == []
    notes = []
    assert len(runs_of(values + [F[2]], max_runs=2, notes=notes)) == 2 and "stopped after 2 runs" in notes[0]


def test_overlapping_ranges_are_searched_once_and_must_be_ranges():
    values = [F[0], F[1], 0]
    img = image(values)
    ranges = [ScanRange(DATA_BASE, DATA_BASE + 24), ScanRange(DATA_BASE + 8, DATA_BASE + 16),
              ScanRange(DATA_BASE, DATA_BASE + 16)]
    assert len(find_runs(img, ranges, codemap(), abi=MSVC)) == 1
    with pytest.raises(TypeError):
        find_runs(img, [(DATA_BASE, DATA_BASE + 8)], codemap(), abi=MSVC)  # type: ignore[list-item]


def test_cancellation_is_polled():
    with pytest.raises(AnalysisCancelled):
        runs_of([F[0]] * 64, window=64, should_cancel=lambda: True)


def test_explicit_run():
    img = image([0, TEXT + 0x800, F[0], 0x55, F[1]])
    run = explicit_run(img, codemap(), DATA_BASE + 8, abi=MSVC)
    assert [s.kind for s in run.slots] == [CODE, FUNC] and run.kind == "raw" and run.section == ".rdata"
    assert explicit_run(img, codemap(), DATA_BASE + 32, abi=ITANIUM).header is None
    one = explicit_run(img, codemap(), DATA_BASE + 8, abi=MSVC, max_slots=1)
    assert len(one.slots) == 1
    stop = explicit_run(img, codemap(), DATA_BASE + 8, abi=MSVC, symbol_addresses=[DATA_BASE + 16])
    assert len(stop.slots) == 1
    for address in (DATA_BASE, DATA_BASE + 24, DATA_BASE + 0x1000):
        with pytest.raises(ParseError):
            explicit_run(img, codemap(), address, abi=MSVC)
    for address in (DATA_BASE + 4, -8):
        with pytest.raises(ParseError, match="aligned"):
            explicit_run(img, codemap(), address, abi=MSVC)
    with pytest.raises(TypeError):
        explicit_run(img, codemap(), True, abi=MSVC)


def test_explicit_run_notes_a_table_clipped_at_max_slots():
    img = image([F[0], F[1], F[2], 0, F[3], F[4]])
    notes = []
    run = explicit_run(img, codemap(), DATA_BASE, abi=MSVC, max_slots=2, notes=notes)
    assert len(run.slots) == 2
    assert notes == [f"the table at {DATA_BASE:#x} has more than 2 slots; only the first 2 are kept"]
    for kwargs in (dict(max_slots=3), dict(max_slots=2, symbol_addresses=[DATA_BASE + 16])):
        notes = []  # the table ends there (a null slot, a symbol): nothing was left out
        explicit_run(img, codemap(), DATA_BASE, abi=MSVC, notes=notes, **kwargs)
        assert notes == []
    notes = []  # the region ends right after the last kept slot
    explicit_run(img, codemap(), DATA_BASE + 32, abi=MSVC, max_slots=2, notes=notes)
    assert notes == []
    assert len(explicit_run(img, codemap(), DATA_BASE, abi=MSVC, max_slots=2).slots) == 2  # notes are optional


def test_split_runs_counts_clipped_tables_on_every_return(monkeypatch):
    from vtable_hunter.core import scan

    monkeypatch.setattr(scan, "_MAX_CLIP_NOTES", 1)
    runs = [Run(DATA_BASE + 0x100 * i, DATA_BASE + 0x100 * i + 24,
                tuple(Slot(DATA_BASE + 0x100 * i + 8 * j, F[j], FUNC, F[j]) for j in range(3))) for i in range(4)]
    notes = []
    tables = split_runs(runs, {}, {}, max_slots=1, max_tables=3, notes=notes)
    assert len(tables) == 3 and "stopped after 3 candidate tables" in notes[-2]
    assert notes[-1] == "2 more tables were clipped"
    notes = []
    tables = split_runs(runs, {}, {}, max_slots=1, max_total_slots=3, notes=notes)
    assert len(tables) == 3 and "memory budget" in notes[-2] and notes[-1].endswith("more tables were clipped")


def test_ref_queries_include_the_header():
    slots = (Slot(DATA_BASE + 16, F[0], FUNC, F[0]),)
    with_header = Run(DATA_BASE + 16, DATA_BASE + 24, slots, header=ItaniumHeader(DATA_BASE, 0, 0))
    plain = Run(DATA_BASE + 16, DATA_BASE + 24, slots)
    assert ref_queries([with_header, plain]) == [(DATA_BASE, 24), (DATA_BASE + 16, 8)]


def test_split_runs_at_references_and_anchors():
    values = [F[0], F[1], F[2], F[3], F[4], F[5]]
    (run,) = runs_of(values)
    refs = {DATA_BASE: RefInfo(((0x1100, F[6]),)), DATA_BASE + 16: RefInfo(((0x1200, F[7]),)),
            DATA_BASE + 32: RefInfo((), (0x7000,))}
    anchors = {DATA_BASE + 40: Anchor(DATA_BASE + 40, "??_7X@@6B@", ("X",), MSVC)}
    tables = split_runs([run], refs, anchors)
    assert [(t.address, len(t.slots), t.split_reason) for t in tables] == [
        (DATA_BASE, 2, "run start"), (DATA_BASE + 16, 2, "code reference"), (DATA_BASE + 32, 1, "data reference"),
        (DATA_BASE + 40, 1, "symbol")]
    assert tables[0].refs.code_sites == ((0x1100, F[6]),) and tables[3].anchor.components == ("X",)
    assert tables[0].end == DATA_BASE + 16 and tables[-1].end == DATA_BASE + 48


def test_split_runs_merges_header_references_and_caps():
    run = Run(DATA_BASE + 16, DATA_BASE + 32, (Slot(DATA_BASE + 16, F[0], FUNC, F[0]),
                                               Slot(DATA_BASE + 24, F[1], FUNC, F[1])),
              header=ItaniumHeader(DATA_BASE, 0, 0), kind=DATA)
    refs = {DATA_BASE: RefInfo((), (0x8000,), (0x8000,)), DATA_BASE + 16: RefInfo(((0x1100, F[2]),))}
    (table,) = split_runs([run], refs, {})
    assert table.refs.got_sources == (0x8000,) and table.refs.code_sites == ((0x1100, F[2]),)
    assert table.kind == DATA and table.header is not None
    notes = []
    runs = [Run(DATA_BASE + 8 * i, DATA_BASE + 8 * i + 8, (Slot(DATA_BASE + 8 * i, F[0], FUNC, F[0]),))
            for i in range(5)]
    assert len(split_runs(runs, {}, {}, max_tables=3, notes=notes)) == 3 and "3 candidate tables" in notes[0]
    assert len(split_runs(runs, {}, {}, max_tables=3)) == 3
    with pytest.raises(ValueError):
        split_runs(runs, {}, {}, max_tables=0)
    with pytest.raises(AnalysisCancelled):
        split_runs(runs, {}, {}, should_cancel=lambda: True)


def test_the_table_cap_is_noted_only_when_it_leaves_something_out():
    one = Run(DATA_BASE, DATA_BASE + 24, tuple(Slot(DATA_BASE + 8 * j, F[j], FUNC, F[j]) for j in range(3)))
    notes = []
    assert len(split_runs([one], {}, {}, max_tables=1, notes=notes)) == 1 and notes == []
    later = Run(DATA_BASE + 0x100, DATA_BASE + 0x108, (Slot(DATA_BASE + 0x100, F[0], FUNC, F[0]),))
    empty = Run(DATA_BASE + 0x200, DATA_BASE + 0x200, ())
    assert len(split_runs([one, empty], {}, {}, max_tables=1, notes=notes)) == 1 and notes == []
    assert len(split_runs(iter([one, later]), {}, {}, max_tables=1, notes=notes)) == 1
    assert notes == ["stopped after 1 candidate tables (Maximum tables)"]
    notes.clear()
    refs = {DATA_BASE + 16: RefInfo(((0x1100, F[6]),))}
    assert len(split_runs([one], refs, {}, max_tables=1, notes=notes)) == 1 and len(notes) == 1  # a second cut


def _long_runs(count: int, length: int):
    from array import array

    from vtable_hunter.core.model import PackedSlots

    runs = []
    for number in range(count):
        start = DATA_BASE + number * 0x100000
        values = array("Q", (F[i % 16] for i in range(length)))
        runs.append(Run(start, start + 8 * length, PackedSlots(start, 8, values, bytes(length))))
    return runs


def test_split_runs_polls_in_proportion_to_slots():
    runs = _long_runs(2, 20000)
    refs = {run.start + 8 * i: RefInfo(((0x1100, F[6]),)) for run in runs for i in range(40, 20000, 40)}
    polls = []

    def counting():
        polls.append(1)
        return False

    tables = split_runs(runs, refs, {}, should_cancel=counting)
    assert len(tables) == 2 * 500 and sum(len(t.slots) for t in tables) == 40000
    assert len(polls) >= 2 * 2 * 20000 // 4096  # the cut loop and the Slot objects, not only once per 64 runs
    polls.clear()

    def third():
        polls.append(1)
        return len(polls) >= 3

    with pytest.raises(AnalysisCancelled):
        split_runs(runs[:1], refs, {}, should_cancel=third)  # stops inside the one run
    assert len(polls) == 3


def test_a_run_is_one_run_across_window_edges():
    values = [0] + [F[i % 16] for i in range(10)] + [0]
    for window in (8, 16, 24, 40):
        runs = runs_of(values, window=window)
        assert [(r.start, len(r.slots)) for r in runs] == [(DATA_BASE + 8, 10)], window
    assert runs_of(values, window=16) == runs_of(values)


def test_long_runs_can_be_cut_instead_of_clipped():
    notes = []
    values = [F[i % 16] for i in range(10)] + [0, F[0], F[1]]
    runs = runs_of(values, max_slots=4, split_long=True, notes=notes)
    assert [(r.start, len(r.slots)) for r in runs] == [(DATA_BASE, 4), (DATA_BASE + 32, 4), (DATA_BASE + 64, 2),
                                                      (DATA_BASE + 88, 2)]
    assert sum("cut into several runs" in note for note in notes) == 2


def test_the_kept_slots_are_capped():
    notes = []
    values = [F[0], F[1], 0, F[2], F[3], F[4], 0, F[5], F[6]]
    runs = runs_of(values, max_total_slots=4, notes=notes)
    assert [(r.start, len(r.slots)) for r in runs] == [(DATA_BASE, 2)]  # the run in progress at the cap is dropped
    assert "keeping 4 code-pointer slots" in notes[-1]
    # a lone pointer to undiscovered code is dropped, so it does not count against the budget
    lone = [TEXT + 0x800, 0, F[0], F[1]]
    assert [len(r.slots) for r in runs_of(lone, max_total_slots=2)] == [2]
    with pytest.raises(ValueError):
        runs_of(values, max_total_slots=0)


def test_clip_notes_are_bounded(monkeypatch):
    from vtable_hunter.core import scan

    monkeypatch.setattr(scan, "_MAX_CLIP_NOTES", 2)
    notes = []
    values = ([F[0], F[1], F[2], 0] * 5)
    runs_of(values, max_slots=2, notes=notes)
    assert len(notes) == 3 and notes[-1] == "3 more runs were clipped or cut"
    runs = [Run(DATA_BASE + 0x100 * i, DATA_BASE + 0x100 * i + 24,
                tuple(Slot(DATA_BASE + 0x100 * i + 8 * j, F[j], FUNC, F[j]) for j in range(3))) for i in range(4)]
    notes = []
    tables = split_runs(runs, {}, {}, max_slots=1, notes=notes)
    assert all(len(t.slots) == 1 and t.end == t.address + 8 for t in tables)
    assert len(notes) == 3 and notes[-1] == "2 more tables were clipped" and "only the first 1" in notes[0]
    assert [len(t.slots) for t in split_runs(runs[:1], {}, {}, max_slots=1)] == [1]
    with pytest.raises(ValueError):
        split_runs(runs, {}, {}, max_slots=0)


def test_section_names():
    for name in (".text", ".GOT", "__DATA_CONST.__got", ".debug_info", ".rela.dyn", ".note.gnu.build-id",
                 ".init_array", "__TEXT.__stubs", "extern"):
        assert excluded_section(name), name
    for name in (".rdata", ".rodata", ".data.rel.ro", "__DATA_CONST.__const", ".data"):
        assert not excluded_section(name), name
    assert relro_section(".data.rel.ro.local") and relro_section("__DATA.__const")
    assert relro_section("__AUTH_CONST.__auth_const")
    assert not relro_section(".rodata") and not relro_section("__const_x")
    assert got_section(".got.plt") and got_section("__DATA.__la_symbol_ptr") and not got_section(".rdata")


def test_subtract_ranges():
    ranges = [ScanRange(0x1000, 0x2000, ".rdata", CONST), ScanRange(0x3000, 0x3100, ".x", DATA)]
    cut = subtract_ranges(ranges, [(0x1100, 0x1200), (0x1180, 0x1300), (0x1f00, 0x2100), (0x500, 0x600),
                                   (0x3000, 0x3100), (5, 1), "junk", (1, 2, 3), (True, 9), (0x1400, 0x1408)])
    assert [(r.start, r.end, r.section, r.kind) for r in cut] == [
        (0x1000, 0x1100, ".rdata", CONST), (0x1300, 0x1400, ".rdata", CONST), (0x1408, 0x1f00, ".rdata", CONST)]
    assert subtract_ranges(ranges, []) == ranges
    with pytest.raises(TypeError):
        subtract_ranges([(0, 8)], [])  # type: ignore[list-item]


def test_the_slots_of_candidate_tables_are_capped():
    runs = [Run(DATA_BASE + 0x100 * i, DATA_BASE + 0x100 * i + 24,
                tuple(Slot(DATA_BASE + 0x100 * i + 8 * j, F[j], FUNC, F[j]) for j in range(3))) for i in range(4)]
    notes = []
    tables = split_runs(runs, {}, {}, max_total_slots=7, notes=notes)
    assert len(tables) == 2 and notes == ["stopped after 2 candidate tables with 6 slots (the memory budget of one "
                                          "search)"]
    assert split_runs([Run(DATA_BASE, DATA_BASE, ())], {}, {}) == []
    packed = runs_of([F[0], F[1], F[2]])[0]
    assert type(packed.slots).__name__ == "PackedSlots" and isinstance(split_runs([packed], {}, {})[0].slots, tuple)
