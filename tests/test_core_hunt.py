"""core.hunt: the whole pipeline on generated scenarios, anchors, Type VTable Here and cancellation."""

from __future__ import annotations

import pytest

from vtable_hunter.core import hunt as hunt_module
from vtable_hunter.core.codemap import CodeMap
from vtable_hunter.core.errors import AnalysisCancelled, ParseError
from vtable_hunter.core.hunt import NO_FUNCTIONS_NOTE, Hunter, hunt, hunt_at
from vtable_hunter.core.memory import MemoryImage
from vtable_hunter.core.model import (APPLY, CODE, CONST, FILL, ITANIUM, KEPT_TYPED, MSVC, STATE_EMPTY, STATE_STRUCT,
                                      SYM_FUNCTION, ExistingType, HuntOptions, ScanRange, Symbol, VptrStore)

from vtfixtures import STORE, Scenario, itanium_mi, msvc_pair


def run(sc: Scenario, **kwargs):
    refs, stores, calls = sc.facts()
    options = kwargs.pop("options", HuntOptions(sc.abi))
    return hunt(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), options, refs=refs, stores=stores,
                calls=calls, **kwargs)


def test_msvc_pair_is_split_scored_typed_and_related():
    sc, w = msvc_pair()
    result = run(sc)
    plans = {p.address: p for p in result.tables}
    assert set(plans) == {w["base"], w["derived"]}
    assert plans[w["base"]].end == w["derived"] and plans[w["derived"]].end == w["derived"] + 32
    assert all(p.status == APPLY for p in plans.values())
    assert [(e.derived, e.base, e.offset, e.support) for e in result.edges] == [(w["derived"], w["base"], 0, 2)]
    named = {f.address: f.name for f in result.function_names}
    base_name = "::".join(plans[w["base"]].class_name)
    assert named[w["f0"]] == f"{base_name}::vfunc_0" and named[w["f1"]] == f"{base_name}::vfunc_2"
    assert w["pure"] not in named  # pure stubs are never named
    assert result.stats["runs"] == 1 and result.stats["functions"] == len(sc.functions)
    assert result.abi == MSVC and result.ptrsize == 8


def test_msvc_32_bit_pair():
    sc, w = msvc_pair(4)
    result = run(sc)
    assert {p.address for p in result.writing} == {w["base"], w["derived"]} and result.ptrsize == 4


def test_itanium_multiple_inheritance_with_got():
    sc, w = itanium_mi()
    result = run(sc)
    plans = {p.address: p for p in result.tables}
    assert all(plans[w[k]].status == APPLY for k in ("a", "b", "c", "c_b"))
    secondary = plans[w["c_b"]]
    assert secondary.primary == w["c"] and secondary.vptr_offset == w["second"]
    assert secondary.class_name == plans[w["c"]].class_name and secondary.this_class == plans[w["b"]].class_name
    assert any("GOT" in item for item in plans[w["c"]].evidence)
    assert {(e.derived, e.base, e.offset) for e in result.edges} == sc.truth_edges
    (cls,) = [c for c in result.classes if c.primary == w["c"]]
    assert [offset for offset, _t, _n in cls.vptrs] == [0, w["second"]] and cls.size == w["second"] + 8


def test_symbols_anchor_names_and_boundaries():
    sc = Scenario(MSVC)
    rdata = sc.section(".rdata", CONST)
    f = [sc.function() for _ in range(4)]
    first = sc.table(rdata, "Shape", [f[0], f[1]], raw_symbol="??_7Shape@geo@@6B@")
    second = sc.table(rdata, "Circle", [f[2], f[3]], symbol="geo::Circle::`vftable'")
    sc.put(rdata, [0])
    result = run(sc)
    plans = {p.address: p for p in result.tables}
    assert plans[first].class_name == ("geo", "Shape") and plans[second].class_name == ("geo", "Circle")
    assert plans[first].end == second and plans[first].anchor == "??_7Shape@geo@@6B@"
    assert all(p.status == APPLY for p in plans.values()) and result.stats["anchors"] == 2


def test_itanium_symbols_resolve_their_address_point():
    sc = Scenario(ITANIUM)
    relro = sc.section(".data.rel.ro", CONST)
    f = [sc.function() for _ in range(4)]
    grouped = sc.table(relro, "A", [f[0], f[1]], raw_symbol="_ZTV1A")       # symbol at the group start
    sc.put(relro, [0x77])
    point = sc.table(relro, "B", [f[2], f[3]], header=False)
    sc.symbols.append((point, "_vtable_for_B", ""))                          # a symbol at the first slot
    sc.symbols.append((0x1234, "_ZTV1Z", ""))                                # nowhere near a run
    sc.symbols.append((sc.functions and min(sc.functions), "_ZTV1F", ""))  # inside code, ignored as data
    result = run(sc)
    plans = {p.address: p for p in result.tables}
    assert plans[grouped].class_name == ("A",) and plans[point].class_name == ("B",)
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(ITANIUM))
    anchors = hunter.anchors()
    assert anchors[grouped].address_point_delta == 16 and anchors[point].address_point_delta == 0
    assert hunter.anchor_addresses() == sorted(anchors)


def test_itanium_groups_with_virtual_base_offsets_anchor_their_address_point():
    """``_ZTV1A`` over {vbase offset 8, offset-to-top 0, typeinfo 0, &A::f, &A::g}: the table is 3 words in."""
    sc = Scenario(ITANIUM)
    relro = sc.section(".data.rel.ro", CONST)
    f = [sc.function() for _ in range(6)]
    sc.put(relro, [0x77])
    group = sc.put(relro, [8, 0, 0])
    point = sc.put(relro, [f[0], f[1]])
    sc.symbols.append((group, "", "_ZTV1A"))
    sc.put(relro, [0x77])
    # two virtual bases and a vcall offset in front of the header
    wide = sc.put(relro, [16, 24, -8 & 0xFFFFFFFFFFFFFFFF, 0, 0])
    wide_point = sc.put(relro, [f[2], f[3]])
    sc.symbols.append((wide, "vtable for ns::W", ""))
    sc.put(relro, [0x77])
    # not offsets: a misaligned value, a huge value and a code pointer in front stop the search
    odd = sc.put(relro, [12, 0, 0, f[4], f[5]])
    sc.symbols.append((odd, "", "_ZTV3Odd"))
    sc.put(relro, [0x77])
    result = run(sc)
    plans = {p.address: p for p in result.tables}
    assert plans[point].class_name == ("A",) and plans[point].anchor == "_ZTV1A"
    assert any(item.startswith("symbol _ZTV1A (+45)") for item in plans[point].evidence)
    assert plans[point].status == APPLY
    assert plans[wide_point].class_name == ("ns", "W")
    assert plans[odd + 24].anchor == "" and plans[odd + 24].class_name == (f"class_{odd + 24:x}",)
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(ITANIUM))
    anchors = hunter.anchors()
    assert anchors[point].address_point_delta == 24 and anchors[wide_point].address_point_delta == 40
    assert anchors[point].address == group and odd + 24 not in anchors
    assert anchors[odd + 16].address_point_delta == 16  # unmatched: it stays where the symbol says, on no table


def test_the_virtual_base_scan_is_bounded(monkeypatch):
    sc = Scenario(ITANIUM)
    relro = sc.section(".data.rel.ro", CONST)
    f = [sc.function() for _ in range(2)]
    zeros = sc.put(relro, [0] * (hunt_module.MAX_VBASE_WORDS + 4))
    sc.put(relro, [f[0], f[1]])
    sc.symbols.append((zeros, "", "_ZTV1Z"))         # more zero words than may be skipped
    sc.symbols.append((zeros + 4, "", "_ZTV1U"))     # unaligned
    sc.symbols.append((zeros + 0x100000, "", "_ZTV1M"))  # unmapped
    sc.symbols.append((sc.code_base, "", "_ZTV1C"))  # in code
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(ITANIUM))
    (run_start,) = [run.start for run in hunter.runs()]
    assert run_start == zeros + 8 * (hunt_module.MAX_VBASE_WORDS + 4)
    anchors = hunter.anchors()
    assert run_start not in anchors and all(a.address_point_delta == 16 for a in anchors.values())
    assert not hunter.notes
    monkeypatch.setattr(hunt_module, "MAX_VBASE_SCAN", 3)
    sc.put(relro, [0x77])
    group = sc.put(relro, [8, 0, 0])
    point = sc.put(relro, [f[0], f[1]])
    sc.symbols.append((group, "", "_ZTV1A"))
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(ITANIUM))
    assert point not in hunter.anchors() and any("virtual base offsets" in note for note in hunter.notes)


def test_virtual_base_offsets_are_skipped_up_to_the_documented_limit():
    """At most MAX_VBASE_WORDS (64, as the README states) vcall offsets in front of the header are skipped.

    A nearly empty virtual primary base with many virtual functions puts one vcall offset per function in
    front of offset-to-top: with exactly the limit the ``_ZTV`` symbol names the table, with one more it
    names none (and no note is written, since no budget was spent up)."""
    assert hunt_module.MAX_VBASE_WORDS == 64
    mask = 0xFFFFFFFFFFFFFFFF
    sc = Scenario(ITANIUM)
    relro = sc.section(".data.rel.ro", CONST)
    f = [sc.function() for _ in range(4)]
    sc.put(relro, [0x77])
    at_limit = sc.put(relro, [-8 * k & mask for k in range(1, hunt_module.MAX_VBASE_WORDS + 1)] + [0, 0])
    limit_point = sc.put(relro, [f[0], f[1]])
    sc.symbols.append((at_limit, "", "_ZTV5Limit"))
    sc.put(relro, [0x77])
    past_limit = sc.put(relro, [-8 * k & mask for k in range(1, hunt_module.MAX_VBASE_WORDS + 2)] + [0, 0])
    past_point = sc.put(relro, [f[2], f[3]])
    sc.symbols.append((past_limit, "vtable for Past", ""))
    sc.put(relro, [0x77])
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(ITANIUM))
    anchors = hunter.anchors()
    assert limit_point - at_limit == 8 * (hunt_module.MAX_VBASE_WORDS + 2)
    assert anchors[limit_point].address == at_limit and anchors[limit_point].components == ("Limit",)
    assert past_point not in anchors and anchors[past_limit + 16].address_point_delta == 16
    assert not hunter.notes
    result = run(sc)
    plans = {p.address: p for p in result.tables}
    assert plans[limit_point].class_name == ("Limit",) and plans[limit_point].anchor == "_ZTV5Limit"
    assert plans[past_point].anchor == "" and plans[past_point].class_name == (f"class_{past_point:x}",)


def test_pdb_style_empty_types_are_filled():
    sc, w = msvc_pair()
    existing = {w["base"]: ExistingType(w["base"], STATE_EMPTY, ("Base", "VTable")),
                w["derived"]: ExistingType(w["derived"], STATE_STRUCT, ("Derived", "VTable"), 4)}
    result = run(sc, existing=existing)
    plans = {p.address: p for p in result.tables}
    assert plans[w["base"]].status == FILL and plans[w["derived"]].status == KEPT_TYPED
    assert plans[w["base"]].type_name == ("Base", "VTable") and plans[w["base"]].class_name == ("Base",)
    assert result.stats["empty_vtable_before"] == 1 and result.stats["empty_vtable_after"] == 0


def test_undiscovered_code_slots_are_created_and_scored_down():
    sc = Scenario(ITANIUM)
    relro = sc.section(".data.rel.ro", CONST)
    known = [sc.function() for _ in range(3)]
    hidden = [sc.function(discovered=False) for _ in range(3)]
    mostly_known = sc.table(relro, "Firmware", known + hidden[:1])
    sc.put(relro, [0])
    mostly_hidden = sc.table(relro, "Hidden", known[:1] + hidden[1:])
    sc.put(relro, [0])
    sc.body([(STORE, 0, mostly_known)])
    sc.body([(STORE, 0, mostly_hidden)])
    result = run(sc)
    plans = {p.address: p for p in result.tables}
    assert [s.kind for s in plans[mostly_known].slots][3:] == [CODE] and plans[mostly_known].status == APPLY
    assert plans[mostly_known].confidence == 45 + 5 + 10 + 15 - 5
    assert any("undiscovered code (-5)" in item for item in plans[mostly_known].evidence)
    assert plans[mostly_hidden].status == "below-threshold" and plans[mostly_hidden].confidence == 57
    assert result.functions_to_create == (hidden[0],)  # only applied tables create functions


def test_a_data_symbol_with_a_non_ascii_digit_does_not_stop_the_search():
    sc, w = msvc_pair()
    refs, stores, calls = sc.facts()
    hostile = [Symbol(0x10, "x", "_ZTV٠"), Symbol(0x20, "_ZTV０", ""), Symbol(0x30, "y", "_ZTVN٠E"),
               Symbol(0x40, "__ZTV٠@GLIBCXX_3.4", "__ZTV٠@GLIBCXX_3.4"), Symbol(w["base"], "z", "_ZTV١A")]
    result = hunt(sc.image(), sc.codemap(), sc.ranges(), hostile, HuntOptions(sc.abi), refs=refs, stores=stores,
                  calls=calls)
    assert {p.address for p in result.writing} == {w["base"], w["derived"]}
    assert result.stats["anchors"] == 0 and result.table_at(w["base"]).anchor == ""


def test_hunt_at_is_lenient():
    sc, w = msvc_pair()
    refs, stores, calls = sc.facts()
    result = hunt_at(w["derived"], sc.image(), sc.codemap(), [], HuntOptions(MSVC), refs=refs)
    (plan,) = result.tables
    assert plan.address == w["derived"] and plan.status == APPLY and len(plan.slots) == 4
    with pytest.raises(ParseError):
        hunt_at(w["base"] - 8, sc.image(), sc.codemap(), [], HuntOptions(MSVC))


def test_hunt_at_on_an_itanium_group_start_moves_to_the_address_point():
    sc, w = itanium_mi()
    image, codes = sc.image(), sc.codemap()
    result = hunt_at(w["a"] - 16, image, codes, [], HuntOptions(ITANIUM))
    assert result.tables[0].address == w["a"] and any("first slot is at" in note for note in result.notes)
    with pytest.raises(ParseError):
        hunt_at(w["a"] - 8, image, codes, [], HuntOptions(ITANIUM))  # the typeinfo slot is no group start
    with pytest.raises(ParseError):
        hunt_at(w["c"] + 64 * 8, image, codes, [], HuntOptions(ITANIUM))


def test_no_functions_note_and_caps(monkeypatch):
    sc, _w = msvc_pair()
    empty = hunt(sc.image(), CodeMap(), sc.ranges(), [], HuntOptions(MSVC))
    assert empty.tables == () and empty.notes[0] == NO_FUNCTIONS_NOTE
    monkeypatch.setattr(hunt_module, "MAX_SYMBOLS", 1)
    symbols = [Symbol(0x10, "a"), Symbol(0x20, "b"), Symbol(0x30, "sub_30", kind=SYM_FUNCTION)]
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), symbols + ["junk"], HuntOptions(MSVC))  # type: ignore
    assert any("first 1 symbols" in note for note in hunter.notes) and hunter.symbol_addresses == {0x10}
    truncated = CodeMap([1], [], [], None)
    truncated.truncated = True
    assert any("capped" in note for note in hunt(sc.image(), truncated, sc.ranges(), [], HuntOptions(MSVC)).notes)


def test_phases_are_cached_and_cancellable():
    sc, _w = msvc_pair()
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), [], HuntOptions(MSVC), progress=lambda _t: None)
    assert hunter.runs() is hunter.runs() and hunter.tables() is hunter.tables()
    assert hunter.anchors() is hunter.anchors() and hunter.slot_targets()
    assert hunter.ref_queries() == [(r.start, r.end - r.start) for r in hunter.runs()]
    flag = {"stop": False}
    cancelling = Hunter(sc.image(), sc.codemap(), sc.ranges(), [], HuntOptions(MSVC),
                        should_cancel=lambda: flag["stop"])
    cancelling.tables()
    flag["stop"] = True
    with pytest.raises(AnalysisCancelled):
        cancelling.finish()
    with pytest.raises(AnalysisCancelled):
        Hunter(sc.image(), sc.codemap(), sc.ranges(), [], HuntOptions(MSVC), should_cancel=lambda: True).runs()


def test_results_are_deterministic():
    """Identical input gives an identical plan, so the preview shows exactly what Find and Apply writes."""
    for make in (lambda: msvc_pair()[0], lambda: itanium_mi()[0]):
        first, second = run(make()), run(make())
        assert first == second
        assert [p.address for p in first.tables] == sorted(p.address for p in first.tables)
        assert [f.address for f in first.function_names] == sorted(f.address for f in first.function_names)


def test_argument_errors():
    sc, _w = msvc_pair()
    with pytest.raises(TypeError):
        Hunter(b"image", sc.codemap(), [], [], HuntOptions())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Hunter(sc.image(), sc.codemap(), [], [], {"abi": "msvc"})  # type: ignore[arg-type]
    hunter = Hunter(sc.image(), sc.codemap(), [ScanRange(0, 0), "x"], [], HuntOptions(MSVC))  # type: ignore
    assert len(hunter.ranges) == 1
    result = hunter.finish(["junk"], ["junk"], {}, {})  # type: ignore[list-item]
    assert result.stats["stores"] == 0 and result.stats["calls"] == 0
    assert isinstance(MemoryImage([]), MemoryImage)


def test_binary_ninja_itanium_symbols_name_the_first_slot_of_long_tables():
    """``_vtable_for_X`` sits on the address point: a 4-slot table is neither cut nor shifted."""
    sc = Scenario(ITANIUM)
    relro = sc.section(".data.rel.ro", CONST)
    f = [sc.function() for _ in range(8)]
    foo = sc.table(relro, "Foo", f[:4])
    sc.symbols.append((foo, "_vtable_for_Foo", ""))
    sc.put(relro, [0])
    bar = sc.table(relro, "Bar", f[4:])
    sc.symbols.append((bar, "_vtable_for_Bar{for `Base'}", ""))
    sc.put(relro, [0])
    existing = {foo: ExistingType(foo, STATE_STRUCT, ("Foo", "VTable"), 4)}  # typed by the RTTI analysis
    result = run(sc, existing=existing)
    plans = {p.address: p for p in result.tables}
    assert set(plans) == {foo, bar} and plans[foo].status == KEPT_TYPED and len(plans[foo].slots) == 4
    assert plans[bar].class_name == ("Bar",) and len(plans[bar].slots) == 4 and plans[bar].status == APPLY
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(ITANIUM))
    assert hunter.anchors()[bar].for_base == ("Base",) and hunter.anchors()[foo].address_point_delta == 0


def test_symbol_parsing_and_anchors_poll_cancellation(monkeypatch):
    sc, _w = msvc_pair()
    monkeypatch.setattr(hunt_module, "_SYMBOL_POLL", 2)
    symbols = [Symbol(0x10 * i, f"??_7C{i}@@6B@") for i in range(1, 9)]
    with pytest.raises(AnalysisCancelled):
        Hunter(sc.image(), sc.codemap(), sc.ranges(), symbols, HuntOptions(MSVC), should_cancel=lambda: True)
    polls = []

    def later():
        polls.append(1)
        return len(polls) > 6

    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), symbols, HuntOptions(MSVC), should_cancel=later)
    hunter.runs()
    with pytest.raises(AnalysisCancelled):
        hunter.anchors()


def test_maximum_tables_caps_the_runs_and_long_tables_are_clipped():
    sc = Scenario(MSVC)
    rdata = sc.section(".rdata", CONST)
    for _ in range(5):
        sc.table(rdata, "T", [sc.function() for _ in range(3)])
        sc.put(rdata, [0])
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), [], HuntOptions(MSVC, max_tables=2,
                                                                          max_slots_per_table=2))
    assert len(hunter.runs()) == 2 and any("2 runs" in note for note in hunter.notes)
    assert [len(t.slots) for t in hunter.tables()] == [2, 2] and any("only the first 2" in n for n in hunter.notes)


def test_type_vtable_here_notes_a_table_clipped_at_maximum_slots():
    sc = Scenario(MSVC)
    rdata = sc.section(".rdata", CONST)
    start = sc.table(rdata, "T", [sc.function() for _ in range(3)])
    sc.put(rdata, [0])
    options = HuntOptions(MSVC, 0, 1, explicit_start=start, max_slots_per_table=2)
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), [], options)
    assert [len(r.slots) for r in hunter.runs()] == [2]
    assert f"the table at {start:#x} has more than 2 slots; only the first 2 are kept" in hunter.notes
    whole = Hunter(sc.image(), sc.codemap(), sc.ranges(), [], HuntOptions(MSVC, 0, 1, explicit_start=start))
    assert [len(r.slots) for r in whole.runs()] == [3] and not any("more than" in n for n in whole.notes)


def test_stores_far_outside_an_object_are_ignored():
    sc, w = msvc_pair()
    refs, stores, calls = sc.facts()
    far = [VptrStore(w["base_ctor"], 1, 9, 0, 0, 1 << 40, w["derived"]),
           VptrStore(w["base_ctor"], 1, 9, 0, 0, -(1 << 40), w["derived"])]
    result = hunt(sc.image(), sc.codemap(), sc.ranges(), [], HuntOptions(MSVC), refs=refs, stores=stores + far,
                  calls=calls)
    assert result.stats["stores"] == len(stores) and result == run(sc)


def test_tables_whose_constructors_were_not_read_say_so_first():
    sc, w = msvc_pair()
    refs, stores, calls = sc.facts()
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(MSVC))
    hunter.tables(refs)
    result = hunter.finish([], calls, unread=frozenset({w["derived"], 0xDEAD}))
    plans = {p.address: p for p in result.tables}
    assert plans[w["derived"]].evidence[0] == hunt_module.UNREAD_EVIDENCE
    assert hunt_module.UNREAD_EVIDENCE not in plans[w["base"]].evidence
    plain = Hunter(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(MSVC))
    plain.tables(refs)
    again = plain.finish([], calls, unread=None)  # type: ignore[arg-type]
    assert all(hunt_module.UNREAD_EVIDENCE not in p.evidence for p in again.tables)
    assert [p.confidence for p in again.tables] == [p.confidence for p in result.tables]  # evidence only


def test_choose_walk_reads_one_function_per_table_before_the_rest():
    choose = hunt_module.choose_walk
    by_table = {0x10: {3, 4}, 0x20: {4}, 0x30: {1}}
    assert choose([1, 2, 3, 4], by_table, 2) == ([3, 4], [0x30])
    assert choose([1, 2, 3, 4], by_table, 3) == ([1, 3, 4], [])
    assert choose([1, 2, 3, 4], by_table, 4) == ([1, 2, 3, 4], [])
    assert choose([3, 5], {0x10: {3}, 0x20: {3, 5}}, 1) == ([3], [])  # a shared function covers both tables
    assert choose([1, 2, 3], {0x10: {3}, 0x20: set()}, 2) == ([1, 3], [])  # no referencing function: not missed
    assert choose([1, 2], {0x10: {2}}, 0) == ([], [0x10])
    # the old cut (lowest addresses first) would read 1 and 2 only and leave both tables without a function
    assert choose([1, 2, 7, 9], {0x10: {7}, 0x20: {9}}, 2) == ([7, 9], [])


def test_unread_evidence_only_where_no_store_reached_the_table():
    sc, w = msvc_pair()
    refs, stores, calls = sc.facts()
    assert any(s.table == w["derived"] for s in stores)
    hunter = Hunter(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(MSVC))
    hunter.tables(refs)
    result = hunter.finish(stores, calls, unread=frozenset({w["derived"]}))
    plans = {p.address: p for p in result.tables}
    assert all(hunt_module.UNREAD_EVIDENCE not in p.evidence for p in result.tables)
    assert plans[w["derived"]].evidence == run(sc).tables[[p.address for p in run(sc).tables].index(w["derived"])].evidence


def test_unread_evidence_fits_one_comment_evidence_item():
    from vtable_hunter.core import report

    assert len(hunt_module.UNREAD_EVIDENCE) <= 80
    assert hunt_module.UNREAD_EVIDENCE.isascii()
    item = report._plain(hunt_module.UNREAD_EVIDENCE, 80)
    assert item == hunt_module.UNREAD_EVIDENCE  # not clipped in the binary comment
