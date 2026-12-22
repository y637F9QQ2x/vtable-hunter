"""bn_adapter: failed reads and caps that drop evidence are logged at warn level and noted in the report."""

from __future__ import annotations

import binaryninja as bn

from vtable_hunter import bn_adapter as adapter
from vtable_hunter.core.model import RefInfo, Table

from bnviews import view_from_scenario
from vtfixtures import msvc_pair

RO = bn.SegmentFlag.SegmentReadable
RX = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable


def _facts(sc):
    view = view_from_scenario(sc)
    image = adapter.image_from_view(view)
    from vtable_hunter.core.hunt import Hunter
    from vtable_hunter.core.model import HuntOptions
    hunter = Hunter(image, adapter.code_map(view, adapter.view_symbols(view)), adapter.scan_ranges(view, True),
                    [], HuntOptions(sc.abi))
    tables = hunter.tables(adapter.collect_refs(view, hunter.ref_queries()))
    return view, image, tables


def _warned(text: str) -> bool:
    return any(text in t for level, t, _g in bn.LOG if level == "warn")


def test_unreadable_reference_ranges_are_warned_and_noted():
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    view.fail_refs = True
    notes = []
    assert adapter.collect_refs(view, [(w["base"], 64), (w["derived"], 8)], notes=notes) == {}
    assert notes == ["references to 2 table slot ranges could not be read"]
    assert _warned("references to 2 table slot ranges")
    view.fail_refs = False
    notes = []
    adapter.collect_refs(view, [(w["base"], 64)], notes=notes)
    assert notes == []


def test_symbol_and_function_caps_reach_the_report(monkeypatch):
    view = bn.BinaryView(b"\0" * 0x10, segments=[bn.Segment(0, 0x10, RX)])
    for start in range(0, 6):
        view.add_fake_function(start, 1)
        view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, start, f"d{start}"))
    monkeypatch.setattr(adapter, "MAX_FUNCTIONS", 3)
    notes = []
    facts = adapter.view_symbols(view, notes=notes)
    adapter.code_map(view, facts, notes=notes)
    assert notes == ["only the first 3 symbols are read", "only the first 3 functions are used"]
    sc, _w = msvc_pair()
    result = adapter.hunt_view(view_from_scenario(sc))
    assert any("only the first 3 functions are used" in note for note in result.notes)


def test_skipped_functions_and_got_references_are_warned_and_noted():
    sc, w = msvc_pair()
    view, image, tables = _facts(sc)
    view.get_function_at(w["derived_ctor"]).il_error = RuntimeError("no IL")
    _s, _c, notes = adapter.collect_facts(view, tables, image)
    assert "the IL of 1 functions could not be read" in notes
    assert _warned("the IL of 1 functions")
    got_table = Table(tables[0].address, tables[0].end, tables[0].slots, refs=RefInfo((), (0x5,), (0x5,)))
    view.fail_refs = True
    notes = []
    assert adapter._functions_to_walk(view, [got_table], notes=notes) == []
    assert notes == ["code references to 1 GOT entries could not be read"] and _warned("1 GOT entries")


def test_calls_past_the_per_function_cap_are_noted(monkeypatch):
    sc, w = msvc_pair()
    view, image, tables = _facts(sc)
    _s, calls, notes = adapter.collect_facts(view, tables, image)
    assert calls and notes == []
    monkeypatch.setattr(adapter, "MAX_CALLS_PER_FUNCTION", 0)
    _s, calls, notes = adapter.collect_facts(view, tables, image)
    assert calls == [] and any(n.startswith("at least ") and "calls past 0 per function" in n for n in notes)
    assert _warned("calls past 0 per function were not read")


def test_on_demand_loads_past_the_cap_are_counted_and_noted(monkeypatch):
    from vtable_hunter.core.memory import MemoryImage

    view = bn.BinaryView(b"\x11" * 0x40, start=0x5000, segments=[bn.Segment(0x5000, 0x40, RO)])
    loader = adapter._Loader(view, MemoryImage([], ptrsize=8), [(0x5000, 0x5040)])
    monkeypatch.setattr(adapter, "MAX_ON_DEMAND", 1)
    assert loader.load(0x5000) == 0x1111111111111111 and loader.refused == 0
    assert loader.load(0x5000) == 0x1111111111111111  # cached: not refused
    assert loader.load(0x5008) is None and loader.load(0x5010) is None and loader.refused == 2

    class Refusing(adapter._Loader):
        def __init__(self, *args):
            super().__init__(*args)
            self.refused = 3

    sc, _w = msvc_pair()
    view, image, tables = _facts(sc)
    monkeypatch.setattr(adapter, "_Loader", Refusing)
    _s, _c, notes = adapter.collect_facts(view, tables, image)
    assert "at least 3 IL loads were not read (cap 1)" in notes and _warned("3 IL loads")
