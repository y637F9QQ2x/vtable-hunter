"""bn_adapter: facts gathered from a (fake) view, the MLIL walk, existing types, and writing the plan."""

from __future__ import annotations

import binaryninja as bn
import pytest

from vtable_hunter import bn_adapter as adapter
from vtable_hunter.core.errors import AnalysisCancelled, ParseError
from vtable_hunter.core.model import (APPLY, CONST, DATA, FILL, ITANIUM, KEPT_OURS, KEPT_TYPED, KEPT_USER, MSVC, RAW,
                                      RELRO, STATE_EMPTY, STATE_NONE, STATE_OURS, STATE_POINTER, STATE_STRUCT,
                                      STATE_USER, TYPE_ABSENT, TYPE_EMPTY, TYPE_OTHER, TYPE_OURS, TYPE_STRUCT, CODE,
                                      Slot, Table, TablePlan, RefInfo)

from bnviews import add, const, const_ptr, il, load, var, view_from_scenario
from vtfixtures import (CALL, OBJ_LOCAL, OBJ_NEW, STORE, STYLE_DIRECT, STYLE_STRUCT, Scenario, forest, itanium_mi,
                        msvc_pair)

Op = bn.MediumLevelILOperation
RO = bn.SegmentFlag.SegmentReadable
RW = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable
RX = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable
SEM = bn.SectionSemantics


def struct_type(*members):
    builder = bn.StructureBuilder.create()
    for offset, name in members:
        builder.insert(offset, bn.Type.int(8), name)
    return bn.Type.structure_type(builder)


def ntr(*name):
    return bn.Type.named_type_reference(bn.NamedTypeReferenceClass.StructNamedTypeClass, list(name))


# --------------------------------------------------------------------------- geometry


def test_image_from_view_reads_file_backed_segments_only():
    data = bytes(range(256)) * 4
    view = bn.BinaryView(data, start=0x1000, segments=[bn.Segment(0x1000, 0x100, RX), bn.Segment(0x1100, 0x200, RO, 0x10),
                                                       bn.Segment(0x1300, 0x100, 0), bn.Segment(0x1400, 0x10, RW, 0)])
    image = adapter.image_from_view(view)
    assert [(r.start, len(r.data), r.executable) for r in image.regions] == [(0x1000, 0x100, True), (0x1100, 0x10, False)]
    small = adapter.image_from_view(view, max_bytes=0x80)
    assert [r.start for r in small.regions] == [0x1100] and any("larger than" in t for _l, t, _g in bn.LOG)
    whole = bn.BinaryView(b"\x01" * 16, start=0x40, segments=[])
    assert adapter.image_from_view(whole).regions[0].start == 0x40
    big = bn.BinaryView(b"\0" * 8, arch=bn.Architecture("ppc", 4, bn.Endianness.BigEndian))
    assert adapter.view_arch(big) == (4, True) and adapter.image_from_view(big).big_endian
    odd = bn.BinaryView(b"", arch=bn.Architecture("weird", 2))
    assert adapter.view_arch(odd) == (8, False)


def test_scan_ranges_by_semantics_and_names():
    segments = [bn.Segment(0x1000, 0x1000, RX), bn.Segment(0x2000, 0x1000, RO), bn.Segment(0x3000, 0x2000, RW)]
    sections = [bn.Section(".text", 0x1000, 0x800, SEM.ReadOnlyCodeSectionSemantics),
                bn.Section(".rodata_in_text", 0x1800, 0x100, SEM.ReadOnlyDataSectionSemantics),
                bn.Section(".plt_like", 0x1900, 0x100),
                bn.Section(".rdata", 0x2000, 0x400, SEM.ReadOnlyDataSectionSemantics),
                bn.Section(".init_array", 0x2400, 0x10, SEM.ReadOnlyDataSectionSemantics),
                bn.Section("__DATA_CONST.__const", 0x2500, 0x100, SEM.ReadWriteDataSectionSemantics),
                bn.Section("__DATA_CONST.__got", 0x2600, 0x100, SEM.ReadWriteDataSectionSemantics),
                bn.Section(".misc", 0x2700, 0x100),
                bn.Section(".debug_info", 0x2800, 0x100),
                bn.Section(".data.rel.ro", 0x3000, 0x200, SEM.ReadWriteDataSectionSemantics),
                bn.Section(".data", 0x3200, 0x200, SEM.ReadWriteDataSectionSemantics),
                bn.Section(".got", 0x3400, 0x100, SEM.ReadWriteDataSectionSemantics),
                bn.Section(".writable_default", 0x3500, 0x100),
                bn.Section("extern", 0x4000, 0x100, SEM.ExternalSectionSemantics),
                bn.Section(".empty", 0x4100, 0)]
    view = bn.BinaryView(b"\0" * 0x4000, start=0x1000, segments=segments, sections=sections)
    found = [(r.section, r.kind) for r in adapter.scan_ranges(view)]
    assert found == [(".rodata_in_text", CONST), (".rdata", CONST), ("__DATA_CONST.__const", RELRO), (".misc", CONST),
                     (".data.rel.ro", RELRO)]
    writable = [(r.section, r.kind) for r in adapter.scan_ranges(view, writable=True)]
    assert (".data", DATA) in writable and (".writable_default", DATA) in writable and (".got", DATA) not in writable


def test_rodata_in_an_executable_segment_is_data():
    """No ``-z separate-code``: .rodata shares the R-X segment with .text; a typeinfo there is no code."""
    import struct

    text, rodata = 0x1000, 0x2000
    functions = [text, text + 0x40, text + 0x80]
    typeinfo = rodata + 0x100
    group = rodata + 0x200
    data = bytearray(0x2000)
    struct.pack_into("<4Q", data, group - text, 0, typeinfo, functions[0], functions[1])
    arch = bn.Architecture("x86_64", 8)
    view = bn.BinaryView(bytes(data), start=text, arch=arch, platform=bn.Platform("linux-x86_64", arch),
                         segments=[bn.Segment(text, 0x2000, RX)],
                         sections=[bn.Section(".text", text, 0x1000, SEM.ReadOnlyCodeSectionSemantics),
                                   bn.Section(".rodata", rodata, 0x1000, SEM.ReadOnlyDataSectionSemantics)])
    for start in functions:
        view.add_fake_function(start, 0x20)
    view.add_code_ref(functions[2] + 4, group + 16, functions[2])
    result = adapter.hunt_view(view)
    assert result.abi == ITANIUM and [p.address for p in result.tables] == [group + 16]  # no decoy at group + 8
    assert "Itanium header, offset-to-top 0 (+15)" in result.tables[0].evidence
    cmap = adapter.code_map(view, adapter.view_symbols(view))
    assert cmap.classify(typeinfo)[0] == "other" and cmap.classify(functions[0])[0] == "func"
    assert cmap.classify(text + 0x800)[0] == CODE
    image = adapter.image_from_view(view)
    assert image.is_executable(text + 0x800) and not image.is_executable(typeinfo) and image.is_mapped(typeinfo)
    # a section-less view keeps the segment flags
    bare = bn.BinaryView(bytes(data), start=text, arch=arch, segments=[bn.Segment(text, 0x2000, RX)])
    assert adapter.image_from_view(bare).is_executable(typeinfo)


def test_data_sections_are_never_executable():
    view = bn.BinaryView(b"\0" * 0x100, segments=[bn.Segment(0, 0x100, RX)],
                         sections=[bn.Section(".text", 0, 0x40, SEM.ReadOnlyCodeSectionSemantics),
                                   bn.Section(".data.rel.ro", 0x40, 0x20), bn.Section(".rodata", 0x80, 0x10,
                                                                                    SEM.ReadOnlyDataSectionSemantics)])
    assert adapter._data_spans(view) == [(0x40, 0x60), (0x80, 0x90)]
    assert adapter._data_spans(bn.BinaryView(b"")) == []


def test_scan_ranges_without_sections():
    view = bn.BinaryView(b"\0" * 0x300, start=0, segments=[bn.Segment(0, 0x100, RX), bn.Segment(0x100, 0x100, RW),
                                                           bn.Segment(0x200, 0x100, 0)])
    assert [(r.start, r.kind) for r in adapter.scan_ranges(view)] == [(0x100, RAW)]
    all_code = bn.BinaryView(b"\0" * 0x100, segments=[bn.Segment(0, 0x100, RX | bn.SegmentFlag.SegmentWritable)])
    assert [(r.start, r.end) for r in adapter.scan_ranges(all_code)] == [(0, 0x100)]


def test_abi_alignment_and_symbols():
    windows = bn.BinaryView(b"", view_type="PE")
    elf = bn.BinaryView(b"", view_type="ELF", platform=bn.Platform("windows-x86", None))
    raw_child = bn.BinaryView(b"", view_type="Raw", parent_view=bn.BinaryView(b"", view_type="PE"))
    assert adapter.view_abi(windows) == MSVC and adapter.view_abi(elf) == MSVC and adapter.view_abi(raw_child) == MSVC
    assert adapter.view_abi(windows, 1, 5) == ITANIUM and adapter.view_abi(bn.BinaryView(b"")) == ITANIUM
    assert adapter.view_abi(bn.BinaryView(b"", view_type="Raw")) == ITANIUM
    for name, expected in (("thumb2", (2, True)), ("armv7", (2, True)), ("arm64", (4, False)), ("x86_64", (1, False))):
        view = bn.BinaryView(b"", arch=bn.Architecture(name, 4, instr_alignment=4 if name != "x86_64" else 1))
        assert adapter._code_alignment(view) == expected, name
    view = bn.BinaryView(b"", arch=bn.Architecture("x86", 4, instr_alignment=0))
    assert adapter._code_alignment(view) == (1, False)
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, 0x10, "A::`vftable'", raw_name="??_7A@@6B@"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.ExternalSymbol, 0x20, "__cxa_pure_virtual"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.ImportedFunctionSymbol, 0x30, "memcpy", raw_name="_Zmemcpy"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.FunctionSymbol, 0x40, "_purecall"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.LibraryFunctionSymbol, 0x50, "strlen"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.ImportAddressSymbol, 0x60, "__imp_x"))
    facts = adapter.view_symbols(view)
    assert [(s.address, s.name, s.raw_name) for s in facts.symbols] == [(0x10, "A::`vftable'", "??_7A@@6B@")]
    assert facts.externs == {0x20: "__cxa_pure_virtual", 0x30: "memcpy"} and facts.pure == [0x40]
    assert (facts.msvc_names, facts.itanium_names) == (1, 1)
    view.fail_symbols = True
    assert adapter.view_symbols(view).symbols == []  # falls back to the (also failing) name dictionary
    view.fail_symbols = False
    with pytest.raises(AnalysisCancelled):
        adapter.view_symbols(view, cancelled=lambda: True)


def test_code_map_from_functions():
    view = bn.BinaryView(b"\0" * 0x1000, start=0x1000, segments=[bn.Segment(0x1000, 0x800, RX),
                                                                 bn.Segment(0x1800, 0x800, RO)])
    first = view.add_fake_function(0x1000, 0x40)
    first.ranges.append((0x1400, 0x1410))
    second = view.add_fake_function(0x1100, 0x20)
    second.ranges_error = RuntimeError("no ranges")
    third = view.add_fake_function(0x1200)
    third.ranges = []
    cmap = adapter.code_map(view, adapter.SymbolFacts(externs={0x9000: "f"}, pure=[0x1200]))
    assert cmap.function_count == 3 and cmap.is_interior(0x1404) and cmap.is_interior(0x1110)
    assert cmap.classify(0x1600)[0] == CODE and cmap.classify(0x1900)[0] == "other"
    assert cmap.classify(0x1200)[0] == "pure"
    with pytest.raises(AnalysisCancelled):
        adapter.code_map(view, adapter.SymbolFacts(), cancelled=lambda: True)


def test_code_map_progress_and_caps(monkeypatch):
    view = bn.BinaryView(b"\0" * 0x10, segments=[bn.Segment(0, 0x10, RX)])
    for start in range(0, 6):
        view.add_fake_function(start, 1)
    monkeypatch.setattr(adapter, "MAX_FUNCTIONS", 3)
    said = []
    cmap = adapter.code_map(view, adapter.SymbolFacts(), progress=said.append)
    assert cmap.function_count == 3 and any("only the first 3 functions" in t for _l, t, _g in bn.LOG)
    broken = bn.BinaryView(b"\0" * 0x10)
    func = broken.add_fake_function(0, 1)
    func.ranges_error = RuntimeError("x")
    func.ranges = []
    assert adapter.code_map(broken, adapter.SymbolFacts()).function_count == 1


# --------------------------------------------------------------------------- references and IL


def test_collect_refs_maps_ranged_queries_back_to_slots():
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    view.add_data_ref(0x1500, w["derived"])
    got = sc.got()
    slot = sc.put(got, [w["base"]])
    view._sections[".got"] = bn.Section(".got", got.base, 0x100, SEM.ReadWriteDataSectionSemantics)
    view.add_data_ref(slot, w["base"])
    said = []
    refs = adapter.collect_refs(view, [(w["base"], 64), (w["base"] + 0x1000, 8)] + [(0, 8)] * 64, progress=said.append)
    assert {site for site, _f in refs[w["base"]].code_sites} == {sc.site(sc.bodies[0], 0), sc.site(sc.bodies[2], 0)}
    assert refs[w["derived"]].data_sources == (0x1500,) and refs[w["base"]].got_sources == (slot,)
    assert said and said[-1].startswith("Reading references")
    view.fail_refs = True
    assert adapter.collect_refs(view, [(w["base"], 64)]) == {}
    with pytest.raises(AnalysisCancelled):
        adapter.collect_refs(view, [(w["base"], 64)], cancelled=lambda: True)


def _facts(sc):
    view = view_from_scenario(sc)
    image = adapter.image_from_view(view)
    from vtable_hunter.core.hunt import Hunter
    from vtable_hunter.core.model import HuntOptions
    hunter = Hunter(image, adapter.code_map(view, adapter.view_symbols(view)), adapter.scan_ranges(view, True),
                    [], HuntOptions(sc.abi))
    tables = hunter.tables(adapter.collect_refs(view, hunter.ref_queries()))
    return view, image, tables


@pytest.mark.parametrize("style", [0, STYLE_STRUCT, STYLE_DIRECT])
def test_mlil_walk_finds_stores_and_calls(style):
    sc, w = msvc_pair()
    for body in sc.bodies:
        body.style = style
    view, image, tables = _facts(sc)
    stores, calls, notes = adapter.collect_facts(view, tables, image)
    _r, truth_stores, truth_calls = sc.facts()
    assert {(s.function, s.table, s.offset, s.base_param) for s in stores} == \
        {(s.function, s.table, s.offset, 0) for s in truth_stores}
    assert {(c.function, c.callee, c.offset, c.base_param) for c in calls} == \
        {(c.function, c.callee, c.offset, 0) for c in truth_calls}
    assert notes == []


def test_mlil_walk_through_the_got_and_secondary_offsets():
    sc, w = itanium_mi()
    view, image, tables = _facts(sc)
    stores, calls, _notes = adapter.collect_facts(view, tables, image)
    found = {(s.table, s.offset) for s in stores if s.function == w["c_ctor"]}
    assert found == {(w["c"], 0), (w["c_b"], w["second"])}
    assert {(c.callee, c.offset) for c in calls if c.function == w["c_ctor"]} == {(w["a_ctor"], 0),
                                                                                    (w["b_ctor"], w["second"])}


def test_mlil_walk_edge_cases(monkeypatch):
    sc = Scenario(MSVC)
    rdata = sc.section(".rdata", CONST)
    data = sc.section(".data", DATA, writable=True)
    f = [sc.function() for _ in range(3)]
    table = sc.table(rdata, "A", [f[0], f[1]])
    sc.put(rdata, [0])
    pointer_in_data = sc.put(data, [table])
    user = sc.function(0x100)
    view, image, tables = _facts(sc)
    func = view.get_function_at(user)
    this, other, reg, reg2 = (bn.Variable(func, 1, i, i) for i in range(4))
    func.params = [this, other]
    broken = il(Op.MLIL_STORE, user + 0x48, 9, dest=var(this), src=const_ptr(table))
    broken.broken = True
    func.il = [
        il(Op.MLIL_SET_VAR, user, 0, dest=reg, src=il(Op.MLIL_SUB, left=var(other), right=const(8))),
        il(Op.MLIL_STORE, user + 4, 1, dest=var(reg), src=il(Op.MLIL_ZX, src=const_ptr(table))),
        il(Op.MLIL_STORE, user + 8, 2, dest=const_ptr(0x7000), src=const_ptr(table)),
        il(Op.MLIL_SET_VAR, user + 12, 3, dest=reg2, src=const_ptr(0x7100)),
        il(Op.MLIL_STORE, user + 16, 4, dest=add(var(reg2), const(16)), src=const_ptr(table)),
        il(Op.MLIL_SET_VAR, user + 20, 5, dest=reg, src=load(const_ptr(pointer_in_data))),
        il(Op.MLIL_STORE, user + 24, 6, dest=var(this), src=var(reg)),  # a load from writable data: not folded
        il(Op.MLIL_CALL, user + 28, 7, output=[this], dest=var(other), params=[var(this)]),  # an indirect call
        il(Op.MLIL_STORE, user + 32, 8, dest=add(const(-8 & 0xFFFFFFFFFFFFFFFF), var(this)), src=const_ptr(table)),
        broken,
        il(Op.MLIL_STORE, user + 0x50, 10, dest=il(Op.MLIL_SUB, left=const(8), right=var(other)), src=const_ptr(table)),
        il(Op.MLIL_CALL, user + 0x54, 11, output=[], dest=const_ptr(f[2]), params=[]),
    ]
    view.add_code_ref(user + 4, table, user)
    tables = [Table(t.address, t.end, t.slots, refs=RefInfo(((user + 4, user),)) if t.address == table else t.refs)
              for t in tables]
    stores, calls, notes = adapter.collect_facts(view, tables, image)
    summary = sorted((s.site - user, s.offset, s.base_param) for s in stores)
    assert summary[0] == (4, -8, 1)  # other - 8
    assert summary[1][0] == 8 and summary[1][2] == -1  # into a global
    assert summary[2][:2] == (16, 16) and summary[2][2] == -1
    assert summary[3][:2] == (32, -8) and summary[3][2] == -1  # "this" was the output of a call before
    assert len(stores) == 4 and calls == [] and notes == []
    monkeypatch.setattr(adapter, "MAX_IL_INSTRUCTIONS", 2)
    _s, _c, notes = adapter.collect_facts(view, tables, image)
    assert "more than 2 IL instructions" in notes[0]
    monkeypatch.setattr(adapter, "MAX_WALK_FUNCTIONS", 0)
    stores, _c, notes = adapter.collect_facts(view, tables, image)
    assert stores == [] and notes[0].startswith("only 0 of ") and "(one per table first, then by address)" in notes[0]


def test_partial_writes_forget_what_was_known():
    sc = Scenario(MSVC)
    rdata = sc.section(".rdata", CONST)
    f = [sc.function() for _ in range(2)]
    table = sc.table(rdata, "A", f)
    sc.put(rdata, [0])
    user = sc.function(0x100)
    view, image, tables = _facts(sc)
    func = view.get_function_at(user)
    this, reg, high, low = (bn.Variable(func, 1, i, i) for i in range(4))
    func.params = [this]
    func.il = [
        il(Op.MLIL_SET_VAR, user, 0, dest=reg, src=var(this)),
        il(Op.MLIL_SET_VAR_FIELD, user + 4, 1, dest=reg, offset=0, src=const(1)),
        il(Op.MLIL_STORE, user + 8, 2, dest=var(reg), src=const_ptr(table)),
        il(Op.MLIL_SET_VAR, user + 12, 3, dest=high, src=var(this)),
        il(Op.MLIL_SET_VAR, user + 16, 4, dest=low, src=const_ptr(table)),
        il(Op.MLIL_SET_VAR_SPLIT, user + 20, 5, high=high, low=low, src=const(0)),
        il(Op.MLIL_STORE, user + 24, 6, dest=var(high), src=var(low)),
        il(Op.MLIL_STORE, user + 28, 7, dest=var(this), src=const_ptr(table)),
    ]
    tables = [Table(t.address, t.end, t.slots, refs=RefInfo(((user + 8, user),))) for t in tables]
    stores, _calls, _notes = adapter.collect_facts(view, tables, image)
    assert [(s.site - user, s.base_param) for s in stores] == [(8, -1), (28, 0)]


def test_mlil_walk_skips_functions_without_il():
    sc, w = msvc_pair()
    view, image, tables = _facts(sc)
    view.get_function_at(w["base_ctor"]).il = None
    view.get_function_at(w["derived_ctor"]).il_error = RuntimeError("no IL")
    view.get_function_at(w["base_dtor"]).params = None  # parameters cannot be read
    del view._functions[w["derived_dtor"]]
    stores, calls, _notes = adapter.collect_facts(view, tables, image, progress=lambda _t: None)
    assert {s.function for s in stores} == {w["base_dtor"]} and stores[0].base_param == -1
    with pytest.raises(AnalysisCancelled):
        adapter.collect_facts(view, tables, image, cancelled=lambda: True)
    got_table = Table(tables[0].address, tables[0].end, tables[0].slots, refs=RefInfo((), (0x5,), (0x5,)))
    view.fail_refs = True
    assert adapter._functions_to_walk(view, [got_table]) == []


# --------------------------------------------------------------------------- existing types and state


def test_existing_types():
    view = bn.BinaryView(b"\0" * 0x100)
    view.define_user_type(["Full", "VTable"], struct_type((0, "a")))
    view.define_user_type(["Empty", "VTable"], struct_type())
    view.define_user_type(["Mine", "VTable"], struct_type((0, "x")))
    view.define_user_type(["Plain"], struct_type())
    view.define_user_type(["Alias"], bn.Type.int(4))
    view.add_auto_data_var(0x10, ntr("Full", "VTable"))
    view.add_auto_data_var(0x18, ntr("Empty", "VTable"))
    view.add_auto_data_var(0x20, ntr("Missing", "VTable"))
    view.define_user_data_var(0x28, ntr("Mine", "VTable"))
    view.add_auto_data_var(0x30, bn.Type.pointer(view.arch, bn.Type.void()))
    view.define_user_data_var(0x38, bn.Type.array(bn.Type.int(8), 4))
    view.add_auto_data_var(0x40, ntr("Missing"))
    view.define_user_data_var(0x48, ntr("Alias"))
    view.add_auto_data_var(0x50, struct_type((0, "m")))
    view.add_auto_data_var(0x58, struct_type())
    view.define_user_data_var(0x60, ntr("Plain"))
    found = adapter.existing_types(view, range(0x08, 0x68, 8), {"types": ["Mine::VTable"]})
    states = {a: (e.state, e.type_name) for a, e in found.items()}
    assert states[0x08] == (STATE_NONE, ())
    assert states[0x10] == (STATE_STRUCT, ("Full", "VTable")) and found[0x10].members == 1
    assert states[0x18] == (STATE_EMPTY, ("Empty", "VTable")) and states[0x20] == (STATE_EMPTY, ("Missing", "VTable"))
    assert states[0x28] == (STATE_OURS, ("Mine", "VTable"))
    assert states[0x30][0] == STATE_POINTER and states[0x38][0] == STATE_USER
    assert states[0x40] == (STATE_POINTER, ("Missing",)) and states[0x48] == (STATE_USER, ("Alias",))
    assert states[0x50][0] == STATE_STRUCT and states[0x58][0] == STATE_POINTER
    assert states[0x60] == (STATE_USER, ("Plain",))
    with pytest.raises(AnalysisCancelled):
        adapter.existing_types(view, [0x10], {}, cancelled=lambda: True)


def test_existing_types_survive_api_errors(monkeypatch):
    view = bn.BinaryView(b"")
    monkeypatch.setattr(view, "get_data_var_at", lambda addr: (_ for _ in ()).throw(RuntimeError("x")))
    assert adapter.existing_types(view, [0x10], {})[0x10].state == STATE_NONE
    assert adapter._components("A::B") == ("A", "B") and adapter._components("") == ()

    class Broken:
        @property
        def members(self):
            raise RuntimeError("no members")

    assert adapter._members(Broken()) == 0


def test_type_state():
    view = bn.BinaryView(b"")
    view.define_user_type(["A"], struct_type((0, "x")))
    view.define_user_type(["B"], struct_type())
    view.define_user_type(["C"], struct_type((0, "y")))
    view.define_user_type(["D"], bn.Type.int(4))
    check = adapter.type_state(view, {"types": ["C"]})
    assert [check(n) for n in (("A",), ("B",), ("C",), ("D",), ("E",))] == [TYPE_STRUCT, TYPE_EMPTY, TYPE_OURS,
                                                                            TYPE_OTHER, TYPE_ABSENT]
    view.fail_types = None
    calls = []

    def failing(name):
        calls.append(name)
        raise RuntimeError("broken")

    view.get_type_by_name = failing  # type: ignore[method-assign]
    check = adapter.type_state(view, {})
    assert check(("X",)) == TYPE_OTHER and check(("X",)) == TYPE_OTHER and len(calls) == 1  # cached


def test_function_names_prefer_short_names():
    view = bn.BinaryView(b"")
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.FunctionSymbol, 0x10, "Foo::bar", "Foo::bar(int)",
                                          "?bar@Foo@@QEAAXH@Z"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.FunctionSymbol, 0x20, "", "", ""))
    assert adapter.function_names(view, [0x10, 0x20, 0x30]) == {0x10: "Foo::bar"}
    with pytest.raises(AnalysisCancelled):
        adapter.function_names(view, [0x10], cancelled=lambda: True)


def test_state_is_read_tolerantly():
    view = bn.BinaryView(b"")
    assert adapter.load_state(view) == {"tables": {}, "types": []}
    for value in ({"version": 2}, {"version": True}, [1, 2], "text", {"version": 1, "tables": 5}):
        view._metadata[adapter.STATE_KEY] = value
        assert adapter.load_state(view) == {"tables": {}, "types": []}, value
    view._metadata[adapter.STATE_KEY] = {"version": 1, "tables": [[16, "A", 2, 70], [True, "x", 1, 1], [1, 2, 3, 4],
                                                                   "junk", [32, "B", 1]],
                                         "types": ["A::VTable", 5, "A"]}
    assert adapter.load_state(view) == {"tables": {16: ("A", 2, 70)}, "types": ["A", "A::VTable"]}


# --------------------------------------------------------------------------- the whole search and the writes


def test_hunt_view_end_to_end_and_explicit_start():
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    said = []
    result = adapter.hunt_view(view, progress=said.append)
    assert {p.address for p in result.writing} == {w["base"], w["derived"]} and result.abi == MSVC
    assert said and len(result.edges) == 1
    here = adapter.hunt_view(view, explicit_start=w["derived"])
    assert [p.address for p in here.tables] == [w["derived"]] and here.tables[0].status == APPLY
    assert not any("Maximum tables" in note for note in here.notes)  # one table found is no cap hit
    first = adapter.hunt_view(view, explicit_start=w["base"])  # the run goes on past the derived table's start
    assert [p.address for p in first.tables] == [w["base"]] and not any("Maximum tables" in n for n in first.notes)
    with pytest.raises(ParseError):
        adapter.hunt_view(view, explicit_start=w["base"] - 8)


def _applied(sc, **options):
    view = view_from_scenario(sc)
    result = adapter.hunt_view(view)
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions(**options))
    return view, result, summary


def test_apply_writes_types_names_comments_tags_and_state():
    sc, w = msvc_pair()
    view, result, summary = _applied(sc)
    assert summary.errors == 0 and summary.tables == 2 and view.undo_groups == 1
    types = [m[1] for m in view.mutations if m[0] == "type"]
    base_class = "::".join(result.table_at(w["base"]).class_name)
    assert types.index(base_class) < types.index(base_class + "::VTable")  # the class first
    vtable = view.get_type_by_name([base_class, "VTable"])
    assert [(m.offset, m.name) for m in vtable.members] == [(0, "vfunc_0"), (8, "vfunc_1"), (16, "vfunc_2")]
    first = vtable.members[0].type.target
    assert first.parameters[0].name == "this" and str(first.parameters[0].type) == f"struct {base_class}*"
    assert view.get_data_var_at(w["base"]).type.name == [base_class, "VTable"]
    assert view.get_data_var_at(w["base"]).type.type_id  # bound to the defined type
    cls = view.get_type_by_name([base_class])
    assert [(m.offset, m.name) for m in cls.members] == [(0, "vtable")] and cls.width == 8
    assert view.get_symbol_at(w["base"]).name == f"{base_class}::vtable"
    assert view.get_symbol_at(w["f0"]).name == f"{base_class}::vfunc_0"
    assert view.comments[w["base"]].startswith("[vtable-hunter] ") and len(view.tags) == 2
    assert view.tag_types["VTable Hunter"].icon == "VT"
    state = view.query_metadata(adapter.STATE_KEY)
    assert state["version"] == 1 and [row[0] for row in state["tables"]] == sorted([w["base"], w["derived"]])
    assert base_class + "::VTable" in state["types"] and summary.rows()[0] == ("Tables typed", "2")
    again = adapter.hunt_view(view)
    assert {p.status for p in again.tables} == {KEPT_OURS}


def test_apply_keeps_what_others_typed_and_named():
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    view.define_user_type(["Taken", "VTable"], struct_type((0, "a")))
    view.add_auto_data_var(w["base"], ntr("Taken", "VTable"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, w["f2"], "Derived::go"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, w["derived"], "my_table"))
    result = adapter.hunt_view(view)
    assert result.table_at(w["base"]).status == KEPT_TYPED
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions(comment_tables=False, tag_tables=False))
    assert view.get_symbol_at(w["f2"]).name == "Derived::go" and view.get_symbol_at(w["derived"]).name == "my_table"
    assert summary.names_kept == 1 and view.comments == {} and view.tags == []
    assert w["f2"] not in {f.address for f in result.function_names}  # named functions are not planned
    derived_type = view.get_type_by_name(list(result.table_at(w["derived"]).type_name))
    assert "go" in [m.name for m in derived_type.members]
    user = view_from_scenario(sc)
    user.define_user_data_var(w["base"], bn.Type.array(bn.Type.int(8), 3))
    assert adapter.hunt_view(user).table_at(w["base"]).status == KEPT_USER


def test_apply_fills_empty_pdb_types_under_their_exact_name():
    sc, w = msvc_pair()
    sc.symbols.append((w["base"], "Base::`vftable'", "??_7Base@@6B@"))
    view = view_from_scenario(sc)
    view.define_user_type(["Base", "VTable"], struct_type())
    view.add_auto_data_var(w["base"], ntr("Base", "VTable"))
    view.add_auto_data_var(w["derived"], ntr("Derived", "VTable"))  # unresolved: no type of that name
    result = adapter.hunt_view(view)
    assert result.table_at(w["base"]).status == FILL and result.table_at(w["derived"]).status == FILL
    assert result.stats["empty_vtable_before"] == 2 and result.stats["empty_vtable_after"] == 0
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions())
    assert summary.filled == 2 and summary.data_vars == 0
    filled = view.get_type_by_name(["Base", "VTable"])
    assert len(filled.members) == 3 and view.get_type_by_name(["Derived", "VTable"]).members
    assert view.get_symbol_at(w["base"]).name == "??_7Base@@6B@"  # the PDB name stays
    assert str(filled.members[0].type.target.parameters[0].type) == "struct Base*"
    again = adapter.hunt_view(view)
    assert again.table_at(w["base"]).status == KEPT_OURS


def test_slot_types_follow_the_slot_functions():
    sc, w = msvc_pair(4)
    view = view_from_scenario(sc)
    named = view.get_function_at(w["f0"])
    named.function_type = bn.FunctionType(bn.Type.int(4), [bn.FunctionParameter(bn.Type.pointer(view.arch, ntr("X")),
                                                                                "self"),
                                                           bn.FunctionParameter(bn.Type.int(4), "n")],
                                          bn.CallingConvention("thiscall"), True)
    bare = view.get_function_at(w["f1"])
    bare.function_type = bn.FunctionType(bn.Type.void(), [])
    result = adapter.hunt_view(view)
    adapter.apply_plan(view, result, adapter.ApplyOptions())
    base = result.table_at(w["base"])
    vtable = view.get_type_by_name(list(base.type_name))
    first, pure, third = (m.type.target for m in vtable.members)
    assert [p.name for p in first.parameters] == ["self", "n"] and first.has_variable_arguments.value
    assert pure.calling_convention.name == "thiscall" and pure.parameters[0].name == "this"
    assert [p.name for p in third.parameters] == ["this"]
    assert vtable.members[0].type.width == 4


def test_apply_creates_functions_and_respects_the_platform():
    sc = Scenario(ITANIUM)
    relro = sc.section(".data.rel.ro", CONST)
    known = [sc.function() for _ in range(3)]
    hidden = sc.function(discovered=False)
    table = sc.table(relro, "F", known + [hidden])
    sc.put(relro, [0])
    sc.body([(STORE, 0, table)])
    view, result, summary = _applied(sc)
    assert result.functions_to_create == (hidden,) and summary.functions_created == 1
    assert view.get_function_at(hidden) is not None and view.get_symbol_at(hidden).name.endswith("::vfunc_3")
    headless = view_from_scenario(sc)
    headless.platform = None
    summary = adapter.apply_plan(headless, adapter.hunt_view(headless), adapter.ApplyOptions())
    assert summary.functions_created == 0 and any("no platform" in t for _l, t, _g in bn.LOG)
    plain = view_from_scenario(sc)
    summary = adapter.apply_plan(plain, adapter.hunt_view(plain), adapter.ApplyOptions(create_functions=False,
                                                                                       name_functions=False))
    assert summary.functions_created == 0 and summary.functions_named == 0


def test_cancelling_reverts_everything():
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    result = adapter.hunt_view(view)
    checks = []

    def cancel_later():
        checks.append(1)
        return len(checks) > 1

    summary = adapter.apply_plan(view, result, adapter.ApplyOptions(), cancelled=cancel_later)
    assert summary.cancelled and summary.reverted and view.reverted == 1
    assert view.user_types == {} and view.tags == [] and adapter.STATE_KEY not in view._metadata


def test_an_unexpected_exception_reverts_everything_and_propagates():
    sc, _w = msvc_pair()
    view = view_from_scenario(sc)
    result = adapter.hunt_view(view)
    calls = []

    def progress(text):
        calls.append(text)
        raise RuntimeError("the progress bar broke")

    many = type(result)(result.tables * 40, result.classes, result.edges, result.function_names,
                        result.functions_to_create, result.stats, result.notes, result.ptrsize, result.abi)
    with pytest.raises(RuntimeError, match="progress bar"):
        adapter.apply_plan(view, many, adapter.ApplyOptions(), progress=progress)
    assert calls and view.reverted == 1 and view.user_types == {} and view.data_vars == {}
    assert view.comments == {} and view.tags == [] and adapter.STATE_KEY not in view._metadata


def _long_tables(count: int = 3, slots: int = 4096):
    from vtable_hunter.core.model import HuntResult

    plans = []
    for number in range(count):
        address = 0x100000 + 0x10000 * number
        table_slots = tuple(Slot(address + 8 * i, 0x5000 + i, "extern", 0x5000 + i) for i in range(slots))
        plans.append(TablePlan(address, address + 8 * slots, table_slots, APPLY, 80, (), (f"C{number}",),
                               (f"C{number}", "VTable"), (f"C{number}",), tuple(f"m{i}" for i in range(slots)),
                               address))
    return HuntResult(tuple(plans), (), (), (), (), {}, (), 8, MSVC)


def test_typing_long_tables_polls_by_slots():
    result = _long_tables()
    total = sum(len(plan.slots) for plan in result.tables)
    polls = []

    def counting():
        polls.append(1)
        return False

    said = []
    view = bn.BinaryView(b"\0" * 0x100)
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions(), cancelled=counting, progress=said.append)
    assert summary.tables == 3 and not summary.cancelled
    assert len(polls) >= total // 256  # every 256 slot types inside a table, and every 1024 in the table loop
    assert [text for text in said if text.startswith("Typing")][:2] == ["Typing tables (0/3)", "Typing tables (1/3)"]
    polls.clear()

    def mid_table():
        polls.append(1)
        return len(polls) >= 5  # the fifth poll is inside the first table

    view = bn.BinaryView(b"\0" * 0x100)
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions(), cancelled=mid_table)
    assert summary.cancelled and summary.reverted and summary.tables == 0
    assert view.user_types == {} and view.reverted == 1 and adapter.STATE_KEY not in view._metadata


def test_every_apply_phase_reports_progress():
    sc = Scenario(ITANIUM)
    relro = sc.section(".data.rel.ro", CONST)
    known = [sc.function() for _ in range(3)]
    hidden = sc.function(discovered=False)
    table = sc.table(relro, "F", known + [hidden])
    sc.put(relro, [0])
    sc.body([(STORE, 0, table)])
    view = view_from_scenario(sc)
    result = adapter.hunt_view(view)
    assert result.functions_to_create and result.classes and result.function_names
    said = []
    adapter.apply_plan(view, result, adapter.ApplyOptions(), progress=said.append)
    phases = [text.split(" (")[0] for text in said]
    assert phases == ["Creating functions", "Defining classes", "Typing tables", "Naming functions", "Saving state"]
    assert said[0] == "Creating functions (0/1)" and said[2] == "Typing tables (0/1)"


def test_saving_the_state_reads_back_only_earlier_types(monkeypatch):
    sc, _w = msvc_pair()
    view = view_from_scenario(sc)
    result = adapter.hunt_view(view)
    saving = [False]
    while_saving = []
    loads = []
    original_fingerprint, original_store, original_load = adapter._fingerprint, adapter._store_state, adapter.load_state

    def fingerprint(type_obj):
        if saving[0]:
            while_saving.append(type_obj)
        return original_fingerprint(type_obj)

    def store(*args, **kwargs):
        saving[0] = True
        try:
            return original_store(*args, **kwargs)
        finally:
            saving[0] = False

    def load(bv):
        loads.append(bv)
        return original_load(bv)

    monkeypatch.setattr(adapter, "_fingerprint", fingerprint)
    monkeypatch.setattr(adapter, "_store_state", store)
    monkeypatch.setattr(adapter, "load_state", load)
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions())
    assert summary.types_defined + summary.classes_defined == 4
    assert while_saving == [] and len(loads) == 1  # this run's types keep the fingerprint taken when defined
    state = original_load(view)
    assert len(state["types"]) == 4 and set(state["fingerprints"]) == set(state["types"])
    # a later run reads back and checks the types of the earlier one
    again = adapter.apply_plan(view, adapter.hunt_view(view), adapter.ApplyOptions())
    assert again.tables == 0 and len(while_saving) == 4 and original_load(view)["types"] == state["types"]


def test_a_cancel_while_saving_the_state_reverts_the_run():
    sc, _w = msvc_pair()
    view = view_from_scenario(sc)
    names = [f"Old{i}" for i in range(600)]
    for name in names:
        view.define_user_type([name], struct_type((0, "x")))
    prints = {name: adapter._fingerprint(view.get_type_by_name([name])) for name in names}
    view._metadata[adapter.STATE_KEY] = {"version": 1, "tables": [], "types": names, "fingerprints": prints}
    stored = dict(view._metadata[adapter.STATE_KEY])
    before = dict(view.user_types)
    result = adapter.hunt_view(view)
    phase = [""]

    def progress(text):
        phase[0] = text

    summary = adapter.apply_plan(view, result, adapter.ApplyOptions(), progress=progress,
                                 cancelled=lambda: phase[0] == "Saving state (256/600)")
    assert summary.cancelled and summary.reverted and view.user_types == before
    assert view._metadata[adapter.STATE_KEY] == stored
    finished = adapter.apply_plan(view, result, adapter.ApplyOptions(), progress=progress)
    assert not finished.cancelled and len(adapter.load_state(view)["types"]) == 600 + 4


def test_undo_fallback_without_transactions():
    sc, _w = msvc_pair()

    class OldView(bn.BinaryView):
        undoable_transaction = None  # an older API

    for cancel in (False, True):
        view = OldView(b"")
        source = view_from_scenario(sc)
        view.__dict__.update(source.__dict__)
        result = adapter.hunt_view(view)
        summary = adapter.apply_plan(view, result, adapter.ApplyOptions(), cancelled=(lambda: cancel))
        assert summary.cancelled == cancel and summary.reverted == cancel
        assert bool(view.user_types) != cancel and view.undo_groups == (0 if cancel else 1)

    class Bare:
        pass

    with adapter._undo_group(Bare()) as state:
        assert not state.reverted
    with pytest.raises(RuntimeError):
        with adapter._undo_group(Bare()):
            raise RuntimeError("x")


def test_errors_are_counted_and_logged_once(monkeypatch):
    sc, _w = msvc_pair()
    view = view_from_scenario(sc)
    result = adapter.hunt_view(view)
    view.fail_types = RuntimeError("types are read-only")
    monkeypatch.setattr(adapter, "MAX_LOGGED_ERRORS", 1)
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions())
    assert summary.errors == 4 and summary.tables == 0 and summary.types_defined == 0
    warnings = [t for level, t, _g in bn.LOG if level == "warn"]
    assert any("could not define the class" in t for t in warnings)
    assert any("more errors follow" in t for t in warnings)
    view.fail_types = None
    view.fail_metadata = True
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions())
    # a state that cannot be stored is a warning and is counted in the summary's Errors row (later runs would keep
    # these types as foreign)
    assert summary.tables == 2 and any("could not store" in t for level, t, _g in bn.LOG if level == "warn")
    assert summary.errors == 1 and summary.rows()[-1][1] == "1"


def test_safety_net_keeps_types_that_appeared_meanwhile():
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    result = adapter.hunt_view(view)
    for plan in result.writing:
        view.define_user_type(list(plan.type_name), struct_type((0, "someone")))
    for cls in result.classes:
        view.define_user_type(list(cls.name), struct_type((0, "else")))
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions())
    assert summary.types_kept == 4 and summary.tables == 0 and summary.types_defined == 0


def test_function_creation_and_naming_errors_are_counted():
    sc = Scenario(ITANIUM)
    relro = sc.section(".data.rel.ro", CONST)
    known = [sc.function() for _ in range(3)]
    hidden = sc.function(discovered=False)
    table = sc.table(relro, "F", known + [hidden])
    sc.put(relro, [0])
    sc.body([(STORE, 0, table)])
    view = view_from_scenario(sc)
    result = adapter.hunt_view(view)

    def refuse(*_args, **_kwargs):
        raise RuntimeError("refused")

    view.create_user_function = refuse  # type: ignore[method-assign]
    view.define_user_symbol = refuse  # type: ignore[method-assign]
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions())
    assert summary.errors >= 2 and summary.functions_created == 0


def test_points_to_named_and_logging_helpers():
    arch = bn.Architecture()
    assert adapter._points_to_named(bn.Type.pointer(arch, ntr("A")))
    assert adapter._points_to_named(bn.Type.pointer(arch, struct_type()))
    assert not adapter._points_to_named(bn.Type.pointer(arch, bn.Type.int(4)))
    assert not adapter._points_to_named(bn.Type.int(8))
    adapter.show_message("t", "x", error=True)
    adapter.show_message("t", "y", warning=True)
    adapter.show_message("t", "z")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.ErrorIcon, bn.MessageBoxIcon.WarningIcon,
                                           bn.MessageBoxIcon.InformationIcon]
    adapter.show_report(None, "t", "m", "p")
    assert bn.REPORTS[-1][0] is None
    assert not adapter.ui_enabled()
    bn.STATE["ui"] = True
    assert adapter.ui_enabled()
    monkey = getattr(bn, "core_ui_enabled")
    try:
        bn.core_ui_enabled = lambda: (_ for _ in ()).throw(RuntimeError("x"))  # type: ignore[assignment]
        assert not adapter.ui_enabled()
    finally:
        bn.core_ui_enabled = monkey
    plan = TablePlan(0x10, 0x18, (Slot(0x10, 1, "extern", 1),), APPLY, 60, (), ("A",), ("A", "VTable"), ("A",),
                     ("m",), 0x10)
    types = adapter._Types(bn.BinaryView(b""), 8, MSVC, set())
    assert types.slot(plan, 0).target.parameters[0].name == "this"


# --------------------------------------------------------------------------- hardening: memory, symbols, references


def test_image_reads_only_what_is_searched_in_windows(monkeypatch):
    data = bytes(range(256)) * 64
    view = bn.BinaryView(data, start=0x10000, segments=[bn.Segment(0x10000, 0x1000, RX),
                                                        bn.Segment(0x11000, 0x3000, RO)])
    reads = []
    original = view.read

    def counting(addr, length):
        reads.append((addr, length))
        return original(addr, length)

    view.read = counting  # type: ignore[method-assign]
    monkeypatch.setattr(adapter, "READ_WINDOW", 0x400)
    said, notes = [], []
    image = adapter.image_from_view(view, wanted=[(0x11800, 0x12000), (0x11900, 0x11a00), (0x20000, 0x20010)],
                                    progress=said.append, notes=notes)
    assert [(r.start, len(r.data)) for r in image.regions] == [(0x11800, 0x800)]
    assert reads == [(0x11800, 0x400), (0x11c00, 0x400)] and notes == []
    assert image.is_mapped(0x10000) and image.is_executable(0x10800) and image.is_mapped(0x13000, 8)
    assert image.try_ptr(0x13000) is None and image.try_ptr(0x11800) is not None
    with pytest.raises(AnalysisCancelled):
        adapter.image_from_view(view, wanted=[(0x11000, 0x12000)], cancelled=lambda: True)
    short = bn.BinaryView(b"\x01" * 0x10, start=0x1000, segments=[bn.Segment(0x1000, 0x100, RO)])
    assert len(adapter.image_from_view(short).regions[0].data) == 0x10  # the view ended early
    two = adapter.image_from_view(view, wanted=[(0x11000, 0x11010), (0x12000, 0x12010)], progress=said.append)
    assert len(two.regions) == 2 and said[-1] == "Reading memory (2/2)"


def test_aliased_segments_cannot_multiply_the_memory_cost():
    raw = bn.BinaryView(b"\0" * 0x20000)  # a 128 KiB file whose 39 segments all map the same bytes
    segments = [bn.Segment(0x100000 * i, 0x100000, RO, 0x20000) for i in range(1, 40)]
    view = bn.BinaryView(b"\0" * 0x1000, start=0x100000, segments=segments, parent_view=raw)
    view.read = lambda addr, length: b"\0" * length  # type: ignore[method-assign]
    notes = []
    image = adapter.image_from_view(view, notes=notes)
    assert image.size <= 2 * 0x20000 + (1 << 20) and len(image.regions) == 10
    assert notes and "are not searched" in notes[0] and len(image.extents) == len(segments)

    class NoLength:
        parent_view = None

    assert adapter._file_length(NoLength()) is None


def test_symbols_are_read_one_window_at_a_time(monkeypatch):
    view = bn.BinaryView(b"\0" * 0x3000, start=0x1000, segments=[bn.Segment(0x1000, 0x3000, RO)],
                         sections=[bn.Section(".rdata", 0x1000, 0x3000), bn.Section("extern", 0x9000, 0x100)])
    for address in (0x1000, 0x2800, 0x3ff8, 0x9010):
        view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, address, f"??_7C{address:x}@@6B@"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, 0x7777, "outside"))
    for address in (0x2000, 0x2008, 0x2010, 0x2020):
        view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.ImportAddressSymbol, address, f"__imp_f{address:x}"))
    for name, address in (("__xc_a", 0x2100), ("___xc_z", 0x2140), ("__xi_a", 0x2200), ("__xt_z", 0x2300)):
        view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, address, name))
    queries = []
    original = view.get_symbols

    def windowed(start=None, length=None, namespace=None):
        queries.append((start, length))
        return original(start, length)

    view.get_symbols = windowed  # type: ignore[method-assign]
    monkeypatch.setattr(adapter, "SYMBOL_WINDOW", 0x1000)
    facts = adapter.view_symbols(view)
    assert queries == [(0x1000, 0x1000), (0x2000, 0x1000), (0x3000, 0x1000), (0x9000, 0x100)]
    assert sorted(s.address for s in facts.symbols if s.raw_name.startswith("??_7")) == [0x1000, 0x2800, 0x3ff8,
                                                                                       0x9010]
    assert facts.iat == [0x2000, 0x2008, 0x2010, 0x2020]
    assert facts.crt == {"xc_a": 0x2100, "xc_z": 0x2140, "xi_a": 0x2200, "xt_z": 0x2300}
    assert adapter.excluded_spans(facts, 8) == [(0x2000, 0x2018), (0x2020, 0x2028), (0x2100, 0x2148)]
    with pytest.raises(AnalysisCancelled):
        adapter.view_symbols(view, cancelled=lambda: True)
    calls = []

    def flaky(start=None, length=None, namespace=None):
        calls.append(start)
        if len(calls) > 1:
            raise RuntimeError("the core went away")
        return original(start, length)

    view.get_symbols = flaky  # type: ignore[method-assign]
    partial = adapter.view_symbols(view)  # what was read is kept, and nothing is read twice
    assert [s.address for s in partial.symbols] == [0x1000] and any("get_symbols failed" in t for _l, t, _g in bn.LOG)


def test_import_address_tables_in_rdata_are_not_searched():
    sc, w = msvc_pair()
    rdata = sc.sections[0]
    iat = sc.put(rdata, [sc.extern(f"Import{i}") for i in range(6)] + [0])
    view = view_from_scenario(sc)
    for index in range(6):
        view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.ImportAddressSymbol, iat + 8 * index, f"__imp_{index}"))
        view.add_code_ref(w["base_ctor"] + 0x10, iat + 8 * index, w["base_ctor"])
    result = adapter.hunt_view(view)
    assert {p.address for p in result.tables} == {w["base"], w["derived"]}
    plain = view_from_scenario(sc)  # without the symbols, the import pointers are a run of externs
    assert iat in {p.address for p in adapter.hunt_view(plain).tables}


def test_busy_chunks_are_split_until_every_table_start_is_seen(monkeypatch):
    sc = Scenario(MSVC)
    rdata = sc.section(".rdata", CONST)
    sc.put(rdata, [0])
    starts = [sc.table(rdata, f"T{i}", [sc.function() for _ in range(3)]) for i in range(40)]
    sc.put(rdata, [0])
    users = [sc.function(0x400) for _ in range(12)]
    for number, start in enumerate(starts):
        sc.code_refs.append((users[number % 12] + 4 * number, start, users[number % 12]))
    for user in users:  # one table is referenced from everywhere
        sc.code_refs += [(user + 0x200 + 4 * i, starts[7], user) for i in range(4)]
    view = view_from_scenario(sc)
    monkeypatch.setattr(adapter, "MAX_REF_ITEMS", 4)
    monkeypatch.setattr(adapter, "REF_CHUNK_SLOTS", 16)
    notes = []
    refs = adapter.collect_refs(view, [(starts[0], 40 * 24)], notes=notes)
    assert all(start in refs and refs[start].code_sites for start in starts)
    assert notes == ["1 table slots have more than 4 references; only the first 4 of each were read"]
    result = adapter.hunt_view(view)
    assert sorted(p.address for p in result.tables) == starts
    assert any("more than 4 references" in note for note in result.notes)


# --------------------------------------------------------------------------- hardening: what the view holds


def test_tables_inside_typed_data_are_kept():
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    view.define_user_data_var(w["base"] + 16, struct_type((0, "a"), (8, "b")))  # covers the derived table's start
    result = adapter.hunt_view(view)
    assert result.table_at(w["base"]).status == KEPT_TYPED  # it would overwrite the start of that structure
    assert result.table_at(w["derived"]).status == KEPT_TYPED  # it starts inside the structure
    loose = view_from_scenario(sc)
    loose.add_auto_data_var(w["derived"] - 8, bn.Type.array(bn.Type.int(8), 3))  # an analysis array: replaced
    found = adapter.existing_types(loose, [w["derived"], w["base"]], {}, ends={w["base"]: w["derived"]})
    assert found[w["derived"]].state == STATE_POINTER and found[w["base"]].state == STATE_NONE
    user = view_from_scenario(sc)
    user.define_user_data_var(w["derived"] - 8, bn.Type.array(bn.Type.int(8), 3))
    found = adapter.existing_types(user, [w["derived"], w["base"]], {}, ends={w["base"]: w["derived"]})
    assert found[w["derived"]].state == STATE_USER and found[w["base"]].state == STATE_USER
    ours = view_from_scenario(sc)
    adapter.apply_plan(ours, adapter.hunt_view(ours), adapter.ApplyOptions())
    inside = adapter.existing_types(ours, [w["base"] + 8], adapter.load_state(ours))
    assert inside[w["base"] + 8].state == STATE_OURS  # inside a table an earlier run typed


def test_a_rerun_keeps_the_class_name_an_earlier_run_gave_and_neighbours_name_nothing():
    from vtable_hunter.core.plan import build_plan
    from vtable_hunter.core.model import HuntOptions

    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    view.define_user_type(["Foo", "VTable"], struct_type())
    view.define_user_data_var(w["base"], ntr("Foo", "VTable"))  # a PDB-style empty type: filled as class Foo
    first = adapter.hunt_view(view)
    assert first.table_at(w["base"]).status == FILL and first.table_at(w["base"]).class_name == ("Foo",)
    adapter.apply_plan(view, first, adapter.ApplyOptions())
    state = adapter.load_state(view)
    assert state["tables"][w["base"]][0] == "Foo" and "Foo::VTable" in state["types"]
    again = adapter.hunt_view(view)
    assert again.table_at(w["base"]).status == KEPT_OURS and again.table_at(w["base"]).class_name == ("Foo",)
    assert again.table_at(w["derived"]).bases[0][0] == ("Foo",)
    own = adapter.existing_types(view, [w["base"]], state)[w["base"]]
    assert own.state == STATE_OURS and own.recorded == ("Foo",)
    # a table inside the data variable of Foo::VTable, or one whose end covers its start, is kept but is not Foo,
    # even when the stored state records class Foo at its own address
    inner, before = w["base"] + 8, w["base"] - 8
    state["tables"][inner] = state["tables"][before] = ("Foo", 2, 80)
    found = adapter.existing_types(view, [inner, before], state, ends={before: w["base"] + 8})
    for address in (inner, before):
        assert found[address].state == STATE_OURS and found[address].type_name == ("Foo", "VTable"), address
        assert found[address].recorded == (), address
        tables = [Table(address, address + 16, (Slot(address, w["f0"], CODE, w["f0"]),
                                                Slot(address + 8, w["f1"], CODE, w["f1"])), ".rdata")]
        result = build_plan(tables, {address: (80, ())}, [], {}, found, {}, HuntOptions(MSVC))
        assert result.tables[0].status == KEPT_OURS and result.tables[0].class_name == (f"class_{address:x}",)
    # the stored class must match the type at the address
    state["tables"][w["base"]] = ("Other", 3, 80)
    assert adapter.existing_types(view, [w["base"]], state)[w["base"]].recorded == ("Other",)
    assert adapter._state_class(("A<B::C>::D", 1, 1), ()) == ("A<B::C>", "D")
    for entry in (None, (), (5, 1, 1), ("", 1, 1), ("A<", 1, 1), "Foo"):
        assert adapter._state_class(entry, ("Foo", "VTable")) == (), entry
    assert adapter.existing_types(view, [w["base"]], ["Foo::VTable"])[w["base"]].recorded == ()


def test_a_base_vtable_type_on_a_derived_table_takes_no_class_name():
    """The user typed Derived's vftable with Base::VTable; Base keeps its symbol's name and its functions."""
    sc = Scenario(MSVC)
    rdata = sc.section(".rdata", CONST)
    f = [sc.function() for _ in range(4)]
    sc.put(rdata, [0])
    derived = sc.table(rdata, "Derived", [f[0], f[2], f[3]])
    sc.put(rdata, [0])
    base = sc.table(rdata, "Base", [f[0], f[1]], symbol="Base::`vftable'", raw_symbol="??_7Base@@6B@")
    sc.put(rdata, [0])
    base_ctor = sc.body([(STORE, 0, base)])
    sc.body([(CALL, base_ctor, 0), (STORE, 0, derived)])
    view = view_from_scenario(sc)
    view.define_user_type(["Base", "VTable"], struct_type((0, "m0"), (8, "m1"), (16, "m2")))
    view.define_user_data_var(derived, ntr("Base", "VTable"))
    result = adapter.hunt_view(view)
    kept, named = result.table_at(derived), result.table_at(base)
    assert kept.status == KEPT_TYPED and kept.class_name == (f"class_{derived:x}",)
    assert kept.bases[0][0] == ("Base",)
    assert named.status == APPLY and named.class_name == ("Base",)
    assert sorted(f.name for f in result.function_names) == ["Base::vfunc_0", "Base::vfunc_1"]
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions())
    assert "Base" in summary.defined and not any(name.startswith("Base_") for name in summary.defined)


def test_neighbour_lookups_survive_api_errors(monkeypatch):
    view = bn.BinaryView(b"\0" * 0x100)
    view.define_user_data_var(0x10, struct_type((0, "a")))
    monkeypatch.setattr(view, "get_previous_data_var_start_before", lambda addr: 1 / 0)
    monkeypatch.setattr(view, "get_next_data_var_start_after", lambda addr: 1 / 0)
    found = adapter.existing_types(view, [0x14, 0x20], {}, ends={0x14: 0x40, 0x20: 0x40})
    assert found[0x14].state == STATE_NONE and found[0x20].state == STATE_NONE

    class Bare:
        def get_data_var_at(self, addr):
            return None

    assert adapter._covering_var(Bare(), 0x10) == (None, False)
    assert adapter._guard_inside(Bare(), 0, 8, adapter._Ownership({})) is None


def test_a_later_run_keeps_a_class_the_user_extended():
    sc, w = itanium_mi(got=False)
    view = view_from_scenario(sc)
    here = adapter.hunt_view(view, explicit_start=w["c"])
    adapter.apply_plan(view, here, adapter.ApplyOptions())
    name = list(here.tables[0].class_name)
    first = view.get_type_by_name(name)
    assert [m.name for m in first.members] == ["vtable"]
    extended = first.mutable_copy()
    extended.insert(0x20, bn.Type.int(8), "user_field")
    view.define_user_type(name, bn.Type.structure_type(extended))
    result = adapter.hunt_view(view, min_confidence=0)
    assert result.table_at(w["c_b"]).status == APPLY and result.table_at(w["c"]).status == KEPT_OURS
    adapter.apply_plan(view, result, adapter.ApplyOptions())
    assert [m.name for m in view.get_type_by_name(name).members] == ["vtable", "user_field"]
    assert any("is kept as it is" in note for note in result.notes)


def test_an_unchanged_class_of_an_earlier_run_gains_the_vptrs_it_lacks():
    sc, w = itanium_mi(got=False)
    view = view_from_scenario(sc)
    here = adapter.hunt_view(view, explicit_start=w["c"])
    adapter.apply_plan(view, here, adapter.ApplyOptions())
    name = list(here.tables[0].class_name)
    summary = adapter.apply_plan(view, adapter.hunt_view(view, min_confidence=0), adapter.ApplyOptions())
    merged = view.get_type_by_name(name)
    second = w["second"]
    assert [(m.offset, m.name) for m in merged.members] == [(0, "vtable"), (second, "vtable_" + format(second, "x"))]
    assert summary.classes_defined >= 1 and "::".join(name) in adapter.load_state(view)["fingerprints"]
    again = adapter.apply_plan(view, adapter.hunt_view(view, min_confidence=0), adapter.ApplyOptions())
    assert again.classes_defined == 0  # nothing is missing any more


def test_after_an_undo_a_user_type_of_the_same_name_is_kept():
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    before = view._snapshot()
    result = adapter.hunt_view(view)
    adapter.apply_plan(view, result, adapter.ApplyOptions())
    name = list(result.table_at(w["base"]).class_name)
    view._restore(before)  # Undo; the stored state may survive it
    assert adapter.STATE_KEY in view._metadata and "::".join(name) in adapter.load_state(view)["types"]
    view.define_user_type(name, struct_type((0, "refcount"), (8, "flags")))
    adapter.apply_plan(view, adapter.hunt_view(view), adapter.ApplyOptions())
    assert [m.name for m in view.get_type_by_name(name).members] == ["refcount", "flags"]
    assert "::".join(name) not in adapter.load_state(view)["types"]  # no longer recorded as ours


def test_legacy_states_without_fingerprints_and_stale_names():
    view = bn.BinaryView(b"")
    view.define_user_type(["Kept"], struct_type((0, "vtable")))
    view._metadata[adapter.STATE_KEY] = {"version": 1, "tables": [], "types": ["Kept", "Gone"],
                                         "fingerprints": {"Kept": "x", 5: "y", "Gone": 7}}
    state = adapter.load_state(view)
    assert state["fingerprints"] == {"Kept": "x"}
    assert adapter.type_state(view, state)(("Kept",)) == TYPE_STRUCT  # the fingerprint does not match
    adapter._store_state(view, [], {})
    assert adapter.load_state(view)["types"] == []  # nothing verifiable is kept
    assert adapter._fingerprint(object()) == adapter._fingerprint(None) != ""

    class Unreadable:
        @property
        def members(self):
            raise RuntimeError("x")

    assert adapter._fingerprint(Unreadable()) == ""
    assert not adapter._Ownership({"types": ["A"], "fingerprints": {}}).owns("A", struct_type())


def test_the_state_is_stored_inside_the_undo_step():
    import contextlib

    sc, _w = msvc_pair()
    view = view_from_scenario(sc)
    inside = []
    depth = [0]
    transaction = view.undoable_transaction

    @contextlib.contextmanager
    def tracked():
        depth[0] += 1
        try:
            with transaction():
                yield
        finally:
            depth[0] -= 1

    view.undoable_transaction = tracked  # type: ignore[method-assign]
    store = view.store_metadata

    def recording(key, value, *args, **kwargs):
        inside.append(depth[0])
        return store(key, value)

    view.store_metadata = recording  # type: ignore[method-assign]
    adapter.apply_plan(view, adapter.hunt_view(view), adapter.ApplyOptions())
    assert inside == [1]


# --------------------------------------------------------------------------- hardening: functions and IL shapes


def test_thumb_functions_are_created_in_thumb_mode():
    sc = Scenario(ITANIUM, 4, thumb=True)
    relro = sc.section(".data.rel.ro", CONST)
    known = [sc.function() for _ in range(3)]
    hidden = sc.function(discovered=False)
    table = sc.table(relro, "F", known + [hidden])
    sc.put(relro, [0])
    sc.body([(STORE, 0, table)])
    view = view_from_scenario(sc)
    result = adapter.hunt_view(view)
    assert result.functions_to_create == (hidden,) and result.thumb_targets == (hidden,)
    summary = adapter.apply_plan(view, result, adapter.ApplyOptions())
    created = view.get_function_at(hidden)
    assert summary.functions_created == 1 and created.platform.name == "linux-thumb2"


def test_inlined_construction_of_locals_and_heap_objects():
    sc = Scenario(MSVC)
    rdata = sc.section(".rdata", CONST)
    f = [sc.function() for _ in range(6)]
    sc.put(rdata, [0])
    base = sc.table(rdata, "Base", [f[0], f[1]])
    sc.put(rdata, [0])
    derived = sc.table(rdata, "Derived", [f[0], f[2], f[3]])
    sc.put(rdata, [0])
    base_ctor = sc.body([(STORE, 0, base)])
    sc.body([(CALL, base_ctor, 0), (STORE, 0, derived)], obj=OBJ_LOCAL)   # Derived d;
    sc.body([(CALL, base_ctor, 0), (STORE, 0, derived)], obj=OBJ_NEW)     # new Derived
    view = view_from_scenario(sc)
    result = adapter.hunt_view(view)
    plan = result.table_at(derived)
    assert plan.status == APPLY and any("local or new object in 2 functions" in e for e in plan.evidence)
    assert [(e.derived, e.base, e.support) for e in result.edges] == [(derived, base, 2)]
    without = view_from_scenario(sc, with_il=False)
    assert adapter.hunt_view(without).table_at(derived).status != APPLY


def test_adversarial_forest_end_to_end_through_the_adapter():
    """The fake MLIL of every body, read by the adapter, gives the plan the core gets from the ground truth."""
    from vtable_hunter.core.hunt import hunt
    from vtable_hunter.core.model import HuntOptions

    for abi, ptrsize in ((MSVC, 8), (ITANIUM, 4)):
        sc = forest(abi, ptrsize, classes=60, seed=77, decoys=10, adversarial=True, got=abi == ITANIUM)
        view = view_from_scenario(sc)
        through_view = adapter.hunt_view(view)
        refs, stores, calls = sc.facts()
        truth = hunt(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(sc.abi), refs=refs,
                     stores=stores, calls=calls)
        assert {(p.address, p.end, p.status) for p in through_view.tables} == \
            {(p.address, p.end, p.status) for p in truth.tables}
        assert through_view.edges == truth.edges and through_view.classes == truth.classes
        expected = {t.address: t.end for t in sc.truth}
        applied = {p.address: p.end for p in through_view.tables if p.status == APPLY}
        exact = [a for a, end in applied.items() if expected.get(a) == end]
        assert len(exact) / len(expected) >= 0.85 and len(exact) == len(applied), (abi, len(exact), len(applied))


def test_the_il_reading_stops_at_the_store_and_call_budget(monkeypatch):
    sc, w = msvc_pair()
    view, image, tables = _facts(sc)
    monkeypatch.setattr(adapter, "MAX_STORES", 1)
    stores, calls, notes = adapter.collect_facts(view, tables, image)
    assert len(stores) == 1 and len(calls) <= 1
    assert any("stopped reading the IL after 1 vptr stores or calls" in note for note in notes)
