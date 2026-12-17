"""core.plan: statuses, fills, names, collisions, function ownership, classes and statistics."""

from __future__ import annotations

from vtable_hunter.core.model import (APPLY, BELOW, CODE, FILL, FUNC, KEPT_OURS, KEPT_TYPED, KEPT_USER, MSVC, PURE,
                                      SHARED, STATE_EMPTY, STATE_OURS, STATE_POINTER, STATE_STRUCT, STATE_USER,
                                      TOO_SHORT, TYPE_ABSENT, TYPE_EMPTY, TYPE_OTHER, TYPE_OURS, TYPE_STRUCT, Anchor,
                                      Edge, ExistingType, HuntOptions, Slot, Table)
from vtable_hunter.core.plan import build_plan

OPTIONS = HuntOptions(MSVC)


def table(address: int, targets, kinds=None, anchor=None) -> Table:
    kinds = kinds or [FUNC] * len(targets)
    slots = tuple(Slot(address + 8 * i, t, k, t) for i, (t, k) in enumerate(zip(targets, kinds)))
    return Table(address, address + 8 * len(slots), slots, ".rdata", anchor=anchor)


def plan(tables, scores=None, edges=(), groups=None, existing=None, names=None, options=OPTIONS, **kwargs):
    scores = scores or {t.address: (80, ("evidence",)) for t in tables}
    return build_plan(tables, scores, list(edges), groups or {}, existing or {}, names or {}, options, **kwargs)


def by_address(result):
    return {p.address: p for p in result.tables}


def test_statuses():
    tables = [table(0x100, [1, 2]), table(0x200, [3, 4]), table(0x300, [5]), table(0x400, [6, 7]),
              table(0x500, [8, 9]), table(0x600, [10, 11]), table(0x700, [12, 13]), table(0x800, [14])]
    scores = {t.address: (80, ()) for t in tables}
    scores[0x200] = (59, ("weak",))
    existing = {0x400: ExistingType(0x400, STATE_STRUCT, ("X", "VTable"), 3),
                0x500: ExistingType(0x500, STATE_USER), 0x600: ExistingType(0x600, STATE_OURS, ("Y", "VTable")),
                0x700: ExistingType(0x700, STATE_POINTER)}
    result = plan(tables, scores, existing=existing, confirmed={0x800})
    status = {a: p.status for a, p in by_address(result).items()}
    assert status == {0x100: APPLY, 0x200: BELOW, 0x300: TOO_SHORT, 0x400: KEPT_TYPED, 0x500: KEPT_USER,
                      0x600: KEPT_OURS, 0x700: APPLY, 0x800: APPLY}
    assert by_address(result)[0x400].type_name == ("X", "VTable") and by_address(result)[0x300].type_name == ()
    assert result.stats["status_apply"] == 3 and result.stats["tables"] == 8
    assert [p.address for p in result.writing] == [0x100, 0x700, 0x800]
    assert by_address(result)[0x100].comment[0].startswith("class_100 virtual table, 2 slots, confidence 80")
    assert by_address(result)[0x200].comment == () and by_address(result)[0x200].member_names == ()


def test_fill_selection_prefers_the_named_class_primary():
    anchor_derived = Anchor(0x100, "Derived::`vftable'{for `Base'}", ("Derived",), MSVC, ("Base",))
    anchor_base = Anchor(0x200, "Base::`vftable'", ("Base",), MSVC)
    tables = [table(0x100, [1, 2], anchor=anchor_derived), table(0x200, [1, 3], anchor=anchor_base),
              table(0x300, [4, 5]), table(0x400, [6, 7]), table(0x500, [8, 9])]
    empty = ("Base", "VTable")
    existing = {0x100: ExistingType(0x100, STATE_EMPTY, empty), 0x200: ExistingType(0x200, STATE_EMPTY, empty),
                0x300: ExistingType(0x300, STATE_EMPTY, ("Other", "VTable")),
                0x400: ExistingType(0x400, STATE_EMPTY, ("Other", "VTable")),
                0x900: ExistingType(0x900, STATE_EMPTY, ("Unscanned", "VTable"))}
    result = plan(tables, existing=existing)
    status = {a: p.status for a, p in by_address(result).items()}
    assert status == {0x100: SHARED, 0x200: FILL, 0x300: FILL, 0x400: SHARED, 0x500: APPLY}
    filled = by_address(result)[0x200]
    assert filled.type_name == empty and filled.this_class == ("Base",) and filled.class_name == ("Base",)
    assert by_address(result)[0x300].class_name == ("Other",)  # named after the referenced type
    assert result.stats["empty_vtable_before"] == 3 and result.stats["empty_vtable_after"] == 1


def test_explicit_start_is_lenient_but_keeps_types():
    tables = [table(0x100, [1])]
    lenient = HuntOptions(MSVC, 0, 1, 1, explicit_start=0x100)
    assert plan(tables, {0x100: (5, ())}, options=lenient).tables[0].status == APPLY
    existing = {0x100: ExistingType(0x100, STATE_EMPTY, ("A", "VTable"))}
    assert plan(tables, {0x100: (5, ())}, existing=existing, options=lenient).tables[0].status == FILL
    existing = {0x100: ExistingType(0x100, STATE_STRUCT, ("A", "VTable"), 2)}
    assert plan(tables, {0x100: (5, ())}, existing=existing, options=lenient).tables[0].status == KEPT_TYPED


def test_type_names_avoid_taken_names():
    anchor = Anchor(0x100, "??_7A@@6B@", ("A",), MSVC)
    tables = [table(0x100, [1, 2], anchor=anchor), table(0x200, [3, 4], anchor=Anchor(0x200, "a", ("A",), MSVC)),
              table(0x300, [5, 6], anchor=Anchor(0x300, "b", ("B",), MSVC)),
              table(0x400, [7, 8], anchor=Anchor(0x400, "c", ("C",), MSVC))]
    states = {("A", "VTable"): TYPE_STRUCT, ("B", "VTable"): TYPE_OURS, ("B", "VTable_300"): TYPE_OTHER,
              ("C", "VTable"): TYPE_EMPTY, ("A",): TYPE_STRUCT, ("C",): "bogus"}
    result = plan(tables, type_state=lambda name: states.get(name, TYPE_ABSENT))
    plans = by_address(result)
    assert plans[0x100].type_name == ("A", "VTable_100")
    assert plans[0x200].class_name == ("A_200",) and plans[0x200].type_name == ("A_200", "VTable")
    assert plans[0x300].status == KEPT_TYPED and "every type name for it is taken" in plans[0x300].evidence
    assert plans[0x400].type_name == ("C", "VTable")  # an empty type nobody references is filled
    classes = {c.name: c for c in result.classes}
    assert not classes[("A",)].define and classes[("A_200",)].define and not classes[("C",)].define
    assert ("B",) not in classes  # no table of B is written
    assert any("the type A exists" in note for note in result.notes)


def test_secondary_tables_classes_and_this_types():
    tables = [table(0x100, [1, 2]), table(0x200, [3]), table(0x300, [4, 5]), table(0x400, [6]),
              table(0x500, [7], anchor=Anchor(0x500, "x", ("D",), MSVC, ("Right",))), table(0x800, [8, 9])]
    groups = {0x200: (0x100, 16), 0x400: (0x300, 8), 0x500: (0x300, 24), 0x700: (0x100, 8), 0x300: (0x200, 0),
              0x900: (0x900, 8), 0x800: (0x200, 8)}  # unknown, offset 0, itself, and a secondary as primary
    edges = [Edge(0x200, 0x400, 16, "constructor/destructor call", 3, 2)]
    result = plan(tables, edges=edges, groups=groups, confirmed={0x200, 0x400, 0x500})
    plans = by_address(result)
    assert plans[0x200].vptr_offset == 16 and plans[0x200].primary == 0x100
    assert plans[0x800].vptr_offset == 0 and plans[0x800].primary == 0x800
    assert plans[0x300].class_name == ("D",)  # named by the anchor of its secondary table
    assert plans[0x200].type_name == ("class_100", "VTable_for_D") and plans[0x200].this_class == ("D",)
    assert plans[0x400].type_name == ("D", "VTable_8") and plans[0x400].this_class == ("D",)
    assert plans[0x500].type_name == ("D", "VTable_for_Right")
    classes = {c.primary: c for c in result.classes}
    assert classes[0x100].vptrs == ((0, 0x100, ("class_100", "VTable")), (16, 0x200, ("class_100", "VTable_for_D")))
    assert classes[0x100].size == 24 and classes[0x300].size == 32
    assert plans[0x200].bases == ((("D",), 16, "constructor/destructor call, 2 functions"),)
    assert any("derives from D at +0x10" in line for line in plans[0x200].comment)
    assert any("secondary vptr at +0x10" in line for line in plans[0x200].comment)


def test_function_names_follow_the_base_most_owner():
    base = table(0x100, [0x10, 0x11, 0x99], [FUNC, FUNC, PURE])
    derived = table(0x200, [0x10, 0x21, 0x22, 0x23], [FUNC, FUNC, FUNC, CODE])
    other = table(0x300, [0x30, 0x10])          # 0x10 at another index: ambiguous
    icf = table(0x400, [0x40, 0x41])
    icf_twin = table(0x500, [0x40, 0x51])       # 0x40 shared by unrelated tables at one index
    second = table(0x600, [0x61])
    edges = [Edge(0x200, 0x100, 0, "constructor/destructor call", 3, 1)]
    names = {0x11: "Base::run", 0x21: "sub_21", 0x22: "Derived::go"}
    result = plan([base, derived, other, icf, icf_twin, second], edges=edges, names=names,
                  groups={0x600: (0x400, 16)}, confirmed={0x600})
    named = {f.address: f.name for f in result.function_names}
    assert named == {0x21: "class_200::vfunc_1", 0x23: "class_200::vfunc_3", 0x30: "class_300::vfunc_0",
                     0x41: "class_400::vfunc_1", 0x51: "class_500::vfunc_1", 0x61: "class_400::vfunc_10_0"}
    assert result.functions_to_create == (0x23,)
    plans = by_address(result)
    assert plans[0x100].member_names == ("vfunc_0", "run", "vfunc_2")
    assert plans[0x200].member_names == ("vfunc_0", "vfunc_1", "go", "vfunc_3")
    capped = plan([base, derived], edges=edges, max_function_names=1)
    assert len(capped.function_names) == 1 and any("stopped naming" in note for note in capped.notes)


def test_inherited_slots_are_named_after_the_base():
    base = table(0x100, [0x10, 0x11])
    derived = table(0x200, [0x10, 0x21])
    grand = table(0x300, [0x10, 0x21, 0x31])
    edges = [Edge(0x200, 0x100, 0, "call", 3, 1), Edge(0x300, 0x200, 0, "call", 3, 1),
             Edge(0x900, 0x100, 0, "dangling", 3, 1), Edge(0x100, 0x100, 0, "self", 3, 1)]
    result = plan([base, derived, grand], edges=edges)
    named = {f.address: f.name for f in result.function_names}
    assert named[0x10] == "class_100::vfunc_0" and named[0x21] == "class_200::vfunc_1"
    assert len(result.edges) == 2 and result.stats["edges"] == 2


def test_names_are_sanitized_and_unique():
    weird = Anchor(0x100, "x", ("bad\x00name", "y" * 400), MSVC)
    tables = [table(0x100, [1, 2], anchor=weird), table(0x200, [3, 4], anchor=weird)]
    result = plan(tables)
    plans = by_address(result)
    assert plans[0x100].class_name[0] == "badname" and len(plans[0x100].class_name[1]) == 256
    assert plans[0x100].class_name != plans[0x200].class_name
    assert plan([], stats={"runs": 7}).stats["runs"] == 7


def test_for_base_tables_of_one_class_are_one_class():
    """PDB symbols ``Foo::`vftable'{for `A'}`` and ``{for `B'}`` without stores: one class, no guessed offsets."""
    first = Anchor(0x100, "??_7Foo@@6BA@@@", ("Foo",), MSVC, ("A",))
    second = Anchor(0x200, "??_7Foo@@6BB@@@", ("Foo",), MSVC, ("B",))
    tables = [table(0x100, [0x10, 0x11], anchor=first), table(0x200, [0x20, 0x21], anchor=second)]
    result = plan(tables)
    plans = by_address(result)
    assert plans[0x100].class_name == plans[0x200].class_name == ("Foo",)
    assert plans[0x100].type_name == ("Foo", "VTable_for_A") and plans[0x200].type_name == ("Foo", "VTable_for_B")
    assert result.classes == ()  # no store says where either vptr is
    named = {f.address: f.name for f in result.function_names}
    assert named[0x10] == "Foo::vfunc_for_A_0" and named[0x21] == "Foo::vfunc_for_B_1"
    # a constructor store at offset 0 places the first table: it is the class's primary, the other has no member
    placed = plan(tables, primary_tables={0x100})
    plans = by_address(placed)
    assert plans[0x100].type_name == ("Foo", "VTable") and plans[0x200].type_name == ("Foo", "VTable_for_B")
    assert [(c.name, [o for o, _a, _n in c.vptrs]) for c in placed.classes] == [(("Foo",), [0])]
    # a store pairs them: one class with both vptrs
    grouped = plan(tables, groups={0x200: (0x100, 16)})
    assert [(c.name, [o for o, _a, _n in c.vptrs]) for c in grouped.classes] == [(("Foo",), [0, 16])]
    # two tables both known to sit at offset 0 are two classes (one name gets an address suffix)
    plain = [table(0x100, [1, 2], anchor=Anchor(0x100, "a", ("Foo",), MSVC)),
             table(0x200, [3, 4], anchor=Anchor(0x200, "b", ("Foo",), MSVC, ("B",)))]
    both = plan(plain, primary_tables={0x200})
    assert sorted(c.name for c in both.classes) == [("Foo",), ("Foo_200",)]
    lone = plan([table(0x300, [5, 6], anchor=Anchor(0x300, "c", ("Bar",), MSVC, ("Base",)))])
    assert by_address(lone)[0x300].type_name == ("Bar", "VTable") and len(lone.classes) == 1


def test_offsets_from_the_binary_are_bounded():
    from vtable_hunter.core.model import MAX_VPTR_OFFSET

    tables = [table(0x100, [1, 2]), table(0x200, [3]), table(0x300, [4]), table(0x400, [5])]
    groups = {0x200: (0x100, 0x7FFFFFFFFFFF0000), 0x300: (0x100, 12), 0x400: (0x100, MAX_VPTR_OFFSET)}
    edges = [Edge(0x200, 0x100, 1 << 40, "call", 3, 1), Edge(0x300, 0x100, 4, "call", 3, 1),
             Edge(0x400, 0x100, 8, "call", 3, 1)]
    result = plan(tables, edges=edges, groups=groups, confirmed={0x200, 0x300, 0x400})
    plans = by_address(result)
    assert plans[0x200].vptr_offset == 0 and plans[0x300].vptr_offset == 0
    assert plans[0x400].vptr_offset == MAX_VPTR_OFFSET and [(e.base, e.offset) for e in result.edges] == [(0x100, 8)]
    assert max(c.size for c in result.classes) == MAX_VPTR_OFFSET + 8


def test_thumb_targets_progress_and_cancellation():
    import pytest

    from vtable_hunter.core.errors import AnalysisCancelled

    thumb = Table(0x100, 0x108, (Slot(0x100, 0x1001, CODE, 0x1000), Slot(0x104, 0x1010, CODE, 0x1010)), ".rdata")
    said = []
    result = plan([thumb], confirmed={0x100}, ptrsize=4, progress=said.append)
    assert result.functions_to_create == (0x1000, 0x1010) and result.thumb_targets == (0x1000,)
    assert said[0] == "Naming classes" and "Naming functions" in said
    many = [table(0x1000 + 0x100 * i, [i * 2 + 1, i * 2 + 2]) for i in range(600)]
    for limit in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        polls = []

        def cancel():
            polls.append(1)
            return len(polls) >= limit

        with pytest.raises(AnalysisCancelled):
            plan(many, edges=[Edge(0x1000, 0x1100, 0, "call", 3, 1)], should_cancel=cancel)
    assert plan(many, should_cancel=lambda: False).stats["tables"] == 600
