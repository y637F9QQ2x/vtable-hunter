"""core.hierarchy: call and overwrite evidence, own tables, secondary vptrs, conflicts and cycles."""

from __future__ import annotations

import pytest

from vtable_hunter.core import hierarchy
from vtable_hunter.core.errors import AnalysisCancelled
from vtable_hunter.core.hierarchy import CALL_EVIDENCE, infer, orient
from vtable_hunter.core.model import CODE, FUNC, PURE, CtorCall, ItaniumHeader, Slot, Table, VptrStore


def table(address: int, targets, header=None) -> Table:
    slots = []
    for index, target in enumerate(targets):
        kind = PURE if target == 0x9999 else CODE if target >= 0x8000 else FUNC
        slots.append(Slot(address + 8 * index, target, kind, target))
    return Table(address, address + 8 * len(slots), tuple(slots), header=header)


A = table(0x100, [0x10, 0x20])
B = table(0x200, [0x10, 0x30, 0x40])           # derives from A: shares slot 0, longer
P = table(0x300, [0x9999, 0x50])               # abstract
Q = table(0x400, [0x60, 0x50])                 # implements P
U = table(0x500, [0x70, 0x80])                 # same length as A, nothing shared
TABLES = {t.address: t for t in (A, B, P, Q, U)}


def store(function, order, table_address, offset=0, base=0, param=0, site=None):
    return VptrStore(function, site if site is not None else function + order, order, base, param, offset,
                     table_address)


def call(function, order, callee, offset=0, base=0):
    return CtorCall(function, function + order, order, callee, base, offset, 0)


def edges_of(stores, calls, tables=TABLES, **kwargs):
    edges, groups, notes = infer(tables, stores, calls, **kwargs)
    return {(e.derived, e.base, e.offset, e.evidence, e.strength, e.support) for e in edges}, groups, notes


def test_orient():
    assert orient(A, B) == (0x200, 0x100, "shared slots, longer table")
    assert orient(B, A) == (0x200, 0x100, "shared slots, longer table")
    assert orient(P, Q) == (0x400, 0x300, "pure-virtual slot")
    assert orient(Q, P) == (0x400, 0x300, "pure-virtual slot")
    assert orient(A, U) is None
    both = table(0x600, [0x9999, 0x9999])
    mixed = table(0x700, [0x9999, 0x51])
    assert orient(both, table(0x800, [0x9999, 0x9999, 0x1])) is None
    assert orient(mixed, table(0x900, [0x61, 0x9999])) is None  # pure on both sides


def test_constructor_and_destructor_calls_agree():
    # ctors: base ctor called before the own store; dtors: own store before the base dtor call
    stores = [store(0x1000, 1, 0x100), store(0x2000, 2, 0x200), store(0x3000, 0, 0x100), store(0x4000, 0, 0x200)]
    calls = [call(0x2000, 1, 0x1000), call(0x4000, 1, 0x3000)]
    edges, groups, notes = edges_of(stores, calls)
    assert edges == {(0x200, 0x100, 0, CALL_EVIDENCE, 3, 2)} and groups == {} and notes == []


def test_inlined_bases_do_not_confuse_call_evidence():
    # the base's ctor inlines the grandparent (stores A then B); its dtor stores B then A; the
    # derived class (Q, unrelated slots) calls them
    stores = [store(0x1000, 0, 0x100), store(0x1000, 1, 0x500),  # ctor of U's class: inlined A first
              store(0x2000, 0, 0x500), store(0x2000, 1, 0x100),  # dtor of U's class: A restored last
              store(0x3000, 1, 0x400), store(0x4000, 0, 0x400)]
    calls = [call(0x3000, 0, 0x1000), call(0x4000, 1, 0x2000)]
    edges, _groups, notes = edges_of(stores, calls)
    assert (0x400, 0x500, 0, CALL_EVIDENCE, 3, 2) in edges
    assert any("direction unknown" in note for note in notes)  # A and U carry no slot evidence


def test_mixed_store_order_falls_back_to_slot_orientation():
    stores = [store(0x1000, 0, 0x100), store(0x1000, 2, 0x200), store(0x2000, 0, 0x300), store(0x2000, 3, 0x300)]
    calls = [call(0x2000, 1, 0x1000)]  # stores before and after the call
    edges, _g, _n = edges_of(stores, calls)
    assert (0x300, 0x200, 0, CALL_EVIDENCE, 3, 1) in edges  # 0x1000's own table is B (it derives from A)
    edges, _g, _n = edges_of([store(0x1000, 0, 0x100), store(0x1000, 2, 0x500), store(0x2000, 0, 0x300),
                              store(0x2000, 3, 0x300)], calls)
    assert not [e for e in edges if e[3] == CALL_EVIDENCE]  # A/U cannot be ordered


def test_calls_that_prove_nothing_are_ignored():
    stores = [store(0x1000, 1, 0x100), store(0x2000, 2, 0x100), store(0x5000, 0, 0x200, param=-1, base=1000)]
    calls = [call(0x2000, 1, 0x1000),            # same table on both sides
             call(0x2000, 0, 0x2000),            # recursion
             call(0x2000, 3, 0x7777),            # callee without stores
             call(0x6000, 0, 0x1000),            # caller without stores at that location
             call(0x2000, 4, 0x5000)]            # callee stores into a non-parameter
    edges, _g, _n = edges_of(stores, calls)
    assert edges == set()


def test_overwrite_edges_are_oriented_by_slots_only():
    stores = [store(0x1000, 0, 0x400), store(0x1000, 1, 0x300),   # dtor order: derived first
              store(0x2000, 0, 0x100), store(0x2000, 1, 0x200), store(0x2000, 2, 0x200),
              store(0x3000, 0, 0x100), store(0x3000, 1, 0x500)]
    edges, _g, notes = edges_of(stores, [])
    assert (0x400, 0x300, 0, "vptr overwrite (pure-virtual slot)", 2, 1) in edges
    assert (0x200, 0x100, 0, "vptr overwrite (shared slots, longer table)", 2, 1) in edges
    assert any("0x100 and 0x500 are related" in note for note in notes)


def test_secondary_vptrs_group_with_the_primary():
    second = table(0x600, [0x11, 0x12], ItaniumHeader(0x5F0, -16, 0))
    wrong_header = table(0x700, [0x13], ItaniumHeader(0x6F0, -8, 0))
    member = table(0x800, [0x14])
    tables = {**TABLES, 0x600: second, 0x700: wrong_header, 0x800: member}
    stores = [store(0x1000, 0, 0x200), store(0x1000, 1, 0x600, offset=16), store(0x1000, 2, 0x700, offset=24),
              store(0x1000, 3, 0x800, offset=32), store(0x2000, 0, 0x800),  # 0x800 is some class's primary
              store(0x3000, 0, 0x400, base=1001, param=-1), store(0x3000, 1, 0x600, offset=16, base=1001, param=-1)]
    edges, groups, notes = edges_of(stores, [], tables)
    assert groups == {0x600: (0x200, 16)}
    assert any("several primary tables" in note for note in notes)


def test_multiple_inheritance_call_edges():
    b2 = table(0x600, [0x11])
    tables = {**TABLES, 0x600: b2, 0x650: table(0x650, [0x15])}
    stores = [store(0x1000, 0, 0x100), store(0x1100, 0, 0x650),
              store(0x2000, 2, 0x200), store(0x2000, 3, 0x600, offset=16)]
    calls = [call(0x2000, 0, 0x1000), call(0x2000, 1, 0x1100, offset=16)]
    edges, groups, _n = edges_of(stores, calls, tables)
    assert (0x200, 0x100, 0, CALL_EVIDENCE, 3, 1) in edges and (0x600, 0x650, 16, CALL_EVIDENCE, 3, 1) in edges
    assert groups == {0x600: (0x200, 16)}


def test_conflicts_keep_the_strongest_edge():
    stores = [store(0x1000, 0, 0x100), store(0x1100, 0, 0x500), store(0x2000, 2, 0x200), store(0x3000, 2, 0x200),
              store(0x4000, 2, 0x200)]
    calls = [call(0x2000, 0, 0x1000), call(0x3000, 0, 0x1000), call(0x4000, 0, 0x1100)]
    edges, _g, notes = edges_of(stores, calls)
    assert edges == {(0x200, 0x100, 0, CALL_EVIDENCE, 3, 2)}
    assert any("chosen over 0x500" in note for note in notes)


def test_cycles_are_broken_at_the_weakest_edge():
    stores = [store(0x1000, 1, 0x100), store(0x2000, 1, 0x200), store(0x2100, 1, 0x200),
              store(0x3000, 0, 0x100), store(0x3000, 1, 0x200)]
    calls = [call(0x1000, 0, 0x2000), call(0x2000, 0, 0x1000), call(0x2100, 0, 0x1000)]
    edges, _g, notes = edges_of(stores, calls)
    assert {(d, b) for d, b, *_rest in edges} == {(0x200, 0x100)}
    assert any("closes a cycle" in note for note in notes)


def _chain(length: int):
    tables = {0x10000 + 0x100 * i: table(0x10000 + 0x100 * i, [0x1000 + i]) for i in range(length)}
    stores = [store(0x100000 + 0x10 * i, 1, 0x10000 + 0x100 * i) for i in range(length)]
    calls = [call(0x100000 + 0x10 * i, 0, 0x100000 + 0x10 * (i - 1)) for i in range(1, length)]
    return tables, stores, calls


def test_deep_chains_and_caps(monkeypatch):
    tables, stores, calls = _chain(60)
    edges, _g, notes = edges_of(stores, calls, tables)
    assert len(edges) == 59 and notes == []
    # a cycle check that would walk more than MAX_DEPTH levels gives up: that one edge is dropped, with a note
    tables, stores, calls = _chain(80)
    edges, _g, notes = edges_of(stores, calls, tables)
    assert len(edges) == 78 and any("too deep or too wide" in note for note in notes)
    monkeypatch.setattr(hierarchy, "MAX_VISITED", 3)
    wide = {0x50000 + 0x100 * i: table(0x50000 + 0x100 * i, [0x2000 + i]) for i in range(8)}
    stores = [store(0x200000 + 0x10 * i, 1, 0x50000 + 0x100 * i) for i in range(8)]
    calls = [call(0x200000 + 0x10 * i, 0, 0x200000 + 0x10 * (i + 1)) for i in range(7)]
    calls.append(call(0x200000 + 0x10 * 7, 0, 0x200000))
    edges, _g, notes = edges_of(stores, calls, wide)
    assert any("too deep or too wide" in note for note in notes)


def test_edge_and_note_caps(monkeypatch):
    stores = [store(0x1000, 1, 0x100), store(0x2000, 2, 0x200), store(0x3000, 2, 0x400)]
    calls = [call(0x2000, 0, 0x1000), call(0x3000, 0, 0x1000)]
    edges, _g, _n = edges_of(stores, calls, max_edges=1)
    assert len(edges) == 1
    monkeypatch.setattr(hierarchy, "MAX_NOTES", 2)
    unrelated = {0x1000 * i: table(0x1000 * i, [i]) for i in range(1, 6)}
    stores = [store(0x10, i, 0x1000 * (i + 1)) for i in range(5)]
    _e, _g, notes = edges_of(stores, [], unrelated)
    assert len(notes) == 3 and notes[-1] == "2 more hierarchy notes are not listed"


def test_unknown_tables_and_cancellation():
    stores = [store(0x1000, 0, 0x12345)]
    assert edges_of(stores, [])[0] == set()
    with pytest.raises(AnalysisCancelled):
        infer(TABLES, [store(0x1000, 0, 0x100)], [], should_cancel=lambda: True)
    with pytest.raises(AnalysisCancelled):
        infer(TABLES, [], [call(0x1000, 0, 0x2000)], should_cancel=lambda: True)


def test_secondary_and_call_offsets_from_the_binary_are_bounded():
    from vtable_hunter.core.model import MAX_VPTR_OFFSET

    second = table(0x600, [0x11, 0x12])
    tables = {**TABLES, 0x600: second, 0x650: table(0x650, [0x15])}
    for bad in (0x7FFFFFFFFFFF0000, MAX_VPTR_OFFSET + 8, 3, 12):
        stores = [store(0x1000, 0, 0x200), store(0x1000, 1, 0x600, offset=bad), store(0x1100, 0, 0x650)]
        calls = [call(0x1000, 2, 0x1100, offset=bad), call(0x1000, 3, 0x1100, offset=-8)]
        edges, groups, _n = edges_of(stores, calls, tables)
        assert groups == {} and edges == set(), hex(bad)
    stores = [store(0x1000, 0, 0x200), store(0x1000, 1, 0x600, offset=MAX_VPTR_OFFSET)]
    assert edges_of(stores, [], tables)[1] == {0x600: (0x200, MAX_VPTR_OFFSET)}
    # 4-byte pointers: an offset of 12 is aligned (taken from the tables, or given)
    small = {a: Table(a, a + 4 * len(t.slots), t.slots) for a, t in tables.items()}
    stores = [store(0x1000, 0, 0x200), store(0x1000, 1, 0x600, offset=12)]
    assert infer(small, stores, [])[1] == {0x600: (0x200, 12)}
    assert infer(small, stores, [], ptrsize=8)[1] == {}
    assert hierarchy._pointer_size({}) == 8 and hierarchy._pointer_size({1: Table(1, 1, ())}) == 8
    assert hierarchy._pointer_size({1: Table(0, 6, (A.slots[0],))}) == 8


def test_crowded_locations_are_left_unresolved():
    many = {0x10000 + 0x100 * i: table(0x10000 + 0x100 * i, [0x1000 + i]) for i in range(hierarchy.MAX_OVERWRITES + 2)}
    addresses = sorted(many)
    crowded = [store(0x1000, i, a) for i, a in enumerate(addresses)]
    crowded += [store(0x2000, i, a, base=1) for i, a in enumerate(addresses)]
    fine = [store(0x3000, 0, addresses[0]), store(0x3000, 1, addresses[1])]
    calls = [call(0x4000, 0, 0x1000), call(0x4000, 0, 0x3000)]
    edges, _g, notes = edges_of(crowded + fine + [store(0x4000, 1, addresses[2])], calls, many)
    assert sum("left unresolved" in note for note in notes) == 1
    assert any("1 more locations hold more than" in note for note in notes)
    assert not [e for e in edges if e[3] == CALL_EVIDENCE and e[1] in addresses[3:]]


def test_each_pair_of_tables_is_oriented_once(monkeypatch):
    counted = []
    original = hierarchy.orient

    def counting(first, second):
        counted.append((first.address, second.address))
        return original(first, second)

    monkeypatch.setattr(hierarchy, "orient", counting)
    stores = []
    for function in range(50):
        for order in range(20):  # A and B alternate twenty times in fifty functions
            stores.append(store(0x10000 + 0x10 * function, order, 0x100 if order % 2 else 0x200))
    edges, _g, _n = edges_of(stores, [])
    assert len(counted) == 1 and (0x200, 0x100, 0, "vptr overwrite (shared slots, longer table)", 2, 50) in edges


def test_cancellation_reaches_every_phase():
    stores = [store(0x10000 + 0x10 * i, o, 0x100 if o % 2 else 0x200) for i in range(3000) for o in range(2)]
    for limit in (1, 2, 3, 4, 5, 6, 7):
        polls = []

        def cancel():
            polls.append(1)
            return len(polls) >= limit

        with pytest.raises(AnalysisCancelled):
            infer(TABLES, stores, [call(0x10000, 5, 0x10010)], should_cancel=cancel)
    many = {0x10000 + 0x100 * i: table(0x10000 + 0x100 * i, [0x1000 + i, 0x2000 + i]) for i in range(40)}
    chain = [store(0x5000, i, a) for i, a in enumerate(sorted(many))]
    polls = []

    def late():
        polls.append(1)
        return len(polls) > 2

    with pytest.raises(AnalysisCancelled):
        infer(many, chain, [], should_cancel=late)
