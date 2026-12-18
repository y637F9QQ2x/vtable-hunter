"""core.score: every weight, the strongest store, the single-slot cap and the clamp."""

from __future__ import annotations

import pytest

from vtable_hunter.core.model import (CODE, CONST, DATA, FUNC, ITANIUM, PURE, RAW, RELRO, STATE_EMPTY, STATE_NONE,
                                      Anchor, ExistingType, ItaniumHeader, RefInfo, Slot, Table, VptrStore)
from vtable_hunter.core.score import SINGLE_SLOT_CAP, WEIGHTS, _weight, score


def make(kinds=(FUNC, FUNC), **kwargs) -> Table:
    slots = tuple(Slot(0x100 + 8 * i, 0x1000 + i, kind, 0x1000 + i) for i, kind in enumerate(kinds))
    return Table(0x100, 0x100 + 8 * len(slots), slots, **kwargs)


def test_store_kinds_count_once_the_strongest():
    table = make(kind=RAW)
    param = VptrStore(0x2000, 0x2004, 0, 0, 0, 0, 0x100)
    secondary = VptrStore(0x3000, 0x3004, 1, 1000, -1, 16, 0x100)
    other = VptrStore(0x4000, 0x4004, 0, 1000, -1, 8, 0x100)
    assert score(table, [param, other], frozenset())[0] == 45 + 20
    assert score(table, [secondary], frozenset(), primary_objects={(0x3000, 1000)})[0] == 35 + 20
    assert score(table, [secondary], frozenset())[0] == 15 + 20
    confidence, evidence = score(table, [param, VptrStore(0x2100, 0x2104, 0, 0, 0, 0, 0x100)], frozenset())
    assert "in 2 functions" in evidence[0] and confidence == 65


def test_store_evidence_counts_the_functions_of_its_own_kind():
    table = make(kind=RAW)
    param = VptrStore(0x2000, 0x2004, 0, 0, 0, 0, 0x100)
    others = [VptrStore(0x3000, 0x3004, 1, 1000, -1, 0x40, 0x100), VptrStore(0x4000, 0x4004, 1, 1001, -1, 0x40, 0x100)]
    confidence, evidence = score(table, [param] + others, frozenset())
    assert confidence == 45 + 20
    assert evidence[0] == "vptr store at offset 0 of a parameter in 1 function (+45)"
    _c, evidence = score(table, others, frozenset())
    assert evidence[0] == "stored by code in 2 functions (+15)"
    local = VptrStore(0x5000, 0x5004, 0, 1002, -1, 0, 0x100, "local")
    _c, evidence = score(table, [local, others[0], VptrStore(0x5000, 0x5008, 2, 1002, -1, 0, 0x100, "local")],
                         frozenset())
    assert evidence[0] == "vptr store at offset 0 of a local or new object in 1 function (+40)"


def test_reference_and_placement_weights():
    refs = RefInfo(((0x10, 0x20), (0x30, 0x40)), (0x500,), (0x500,))
    confidence, evidence = score(make(refs=refs, kind=CONST), [], frozenset())
    assert confidence == 10 + 10 + 10 + 20 and "2 code references (+10)" in evidence
    assert score(make(kind=RELRO), [], frozenset())[0] == 30
    assert score(make(kind=DATA), [], frozenset())[0] == 5
    single_ref = score(make(refs=RefInfo(((0x10, 0x20),)), kind=RAW), [], frozenset())[1]
    assert "1 code reference (+10)" in single_ref
    with_store = score(make(refs=refs, kind=RAW), [VptrStore(1, 2, 0, 0, 0, 0, 0x100)], frozenset())
    assert with_store[0] == 45 + 10 + 20  # code references count only without a store


def test_anchor_header_and_slot_weights():
    anchor = Anchor(0x100, "??_7A@@6B@", ("A",), "msvc")
    assert score(make(anchor=anchor, kind=RAW), [], frozenset())[0] == 45 + 20
    named = ExistingType(0x100, STATE_EMPTY, ("A", "VTable"))
    confidence, evidence = score(make(kind=RAW), [], frozenset(), named)
    assert confidence == 65 and "typed as A::VTable (+45)" in evidence
    assert score(make(kind=RAW), [], frozenset(), ExistingType(0x100, STATE_NONE))[0] == 20
    assert score(make(header=ItaniumHeader(0xF0, 0, 0), kind=RAW), [], frozenset())[0] == 5 + 20
    assert score(make(header=ItaniumHeader(0xF0, -16, 0), kind=RAW), [], frozenset())[0] == 15 + 20
    assert score(make(header=ItaniumHeader(0xF0, 0, 0x9000), kind=RAW), [], frozenset())[0] == 15 + 20
    assert score(make((FUNC, CODE, CODE), kind=RAW), [], frozenset())[0] == 0  # 7 - 10, clamped
    assert score(make((FUNC, CODE, CODE), kind=RAW), [VptrStore(1, 2, 0, 0, 0, 0, 0x100)], frozenset())[0] == 42
    assert score(make((CODE,) * 6, kind=RAW), [VptrStore(1, 2, 0, 0, 0, 0, 0x100)], frozenset())[0] == 45 - 20
    assert score(make((FUNC, PURE), kind=RAW), [], frozenset())[0] == 25
    assert score(make(kind=RAW), [], frozenset({0x100}))[0] == 25
    _c, evidence = score(make(kind=RAW, locator=0x7000), [], frozenset())
    assert "possible RTTI locator at 0x7000" in evidence[-1]


def test_single_slot_cap_and_clamp():
    lone = make((FUNC,), kind=CONST, refs=RefInfo(((1, 2),), (3,), (3,)), header=ItaniumHeader(0xF0, -8, 0))
    confidence, evidence = score(lone, [], frozenset({0x100}))
    assert confidence == SINGLE_SLOT_CAP and "capped" in evidence[-1]
    anchored = make((FUNC,), kind=CONST, anchor=Anchor(0x100, "x", ("X",), ITANIUM))
    assert score(anchored, [], frozenset())[0] == 75
    everything = make((FUNC, PURE), kind=CONST, refs=RefInfo((), (5,), (5,)), anchor=anchored.anchor,
                      header=ItaniumHeader(0xF0, -8, 0))
    assert score(everything, [VptrStore(1, 2, 0, 0, 0, 0, 0x100)], frozenset({0x100}))[0] == 100
    assert score(make((), kind=DATA), [], frozenset())[0] == 0


def test_weights_are_documented_and_unique():
    names = [name for name, _value in WEIGHTS]
    assert len(names) == len(set(names))
    with pytest.raises(ValueError):
        _weight("nonsense")


def test_inlined_constructors_of_locals_and_new_objects():
    table = make(kind=RAW)
    local = VptrStore(0x2000, 0x2004, 0, 1000, -1, 0, 0x100, "local")
    new = VptrStore(0x3000, 0x3004, 0, 1001, -1, 0, 0x100, "new")
    global_object = VptrStore(0x4000, 0x4004, 0, 1002, -1, 0, 0x100, "global")
    confidence, evidence = score(table, [local], frozenset())
    assert confidence == 40 + 20 and "local or new object" in evidence[0]
    assert score(table, [new, global_object], frozenset())[0] == 40 + 20
    assert score(table, [global_object], frozenset())[0] == 15 + 20
    assert score(table, [local, VptrStore(1, 2, 0, 0, 0, 0, 0x100)], frozenset())[0] == 45 + 20


def test_secondary_stores_need_a_plausible_offset():
    table = make(kind=RAW)
    primary = {(0x3000, 1000)}
    for offset, expected in ((16, 35), (12, 15), (1 << 40, 15)):
        store = VptrStore(0x3000, 0x3004, 1, 1000, -1, offset, 0x100)
        assert score(table, [store], frozenset(), primary_objects=primary)[0] == expected + 20, offset
    store = VptrStore(0x3000, 0x3004, 1, 1000, -1, 12, 0x100)
    assert score(table, [store], frozenset(), primary_objects=primary, ptrsize=4)[0] == 35 + 20
