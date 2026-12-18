"""core.model: validation, immutability and the small helpers of the records."""

from __future__ import annotations

import dataclasses

import pytest

from vtable_hunter.core.model import (APPLY, BELOW, CODE, CONST, FILL, FUNC, ITANIUM, MSVC, Anchor, ClassPlan,
                                      ExistingType, HuntOptions, HuntResult, RefInfo, ScanRange, Slot, Symbol,
                                      TablePlan)


def _plan(address: int, status: str) -> TablePlan:
    return TablePlan(address, address + 8, (Slot(address, 0x1000, FUNC, 0x1000),), status, 70, (), ("A",),
                     ("A", "VTable"), ("A",), ("vfunc_0",), address)


def test_records_are_frozen():
    slot = Slot(0x10, 0x1000, FUNC, 0x1000)
    with pytest.raises(dataclasses.FrozenInstanceError):
        slot.value = 1  # type: ignore[misc]
    assert hash(slot) == hash(Slot(0x10, 0x1000, FUNC, 0x1000))


def test_validation_errors():
    with pytest.raises(ValueError):
        Slot(0, 0, "bogus")
    with pytest.raises(TypeError):
        Symbol("0x10", "name")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Symbol(0x10, b"name")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Symbol(0x10, "name", "", "weird")
    with pytest.raises(ValueError):
        ScanRange(0x20, 0x10)
    with pytest.raises(ValueError):
        ScanRange(0x10, 0x20, ".x", "bss")
    with pytest.raises(TypeError):
        ScanRange(True, 0x20)
    with pytest.raises(TypeError):
        Anchor(0x10, "s", ["A"], MSVC)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Anchor(0x10, "s", ("A",), MSVC, (1,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ExistingType(0x10, "strange")
    with pytest.raises(TypeError):
        ExistingType(0x10, "none", ("A", 1))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ExistingType(0x10, "ours", ("A", "VTable"), 1, ["A"])  # type: ignore[arg-type]
    assert ExistingType(0x10, "ours", ("A", "VTable"), 1).recorded == ()


def test_hunt_options_validation():
    assert HuntOptions().abi == ITANIUM and HuntOptions(MSVC, 0, 1, 1).min_confidence == 0
    for bad in (dict(abi="gcc"), dict(min_confidence=101), dict(min_confidence=-1), dict(min_slots=0),
                dict(max_tables=0), dict(max_slots_per_table=0)):
        with pytest.raises(ValueError):
            HuntOptions(**bad)
    with pytest.raises(TypeError):
        HuntOptions(min_confidence=True)
    with pytest.raises(TypeError):
        HuntOptions(explicit_start="0x10")  # type: ignore[arg-type]


def test_helpers():
    anchor = Anchor(0x1000, "_ZTV1A", ("A",), ITANIUM, (), 16)
    assert anchor.table_address == 0x1010
    assert RefInfo(((1, 2),)).referenced and RefInfo((), (3,)).referenced and not RefInfo((), (), (4,)).referenced
    result = HuntResult((_plan(0x10, APPLY), _plan(0x20, BELOW), _plan(0x30, FILL)),
                        (ClassPlan(("A",), 0x10, ((0, 0x10, ("A", "VTable")),), 8),))
    assert result.table_at(0x20).status == BELOW and result.table_at(0x40) is None
    assert [p.address for p in result.writing] == [0x10, 0x30]
    assert _plan(0x10, APPLY).writes and not _plan(0x10, BELOW).writes
    assert ScanRange(0, 8, ".rdata", CONST).kind == CONST and Slot(0, 1, CODE, 1).kind == CODE


def test_packed_slots_read_like_a_tuple_of_slots():
    from array import array

    from vtable_hunter.core.model import EXTERN, PURE, PackedSlots

    packed = PackedSlots(0x100, 4, array("Q", [0x1000, 0x1001, 0x2000, 0x3000]), bytes([0, 3 | 4, 1, 2]))
    expected = (Slot(0x100, 0x1000, FUNC, 0x1000), Slot(0x104, 0x1001, CODE, 0x1000), Slot(0x108, 0x2000, EXTERN, 0x2000),
                Slot(0x10C, 0x3000, PURE, 0x3000))
    assert len(packed) == 4 and tuple(packed) == expected and list(packed) == list(expected)
    assert packed[0] == expected[0] and packed[-1] == expected[-1] and packed[1:3] == expected[1:3]
    assert packed[::2] == expected[::2] and packed == expected and expected == packed and packed == list(expected)
    assert packed != expected[:3] and packed != "slots" and hash(packed) == hash(expected)
    assert "4 slots at 0x100" in repr(packed)
    for bad in (4, -5):
        with pytest.raises(IndexError):
            packed[bad]  # noqa: B018
    with pytest.raises(ValueError):
        PackedSlots(0, 8, array("Q", [1]), b"")
