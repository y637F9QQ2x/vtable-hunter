"""core.ilwalk: vptr stores and constructor calls in Medium Level IL shapes, caps and cancellation."""

from __future__ import annotations

import binaryninja as bn
import pytest

from vtable_hunter.core.errors import AnalysisCancelled
from vtable_hunter.core.ilwalk import (FIRST_ROOT, IL_POLL, Walker, is_stack_variable, operation, variable_key)
from vtable_hunter.core.model import BASE_GLOBAL, BASE_LOCAL, BASE_NEW, BASE_PARAM

from bnviews import add, const, const_ptr, il, load, var

Op = bn.MediumLevelILOperation
TABLE = 0x14000A000
OTHER_TABLE = 0x14000A100
CTOR = 0x140001000
FUNC = 0x140002000
GOT_SLOT = 0x14000F000
MEMORY = {GOT_SLOT: TABLE, 0x14000F008: OTHER_TABLE}


def regs(count: int, source_type: int = 1):
    owner = object()
    return [bn.Variable(owner, source_type, index, index) for index in range(count)]


def walker(params=(), **kwargs) -> Walker:
    return Walker(FUNC, params, {TABLE, OTHER_TABLE}, 8, MEMORY.get, **kwargs)


def test_stores_through_parameters_copies_and_offsets():
    this, copy, reg = regs(3)
    found, calls, truncated = walker([this]).walk([
        il(Op.MLIL_SET_VAR, FUNC, 0, dest=copy, src=var(this)),
        il(Op.MLIL_SET_VAR, FUNC + 4, 1, dest=reg, src=const_ptr(TABLE)),
        il(Op.MLIL_STORE, FUNC + 8, 2, dest=var(copy), src=var(reg)),
        il(Op.MLIL_STORE, FUNC + 12, 3, dest=add(var(copy), const(16)), src=const_ptr(OTHER_TABLE)),
        il(Op.MLIL_STORE_STRUCT, FUNC + 16, 4, dest=var(this), offset=8, src=il(Op.MLIL_ZX, src=const_ptr(TABLE))),
    ])
    assert [(s.offset, s.table, s.base_param, s.base_kind) for s in found] == [
        (0, TABLE, 0, BASE_PARAM), (16, OTHER_TABLE, 0, BASE_PARAM), (8, TABLE, 0, BASE_PARAM)]
    assert calls == [] and not truncated and found[0].site == FUNC + 8 and found[0].order == 2


def test_inlined_constructors_of_locals_and_calls_with_their_address():
    (this,) = regs(1)
    local, other_local = regs(2, source_type=bn.VariableSourceType.StackVariableSourceType)
    found, calls, _t = walker([this]).walk([
        il(Op.MLIL_CALL, FUNC, 0, output=[], dest=const_ptr(CTOR), params=[il(Op.MLIL_ADDRESS_OF, src=local)]),
        il(Op.MLIL_SET_VAR, FUNC + 4, 1, dest=local, src=const_ptr(TABLE)),
        il(Op.MLIL_SET_VAR_FIELD, FUNC + 8, 2, dest=local, offset=16, src=const_ptr(OTHER_TABLE)),
        il(Op.MLIL_CALL, FUNC + 12, 3, output=[], dest=const_ptr(CTOR),
           params=[il(Op.MLIL_ADDRESS_OF_FIELD, src=other_local, offset=8)]),
        il(Op.MLIL_SET_VAR_FIELD, FUNC + 16, 4, dest=other_local, offset=8, src=const(5)),  # not a table
    ])
    assert [(s.offset, s.table, s.base_param, s.base_kind) for s in found] == [
        (0, TABLE, -1, BASE_LOCAL), (16, OTHER_TABLE, -1, BASE_LOCAL)]
    assert found[0].base == found[1].base == calls[0].base and calls[0].offset == 0
    assert calls[1].offset == 8 and calls[1].base != calls[0].base and calls[1].base_param == -1


def test_a_local_passed_first_to_an_unrecorded_call_is_an_object():
    """``&local`` as the first argument takes the address even when the call itself is not recorded."""
    this, fp = regs(2)
    (local,) = regs(1, source_type=bn.VariableSourceType.StackVariableSourceType)
    found, calls, _t = walker([this]).walk([
        il(Op.MLIL_SET_VAR, FUNC, 0, dest=local, src=const_ptr(TABLE)),
        il(Op.MLIL_CALL, FUNC + 4, 1, output=[], dest=var(fp), params=[il(Op.MLIL_ADDRESS_OF, src=local)]),
    ])
    assert calls == [] and [(s.offset, s.table, s.base_param, s.base_kind) for s in found] == [
        (0, TABLE, -1, BASE_LOCAL)]
    # past max_calls: the third call is not recorded, but its &local argument still counts
    (other,) = regs(1, source_type=bn.VariableSourceType.StackVariableSourceType)
    found, calls, _t = walker([this], max_calls=2).walk([
        il(Op.MLIL_CALL, FUNC, 0, output=[], dest=const_ptr(CTOR), params=[var(this)]),
        il(Op.MLIL_CALL, FUNC + 4, 1, output=[], dest=const_ptr(CTOR), params=[var(this)]),
        il(Op.MLIL_SET_VAR, FUNC + 8, 2, dest=other, src=const_ptr(TABLE)),
        il(Op.MLIL_CALL, FUNC + 12, 3, output=[], dest=const_ptr(CTOR), params=[il(Op.MLIL_ADDRESS_OF, src=other)]),
    ])
    assert len(calls) == 2 and [(s.offset, s.table, s.base_param, s.base_kind) for s in found] == [
        (0, TABLE, -1, BASE_LOCAL)]
    # a field address as the first argument of an indirect call
    found, _calls, _t = walker([this]).walk([
        il(Op.MLIL_SET_VAR_FIELD, FUNC, 0, dest=other, offset=16, src=const_ptr(OTHER_TABLE)),
        il(Op.MLIL_CALL, FUNC + 4, 1, output=[], dest=var(fp),
           params=[il(Op.MLIL_ADDRESS_OF_FIELD, src=other, offset=16)]),
    ])
    assert [(s.offset, s.table, s.base_kind) for s in found] == [(16, OTHER_TABLE, BASE_LOCAL)]


def test_a_register_holding_a_table_is_no_store():
    this, reg = regs(2)
    found, _calls, _t = walker([this]).walk([il(Op.MLIL_SET_VAR, FUNC, 0, dest=reg, src=const_ptr(TABLE))])
    assert found == []


def test_call_results_are_new_objects_and_untyped_calls_count():
    this, new, alias, syscall_out, intrinsic_out = regs(5)
    found, calls, _t = walker([this]).walk([
        il(Op.MLIL_CALL_UNTYPED, FUNC, 0, output=[new], dest=const_ptr(0x140003000), params=[const(0x40)]),
        il(Op.MLIL_SET_VAR, FUNC + 4, 1, dest=alias, src=var(new)),
        il(Op.MLIL_TAILCALL_UNTYPED, FUNC + 6, 2, output=[], dest=const_ptr(CTOR), params=[var(alias)]),
        il(Op.MLIL_STORE, FUNC + 8, 3, dest=var(alias), src=const_ptr(TABLE)),
        il(Op.MLIL_SET_VAR, FUNC + 12, 4, dest=syscall_out, src=const_ptr(TABLE)),
        il(Op.MLIL_SYSCALL, FUNC + 16, 5, output=[syscall_out], params=[]),
        il(Op.MLIL_STORE, FUNC + 20, 6, dest=var(this), src=var(syscall_out)),  # unknown after the syscall
        il(Op.MLIL_SET_VAR, FUNC + 24, 7, dest=intrinsic_out, src=const_ptr(TABLE)),
        il(Op.MLIL_INTRINSIC, FUNC + 28, 8, output=[intrinsic_out], intrinsic="x", params=[]),
        il(Op.MLIL_STORE, FUNC + 32, 9, dest=var(this), src=var(intrinsic_out)),
        il(Op.MLIL_SYSCALL_UNTYPED, FUNC + 36, 10, output=[], params=[]),
    ])
    assert [(s.base_kind, s.base_param) for s in found] == [(BASE_NEW, -1)]
    # the allocator is called with a constant (a global root); the constructor with the new object
    assert [(c.callee, c.base_param) for c in calls] == [(0x140003000, -1), (CTOR, -1)]
    assert calls[1].base == found[0].base != calls[0].base


def test_constants_through_imports_extern_pointers_and_struct_loads():
    this, reg = regs(2)
    found, _calls, _t = walker([this]).walk([
        il(Op.MLIL_STORE, FUNC, 0, dest=var(this), src=il(Op.MLIL_IMPORT, constant=GOT_SLOT)),
        il(Op.MLIL_STORE, FUNC + 4, 1, dest=add(var(this), const(8)),
           src=il(Op.MLIL_LOAD_STRUCT, src=const_ptr(GOT_SLOT), offset=8)),
        il(Op.MLIL_STORE, FUNC + 8, 2, dest=add(var(this), const(16)),
           src=il(Op.MLIL_EXTERN_PTR, constant=TABLE - 0x10, offset=0x10)),
        il(Op.MLIL_SET_VAR, FUNC + 12, 3, dest=reg, src=load(const_ptr(GOT_SLOT))),
        il(Op.MLIL_STORE, FUNC + 16, 4, dest=add(var(this), const(24)), src=var(reg)),
        il(Op.MLIL_STORE, FUNC + 20, 5, dest=var(this), src=il(Op.MLIL_IMPORT, constant=0x1234)),  # not loadable
        il(Op.MLIL_STORE, FUNC + 24, 6, dest=var(this), src=il(Op.MLIL_EXTERN_PTR, constant="x", offset=0)),
        il(Op.MLIL_STORE, FUNC + 28, 7, dest=var(this), src=il(Op.MLIL_LOAD_STRUCT, src=const(1), offset="x")),
    ])
    assert [(s.offset, s.table) for s in found] == [(0, TABLE), (8, OTHER_TABLE), (16, TABLE), (24, TABLE)]


def test_pointer_roots_of_globals_fields_and_odd_shapes():
    this, reg, glob = regs(3)
    found, _calls, _t = walker([this]).walk([
        il(Op.MLIL_STORE, FUNC, 0, dest=il(Op.MLIL_VAR_FIELD, src=this, offset=0), src=const_ptr(TABLE)),
        il(Op.MLIL_STORE, FUNC + 4, 1, dest=il(Op.MLIL_VAR_FIELD, src=this, offset=4), src=const_ptr(TABLE)),
        il(Op.MLIL_SET_VAR, FUNC + 8, 2, dest=glob, src=const_ptr(0x7000)),
        il(Op.MLIL_STORE, FUNC + 12, 3, dest=var(glob), src=const_ptr(TABLE)),
        il(Op.MLIL_STORE, FUNC + 16, 4, dest=il(Op.MLIL_EXTERN_PTR, constant=0x8000, offset=0), src=const_ptr(TABLE)),
        il(Op.MLIL_STORE, FUNC + 20, 5, dest=il(Op.MLIL_ADDRESS_OF_FIELD, src=None, offset=0), src=const_ptr(TABLE)),
        il(Op.MLIL_STORE, FUNC + 24, 6, dest=il(Op.MLIL_ADDRESS_OF_FIELD, src=reg, offset="x"), src=const_ptr(TABLE)),
        il(Op.MLIL_STORE, FUNC + 28, 7, dest=il(Op.MLIL_SUB, left=var(this), right=var(reg)), src=const_ptr(TABLE)),
        il(Op.MLIL_STORE, FUNC + 32, 8, dest=il(Op.MLIL_CONST, constant="x"), src=const_ptr(TABLE)),
        il(Op.MLIL_STORE_STRUCT, FUNC + 36, 9, dest=var(this), offset="x", src=const_ptr(TABLE)),
        il(Op.MLIL_SET_VAR_FIELD, FUNC + 40, 10, dest=reg, offset=0, src=const(1)),
    ])
    assert [(s.site - FUNC, s.base_kind) for s in found] == [(0, BASE_PARAM), (12, BASE_GLOBAL), (16, BASE_GLOBAL)]


def test_caps_cancellation_and_depth():
    (this,) = regs(1)
    many = [il(Op.MLIL_STORE, FUNC, i, dest=var(this), src=const_ptr(TABLE)) for i in range(5)]
    capped = walker([this], max_stores=3)
    found, _c, truncated = capped.walk(many)
    assert len(found) == 3 and capped.clipped and not truncated
    found, _c, truncated = walker([this], max_instructions=2).walk(many)
    assert len(found) == 2 and truncated
    calls = [il(Op.MLIL_CALL, FUNC, i, output=[], dest=const_ptr(CTOR), params=[var(this)]) for i in range(4)]
    assert len(walker([this], max_calls=2).walk(calls)[1]) == 2
    polls = []

    def cancel():
        polls.append(1)
        return True

    with pytest.raises(AnalysisCancelled):
        walker([this], should_cancel=cancel).walk(il(Op.MLIL_NOP, FUNC, i) for i in range(IL_POLL + 1))
    assert len(polls) == 1
    deep = const_ptr(TABLE)
    for _ in range(40):
        deep = il(Op.MLIL_ZX, src=deep)
    assert walker([this]).walk([il(Op.MLIL_STORE, FUNC, 0, dest=var(this), src=deep)])[0] == []
    assert walker([this], max_depth=64).walk([il(Op.MLIL_STORE, FUNC, 0, dest=var(this), src=deep)])[0]


def test_calls_past_max_calls_are_counted_not_silently_dropped():
    (this,) = regs(1)
    calls = [il(Op.MLIL_CALL, FUNC, i, output=[], dest=const_ptr(CTOR), params=[var(this)]) for i in range(5)]
    exact = walker([this], max_calls=5)
    assert len(exact.walk(calls)[1]) == 5 and exact.calls_clipped == 0
    capped = walker([this], max_calls=2)
    _f, recorded, truncated = capped.walk(calls)
    assert len(recorded) == 2 and capped.calls_clipped == 3 and not truncated and not capped.clipped
    # an indirect call or one without arguments is never recorded, so it is not counted either
    other = walker([this], max_calls=0)
    other.walk([il(Op.MLIL_CALL, FUNC, 0, output=[], dest=var(this), params=[var(this)]),
                il(Op.MLIL_CALL, FUNC, 1, output=[], dest=const_ptr(CTOR), params=[])])
    assert other.calls_clipped == 0


def test_helpers():
    broken = il(Op.MLIL_STORE, FUNC, 0)
    broken.broken = True
    assert operation(broken) == "" and operation(object()) == ""
    (reg,) = regs(1)
    (stack,) = regs(1, source_type=0)
    assert variable_key(reg) == (1, 0, 0) and variable_key("plain") == "plain"
    assert is_stack_variable(stack) and not is_stack_variable(reg) and not is_stack_variable(None)
    checker = walker()
    assert checker.kind_of(0) == BASE_PARAM and checker.kind_of(FIRST_ROOT + 5) == ""
    assert checker.walk([broken, il(Op.MLIL_RET, FUNC + 4, 1)]) == ([], [], False)


def test_a_stack_slot_that_only_holds_a_table_address_is_no_object():
    (this,) = regs(1)
    pointer, passed = regs(2, source_type=0)
    found, _calls, _t = walker([this]).walk([
        il(Op.MLIL_SET_VAR, FUNC, 0, dest=pointer, src=const_ptr(TABLE)),            # const ops *p = &table;
        il(Op.MLIL_SET_VAR, FUNC + 4, 1, dest=passed, src=const_ptr(OTHER_TABLE)),
        il(Op.MLIL_CALL, FUNC + 8, 2, output=[], dest=const_ptr(CTOR),
           params=[const(1), il(Op.MLIL_ADDRESS_OF, src=passed)]),                    # use(1, &obj)
    ])
    assert [(s.table, s.base_kind) for s in found] == [(OTHER_TABLE, BASE_LOCAL)]
    capped = walker([this], max_stores=1)
    found, _calls, _t = capped.walk([
        il(Op.MLIL_STORE, FUNC, 0, dest=var(this), src=const_ptr(TABLE)),
        il(Op.MLIL_SET_VAR, FUNC + 4, 1, dest=passed, src=const_ptr(OTHER_TABLE)),
        il(Op.MLIL_SET_VAR, FUNC + 8, 2, dest=pointer, src=const_ptr(OTHER_TABLE)),
        il(Op.MLIL_CALL, FUNC + 12, 3, output=[], dest=const_ptr(CTOR), params=[il(Op.MLIL_ADDRESS_OF, src=passed)]),
    ])
    assert len(found) == 1 and capped.clipped
    flooded = walker([this], max_stores=1)
    flooded.walk([il(Op.MLIL_SET_VAR, FUNC + i, i, dest=pointer, src=const_ptr(TABLE)) for i in range(3)])
    assert flooded.clipped and len(flooded.local_stores) == 1
