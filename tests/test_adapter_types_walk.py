"""bn_adapter: slot types keep their function attributes, and the IL walk cap reads one function per table first."""

from __future__ import annotations

import binaryninja as bn

from vtable_hunter import bn_adapter as adapter
from vtable_hunter.core.hunt import UNREAD_EVIDENCE, choose_walk

from bnviews import view_from_scenario
from vtfixtures import msvc_pair


def _facts(sc):
    view = view_from_scenario(sc)
    image = adapter.image_from_view(view)
    from vtable_hunter.core.hunt import Hunter
    from vtable_hunter.core.model import HuntOptions
    hunter = Hunter(image, adapter.code_map(view, adapter.view_symbols(view)), adapter.scan_ranges(view, True),
                    [], HuntOptions(sc.abi))
    tables = hunter.tables(adapter.collect_refs(view, hunter.ref_queries()))
    return view, image, tables



def _slot_members(view, result, address):
    vtable = view.get_type_by_name(list(result.table_at(address).type_name))
    return [m.type.target for m in vtable.members]


def test_slot_types_keep_the_function_attributes():
    sc, w = msvc_pair(4)
    view = view_from_scenario(sc)
    stdcall = bn.CallingConvention("stdcall")
    view.get_function_at(w["f0"]).function_type = bn.FunctionType(
        bn.Type.int(4), [bn.FunctionParameter(bn.Type.int(4), "arg1", "ecx"),
                         bn.FunctionParameter(bn.Type.int(4), "n")], stdcall, False, stack_adjust=8, can_return=False,
        pure=True)
    result = adapter.hunt_view(view)
    adapter.apply_plan(view, result, adapter.ApplyOptions())
    first = _slot_members(view, result, w["base"])[0]
    assert first.stack_adjustment == 8 and not first.can_return.value and first.pure.value
    assert first.calling_convention is stdcall and [p.name for p in first.parameters] == ["this", "n"]
    this = first.parameters[0]
    assert str(this.type).endswith("*") and this.location == "ecx" and this.location_source == "custom"


def test_slot_types_are_rebuilt_when_the_type_cannot_be_copied(monkeypatch):
    sc, w = msvc_pair(4)
    view = view_from_scenario(sc)
    view.get_function_at(w["f0"]).function_type = bn.FunctionType(
        bn.Type.int(4), [bn.FunctionParameter(bn.Type.int(4), "arg1"), bn.FunctionParameter(bn.Type.int(4), "n")],
        None, True, stack_adjust=4)
    monkeypatch.setattr(bn.FunctionType, "mutable_copy", lambda self: 1 / 0)
    result = adapter.hunt_view(view)
    adapter.apply_plan(view, result, adapter.ApplyOptions())
    first = _slot_members(view, result, w["base"])[0]
    # rebuilt from its parts as before the copy existed: return type, parameters, convention and varargs
    assert [p.name for p in first.parameters] == ["this", "n"] and first.has_variable_arguments.value
    assert str(first.return_value) == "int32_t"
    assert any("was not copied" in t for level, t, _g in bn.LOG if level == "debug")
    assert adapter._with_parameters(object(), []) is None  # no builder at all


def test_a_first_parameter_location_that_cannot_be_kept_is_dropped(monkeypatch):
    this = bn.FunctionParameter(bn.Type.int(4), "this")
    assert adapter._this_like(this, bn.FunctionParameter(bn.Type.int(4), "a")) is this

    def refuse(*args, **kwargs):
        raise ValueError("unsupported location")

    monkeypatch.setattr(bn, "FunctionParameter", refuse)
    assert adapter._this_like(this, type("P", (), {"location": "ecx", "location_source": "custom"})()) is this
    assert any("was not kept" in t for level, t, _g in bn.LOG if level == "debug")


def test_the_walk_cap_reads_one_function_per_table_first(monkeypatch):
    sc, w = msvc_pair()
    view, image, tables = _facts(sc)
    by_table = {}
    order = adapter._functions_to_walk(view, tables, by_table=by_table)
    assert len(order) > 2 and set(by_table) == {t.address for t in tables if t.refs.code_sites}
    full, _c, _n = adapter.collect_facts(view, tables, image)
    monkeypatch.setattr(adapter, "MAX_WALK_FUNCTIONS", len(by_table))
    unread = set()
    stores, _c, notes = adapter.collect_facts(view, tables, image, unread=unread)
    assert unread == set() and "(one per table first, then by address)" in notes[0]
    assert {s.table for s in stores} == {s.table for s in full}  # every table still has a store read
    monkeypatch.setattr(adapter, "MAX_WALK_FUNCTIONS", 1)
    unread = set()
    _s, _c, notes = adapter.collect_facts(view, tables, image, unread=unread)
    read, missed = choose_walk(order, by_table, 1)
    assert unread == set(missed) == {address for address, functions in by_table.items() if not functions & set(read)}
    assert unread and any("have no referencing function read (cap 1)" in note for note in notes)
    collect_facts = adapter.collect_facts
    seen = {}

    def spy(*args, **kwargs):
        out = collect_facts(*args, **kwargs)
        seen["unread"] = set(kwargs["unread"])
        return out

    monkeypatch.setattr(adapter, "collect_facts", spy)
    result = adapter.hunt_view(view)
    assert seen["unread"] == unread
    for plan in result.tables:
        assert (plan.evidence[0] == UNREAD_EVIDENCE) == (plan.address in unread)
