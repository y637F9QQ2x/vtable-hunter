"""Confidence of a candidate table: documented additive weights, clamped to 0 to 100.

=====================================================  ======
Evidence                                               Weight
=====================================================  ======
vptr store at offset 0 of a parameter (constructor)     +45
vptr store at offset 0 of a local or new object         +40
vptr store beside a primary vptr store (secondary)      +35
any other store of the table's address                  +15
code references but no store                            +10
a reference through a GOT entry                         +10
a virtual table symbol (or a ``*::VTable`` reference)    +45
an Itanium header with a non-zero offset or typeinfo     +15
an Itanium header of two zero words                      +5
in a read-only (or RELRO) data section                  +10
in writable data                                        -15
fraction of slots that are known functions              x20
each slot of undiscovered code                    -5 (to -20)
a pure-virtual slot                                      +5
part of a hierarchy edge                                 +5
=====================================================  ======

Only the strongest kind of store counts.  A local or new object is a
local variable of the function or the result of a call (an allocation)
whose vptr is set by an inlined constructor; a secondary store needs a
pointer-aligned offset of at most ``MAX_VPTR_OFFSET``.  A one-slot table
with neither a store nor a symbol is capped at 30.
"""

from __future__ import annotations

from typing import AbstractSet, Iterable, Optional, Tuple

from .model import (BASE_LOCAL, BASE_NEW, CODE, CONST, DATA, KNOWN_KINDS, PURE, RELRO, STATE_EMPTY, ExistingType,
                    Table, VptrStore, vptr_offset_ok)

__all__ = ["SINGLE_SLOT_CAP", "WEIGHTS", "score"]

WEIGHTS = (
    ("param_store", 45), ("object_store", 40), ("secondary_store", 35), ("other_store", 15), ("code_refs", 10),
    ("got_ref", 10), ("anchor", 45), ("header", 15), ("zero_header", 5), ("readonly", 10), ("writable", -15),
    ("known_functions", 20), ("code_slot", -5), ("code_slot_floor", -20), ("pure", 5), ("edge", 5),
)
SINGLE_SLOT_CAP = 30


def _weight(name: str) -> int:
    for key, value in WEIGHTS:
        if key == name:
            return value
    raise ValueError(name)


def _store_kind(store: VptrStore, size: int, primary_objects: AbstractSet[Tuple[int, int]]) -> str:
    """The weight name of one store (see the table in the module documentation)."""
    if store.offset == 0 and store.base_param >= 0:
        return "param_store"
    if store.offset == 0 and store.base_kind in (BASE_LOCAL, BASE_NEW):
        return "object_store"
    if store.offset > 0 and vptr_offset_ok(store.offset, size) and (store.function, store.base) in primary_objects:
        return "secondary_store"
    return "other_store"


def score(table: Table, stores: Iterable[VptrStore], edge_tables: AbstractSet[int],
          existing: Optional[ExistingType] = None, *,
          primary_objects: AbstractSet[Tuple[int, int]] = frozenset(), ptrsize: int = 0) -> Tuple[int, Tuple[str, ...]]:
    """``(confidence, evidence)`` of ``table``.

    ``stores`` are the stores of this table's address; ``primary_objects`` are
    the ``(function, base)`` pairs that store some table at offset 0;
    ``edge_tables`` are the tables that take part in a hierarchy edge;
    ``ptrsize`` (taken from the table when 0) is the alignment of a vptr.
    """
    total = 0
    evidence = []
    stores = list(stores)
    size = ptrsize if ptrsize in (4, 8) else (table.end - table.address) // max(1, len(table.slots)) or 8
    kinds = [_store_kind(store, size, primary_objects) for store in stores]
    store_kinds = set(kinds)
    for kind, text in (("param_store", "vptr store at offset 0 of a parameter"),
                       ("object_store", "vptr store at offset 0 of a local or new object"),
                       ("secondary_store", "vptr store beside a primary vptr"),
                       ("other_store", "stored by code")):
        if kind in store_kinds:
            # the functions with a store of this kind (the one the evidence names), not of every kind
            functions = len({s.function for s, found in zip(stores, kinds) if found == kind})
            total += _weight(kind)
            evidence.append(f"{text} in {functions} function{'s' if functions != 1 else ''} ({_weight(kind):+d})")
            break
    refs = table.refs
    if not stores and refs.code_sites:
        total += _weight("code_refs")
        evidence.append(f"{len(refs.code_sites)} code reference{'s' if len(refs.code_sites) != 1 else ''} "
                        f"({_weight('code_refs'):+d})")
    if refs.got_sources:
        total += _weight("got_ref")
        evidence.append(f"referenced through the GOT ({_weight('got_ref'):+d})")
    named = table.anchor is not None or (existing is not None and existing.state == STATE_EMPTY and
                                         bool(existing.type_name))
    if table.anchor is not None:
        total += _weight("anchor")
        evidence.append(f"symbol {table.anchor.symbol[:120]} ({_weight('anchor'):+d})")
    elif named and existing is not None:
        total += _weight("anchor")
        evidence.append(f"typed as {'::'.join(existing.type_name)[:120]} ({_weight('anchor'):+d})")
    if table.header is not None:
        # two zero words precede many things; a secondary offset or a typeinfo pointer is real evidence
        kind = "header" if table.header.offset_to_top or table.header.typeinfo else "zero_header"
        total += _weight(kind)
        evidence.append(f"Itanium header, offset-to-top {table.header.offset_to_top} ({_weight(kind):+d})")
    if table.kind in (CONST, RELRO):
        total += _weight("readonly")
        evidence.append(f"read-only data ({_weight('readonly'):+d})")
    elif table.kind == DATA:
        total += _weight("writable")
        evidence.append(f"writable data ({_weight('writable'):+d})")
    slots = table.slots
    if slots:
        known = sum(1 for slot in slots if slot.kind in KNOWN_KINDS)
        part = round(_weight("known_functions") * known / len(slots))
        total += part
        evidence.append(f"{known}/{len(slots)} slots are known functions ({part:+d})")
        undiscovered = sum(1 for slot in slots if slot.kind == CODE)
        if undiscovered:
            penalty = max(_weight("code_slot_floor"), _weight("code_slot") * undiscovered)
            total += penalty
            evidence.append(f"{undiscovered} slot{'s' if undiscovered != 1 else ''} of undiscovered code ({penalty:+d})")
        if any(slot.kind == PURE for slot in slots):
            total += _weight("pure")
            evidence.append(f"pure-virtual slot ({_weight('pure'):+d})")
    if table.address in edge_tables:
        total += _weight("edge")
        evidence.append(f"in the recovered hierarchy ({_weight('edge'):+d})")
    if table.locator:
        evidence.append(f"data pointer in front (a possible RTTI locator at {table.locator:#x})")
    if len(slots) == 1 and not stores and not named and total > SINGLE_SLOT_CAP:
        total = SINGLE_SLOT_CAP
        evidence.append(f"one slot without a store or symbol (capped at {SINGLE_SLOT_CAP})")
    return max(0, min(100, total)), tuple(evidence)
