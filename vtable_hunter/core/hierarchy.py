"""Class relations without RTTI, from the vptr stores and calls found in constructors and destructors.

* **Own tables**: a function's own table at a location ``(function, base,
  offset)`` is the most derived of the tables it stores there.  One table is
  its own; several (an inlined base constructor or destructor) are oriented
  pair by pair from their slots (see *Overwrites*), and a location whose
  order cannot be settled has none.
* **Calls** (strength 3): F calls G with ``b + o`` as ``this``.  A constructor
  sets its vptr after the base constructor returns and a destructor resets it
  before calling the base destructor, so when F stores at ``[b + o]`` only
  after the call, the own tables Tf and Tg are the last stores of F there and
  of G at ``[this + 0]``; only before the call, the first stores; otherwise the
  slot-oriented own tables.  The class of Tf derives from the class of Tg at
  offset ``o``, whether F and G are constructors or destructors, also when
  they inline their bases.
* **Overwrites** (strength 2): two different tables stored one after the
  other at ``[b + 0]`` in one function.  The order says nothing (constructors
  and destructors run in opposite directions), so the pair is oriented only
  by the slots: a pure-virtual slot where the other table has a function
  marks the base; shared slots at the same indices plus a strictly longer
  table mark the derived class.  Pairs without such evidence are reported as
  related, direction unknown.
* **Secondary vptrs**: own tables T0 at ``[b + 0]`` and To at ``[b + o]`` in
  one function make To a secondary table of T0's class, unless To is stored
  at offset 0 anywhere (a base or a member object) or, for Itanium, its
  header's offset-to-top is not ``-o``.

Offsets come from the binary, so only pointer-aligned offsets from 0 to
``MAX_VPTR_OFFSET`` count (for secondary vptrs and for calls).  A location
with more than ``MAX_OVERWRITES`` different tables stored in a row has no
own table (a note says so), and the slot orientation of a pair of tables is
computed once.

Edges are consolidated per ``(derived table, offset)`` by strength, then by
the number of constructors that support them (a destructor that inlines its
base's destructor often lost its own vptr store as a dead store, so it names
the base's base), then by support, and added strongest first unless they would close a cycle (checked
with an iterative, bounded walk), so the result is always acyclic.  All the walks of one inference read
at most ``MAX_CYCLE_WORK`` base entries together; after that only an edge whose derived class is no
accepted edge's base (which cannot close a cycle) is added, and a note counts the edges dropped.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from .errors import AnalysisCancelled
from .model import CODE, EXTERN, FUNC, PURE, CtorCall, Edge, Table, VptrStore, vptr_offset_ok

__all__ = ["CALL_EVIDENCE", "MAX_DEPTH", "MAX_OVERWRITES", "infer", "orient"]

CALL_EVIDENCE = "constructor/destructor call"
#: Longest base chain followed (cycle checks and owner walks).
MAX_DEPTH = 64
#: Most classes visited by one cycle check.
MAX_VISITED = 4096
#: Most base entries one cycle check reads (however the parents mapping is shaped).
MAX_SCANNED = 16 * MAX_VISITED
#: Most base entries all cycle checks of one inference read together (a dense, hostile hierarchy cannot make
#: every edge's check a long one); past it only edges that provably close no cycle are accepted.
MAX_CYCLE_WORK = 1 << 25
#: Base entries read by cycle checks between two cancellation checks.
_WORK_POLL = 1 << 16
#: Most notes kept (the rest are counted).
MAX_NOTES = 200
#: Most different tables one location may hold in a row before it is left unresolved.
MAX_OVERWRITES = 64
#: Items processed between two cancellation checks.
_POLL = 1024

Location = Tuple[int, int, int]
Cancel = Optional[Callable[[], bool]]


def _poll(should_cancel: Cancel, count: int) -> None:
    if should_cancel is not None and not count % _POLL and should_cancel():
        raise AnalysisCancelled("cancelled")


def orient(first: Table, second: Table) -> Optional[Tuple[int, int, str]]:
    """``(derived, base, reason)`` for two related tables, from their slots alone (``None``: unknown)."""
    a, b = first.slots, second.slots
    shared_length = min(len(a), len(b))
    real = (FUNC, CODE, EXTERN)
    a_abstract = any(a[i].kind == PURE and b[i].kind in real for i in range(shared_length))
    b_abstract = any(b[i].kind == PURE and a[i].kind in real for i in range(shared_length))
    if a_abstract != b_abstract:
        return (second.address, first.address, "pure-virtual slot") if a_abstract else \
            (first.address, second.address, "pure-virtual slot")
    if a_abstract and b_abstract:
        return None
    shared = sum(1 for i in range(shared_length) if a[i].kind != PURE and a[i].target and a[i].target == b[i].target)
    if shared and len(a) != len(b):
        return (second.address, first.address, "shared slots, longer table") if len(b) > len(a) else \
            (first.address, second.address, "shared slots, longer table")
    return None


class _Notes:
    def __init__(self) -> None:
        self.items: List[str] = []
        self.dropped = 0

    def add(self, text: str) -> None:
        if len(self.items) < MAX_NOTES:
            self.items.append(text)
        else:
            self.dropped += 1

    def result(self) -> List[str]:
        if self.dropped:
            return self.items + [f"{self.dropped} more hierarchy notes are not listed"]
        return list(self.items)


def _walk(parents: Mapping[int, Iterable[int]], start: int, goal: int) -> Tuple[Optional[bool], int]:
    """:func:`_reaches`, and the number of base entries the walk read."""
    frontier = [start]
    visited = {start}
    scanned = 0
    for _depth in range(MAX_DEPTH):
        following = []
        for node in frontier:
            for parent in parents.get(node, ()):
                scanned += 1
                if scanned > MAX_SCANNED:
                    return None, scanned
                if parent == goal:
                    return True, scanned
                if parent not in visited:
                    visited.add(parent)
                    following.append(parent)
                    if len(visited) > MAX_VISITED:
                        return None, scanned
        if not following:
            return False, scanned
        frontier = following
    return None, scanned


def _reaches(parents: Mapping[int, Iterable[int]], start: int, goal: int) -> Optional[bool]:
    """Whether ``goal`` is reachable from ``start`` over ``parents`` (``None``: the bounded walk gave up).

    The walk visits at most ``MAX_VISITED`` classes and reads at most
    ``MAX_SCANNED`` base entries, so repeated entries cannot make it long.
    """
    return _walk(parents, start, goal)[0]


def _own_tables(sequences: Mapping[Location, List[Tuple[int, int]]], tables: Mapping[int, Table],
                notes: _Notes, should_cancel: Cancel = None
                ) -> Tuple[Dict[Location, int], List[Tuple[int, int, int, int, str]]]:
    """Each location's own table, and the oriented overwrite pairs ``(function, offset, derived, base, reason)``."""
    own: Dict[Location, int] = {}
    pairs: List[Tuple[int, int, int, int, str]] = []
    related: Set[Tuple[int, int]] = set()
    oriented_pairs: Dict[Tuple[int, int], Optional[Tuple[int, int, str]]] = {}
    crowded = 0
    for count, key in enumerate(sorted(sequences)):
        _poll(should_cancel, count)
        distinct: List[int] = []
        for _order, table in sorted(sequences[key]):
            if not distinct or distinct[-1] != table:
                distinct.append(table)
                if len(distinct) > MAX_OVERWRITES:
                    break
        if len(distinct) > MAX_OVERWRITES:
            crowded += 1
            if crowded == 1:
                notes.add(f"more than {MAX_OVERWRITES} different tables are stored in a row at +{key[2]:#x} in the "
                          f"function at {key[0]:#x}; such locations are left unresolved")
            continue
        if len(set(distinct)) == 1:
            own[key] = distinct[0]
            continue
        bases: Set[int] = set()
        unresolved = False
        for first, second in zip(distinct, distinct[1:]):
            pair = (min(first, second), max(first, second))
            if pair not in oriented_pairs:  # orient() is symmetric, so one answer per pair
                if should_cancel is not None and not len(oriented_pairs) % 32 and should_cancel():
                    raise AnalysisCancelled("cancelled")  # each orientation reads up to 3 x 4096 slots
                oriented_pairs[pair] = orient(tables[first], tables[second])
            oriented = oriented_pairs[pair]
            if oriented is None:
                unresolved = True
                related.add((min(first, second), max(first, second)))
                continue
            derived, base, reason = oriented
            bases.add(base)
            pairs.append((key[0], key[2], derived, base, reason))
        candidates = sorted(set(distinct) - bases)
        if len(candidates) == 1 and not unresolved:
            own[key] = candidates[0]
    if crowded > 1:
        notes.add(f"{crowded - 1} more locations hold more than {MAX_OVERWRITES} different tables in a row")
    for count, (first, second) in enumerate(sorted(related)):
        _poll(should_cancel, count)
        notes.add(f"tables {first:#x} and {second:#x} are related (one overwrites the other), direction unknown")
    return own, pairs


def _pointer_size(tables: Mapping[int, Table]) -> int:
    for table in tables.values():
        if table.slots:
            size = (table.end - table.address) // len(table.slots)
            return size if size in (4, 8) else 8
    return 8


def infer(tables: Mapping[int, Table], stores: Iterable[VptrStore], calls: Iterable[CtorCall], *,
          max_edges: int = 1 << 20, should_cancel: Optional[Callable[[], bool]] = None,
          ptrsize: Optional[int] = None) -> Tuple[List[Edge], Dict[int, Tuple[int, int]], List[str]]:
    """``(edges, secondary tables -> (primary table, offset), notes)``; see the module documentation.

    ``ptrsize`` is the pointer size of the binary (taken from the tables' slots when not given).
    ``should_cancel`` is polled in every phase, and by base entries read while checking for cycles.
    """
    notes = _Notes()
    size = ptrsize if ptrsize in (4, 8) else _pointer_size(tables)
    sequences: Dict[Location, List[Tuple[int, int]]] = {}
    param_of: Dict[Tuple[int, int], int] = {}
    stored_at_zero: Set[int] = set()
    for count, store in enumerate(stores):
        if should_cancel is not None and not count % 4096 and should_cancel():
            raise AnalysisCancelled("cancelled")
        if store.table not in tables:
            continue
        sequences.setdefault((store.function, store.base, store.offset), []).append((store.order, store.table))
        param_of[(store.function, store.base)] = store.base_param
        if store.offset == 0:
            stored_at_zero.add(store.table)
    own, pairs = _own_tables(sequences, tables, notes, should_cancel)

    param0: Dict[int, Location] = {}
    for (function, base, offset) in sorted(sequences):
        if offset == 0 and param_of.get((function, base)) == 0:
            param0.setdefault(function, (function, base, offset))
    ordered = {key: sorted(value) for key, value in sequences.items()}

    def own_at(key: Location, pick: str) -> Optional[int]:
        """``pick`` ``last``/``first``: the store order decides (constructor or destructor); else the slots."""
        if pick == "last":
            return ordered[key][-1][1]
        if pick == "first":
            return ordered[key][0][1]
        return own.get(key)

    support: Dict[Tuple[int, int, int, str, int], Set[int]] = {}
    from_constructors: Dict[Tuple[int, int, int, str, int], Set[int]] = {}
    refused = [0]  # pieces of evidence for a new candidate edge dropped after max_edges

    def add(derived: int, base: int, offset: int, evidence: str, strength: int, function: int,
            constructor: bool = False) -> None:
        key = (derived, base, offset, evidence, strength)
        if key not in support and len(support) >= max_edges:
            refused[0] += 1
            return
        support.setdefault(key, set()).add(function)
        if constructor:
            from_constructors.setdefault(key, set()).add(function)

    for count, call in enumerate(calls):
        if should_cancel is not None and not count % 4096 and should_cancel():
            raise AnalysisCancelled("cancelled")
        if call.callee == call.function or not vptr_offset_ok(call.offset, size):
            continue
        callee_key = param0.get(call.callee)
        caller_key = (call.function, call.base, call.offset)
        if callee_key is None or caller_key not in ordered:
            continue
        # A constructor sets its vptr after the base constructor returns; a destructor resets it before calling
        # the base destructor.  So stores after the call mean "constructor": the last store of both functions
        # is their own table; stores before it mean "destructor": the first store is.
        before = any(order < call.order for order, _t in ordered[caller_key])
        after = any(order > call.order for order, _t in ordered[caller_key])
        pick = "last" if after and not before else "first" if before and not after else ""
        derived_table = own_at(caller_key, pick)
        base_table = own_at(callee_key, pick)
        if base_table is None or derived_table is None or derived_table == base_table:
            continue
        add(derived_table, base_table, call.offset, CALL_EVIDENCE, 3, call.function, pick == "last")

    for count, (function, offset, derived, base, reason) in enumerate(pairs):
        _poll(should_cancel, count)
        if offset == 0:
            add(derived, base, 0, f"vptr overwrite ({reason})", 2, function)
    if refused[0]:
        notes.add(f"stopped collecting hierarchy evidence after {max_edges} candidate edges; at least "
                  f"{refused[0]} more pieces of evidence were dropped")

    # secondary vptrs
    by_object: Dict[Tuple[int, int], Dict[int, int]] = {}
    for (function, base, offset), table in own.items():
        by_object.setdefault((function, base), {})[offset] = table
    claims: Dict[int, Dict[Tuple[int, int], Set[int]]] = {}
    for count, ((function, _base), offsets) in enumerate(sorted(by_object.items())):
        _poll(should_cancel, count)
        primary = offsets.get(0)
        if primary is None:
            continue
        for offset, table in sorted(offsets.items()):
            if offset <= 0 or not vptr_offset_ok(offset, size) or table == primary or table in stored_at_zero:
                continue
            header = tables[table].header
            if header is not None and header.offset_to_top != -offset:
                continue
            claims.setdefault(table, {}).setdefault((primary, offset), set()).add(function)
    groups: Dict[int, Tuple[int, int]] = {}
    for table, options in sorted(claims.items()):
        ranked = sorted(options.items(), key=lambda item: (-len(item[1]), item[0]))
        groups[table] = ranked[0][0]
        if len(ranked) > 1:
            notes.add(f"table {table:#x} is stored beside several primary tables; "
                      f"{ranked[0][0][0]:#x} (+{ranked[0][0][1]:#x}) was chosen")

    # consolidate per (derived, offset)
    candidates: Dict[Tuple[int, int], List[Edge]] = {}
    for count, ((derived, base, offset, evidence, strength), functions) in enumerate(support.items()):
        _poll(should_cancel, count)
        candidates.setdefault((derived, offset), []).append(
            Edge(derived, base, offset, evidence, strength, len(functions)))

    def constructors(edge: Edge) -> int:
        return len(from_constructors.get((edge.derived, edge.base, edge.offset, edge.evidence, edge.strength), ()))

    chosen: List[Edge] = []
    for count, key in enumerate(sorted(candidates)):
        _poll(should_cancel, count)
        # constructors first: a destructor that inlines its base's destructor often lost its own vptr store
        # (a dead store), so it names the base's base
        ranked_edges = sorted(candidates[key], key=lambda e: (-e.strength, -constructors(e), -e.support, e.base,
                                                              e.evidence))
        best = ranked_edges[0]
        chosen.append(best)
        others = sorted({e.base for e in ranked_edges if e.base != best.base})
        if others:
            notes.add(f"table {key[0]:#x} at +{key[1]:#x}: base {best.base:#x} ({best.evidence}) chosen over "
                      + ", ".join(f"{other:#x}" for other in others[:4]))

    # each class's bases once, in the order they were accepted (an edge per offset to one base is one base)
    parents: Dict[int, Dict[int, None]] = {}
    bases: Set[int] = set()  # the classes some accepted edge has as its base (only those can close a cycle)
    accepted: List[Edge] = []
    spent = 0  # base entries read by the cycle checks so far
    since = 0  # ... since the last cancellation check
    unchecked = 0
    for count, edge in enumerate(sorted(chosen, key=lambda e: (-e.strength, -e.support, e.derived, e.offset,
                                                                e.base))):
        _poll(should_cancel, count)
        if edge.derived == edge.base:
            continue
        if spent >= MAX_CYCLE_WORK:
            if edge.derived in bases:  # a walk would be needed, and the budget is spent: dropped
                unchecked += 1
                continue
            cycle: Optional[bool] = False  # no accepted edge leads to the derived class: no cycle can close
        else:
            cycle, scanned = _walk(parents, edge.base, edge.derived)
            spent += scanned
            since += scanned
            if since >= _WORK_POLL:
                since = 0
                if should_cancel is not None and should_cancel():
                    raise AnalysisCancelled("cancelled")
        if cycle is None:
            notes.add(f"the base chain above {edge.base:#x} is too deep or too wide; the edge from "
                      f"{edge.derived:#x} was dropped")
            continue
        if cycle:
            notes.add(f"dropped the edge {edge.derived:#x} -> {edge.base:#x} ({edge.evidence}): it closes a cycle")
            continue
        parents.setdefault(edge.derived, {})[edge.base] = None
        bases.add(edge.base)
        accepted.append(edge)
    if unchecked:
        notes.add(f"stopped checking the hierarchy for cycles after reading {spent} base entries; {unchecked} edges "
                  "that would need a check were dropped")
    accepted.sort(key=lambda e: (e.derived, e.offset, e.base))
    return accepted, groups, notes.result()
