"""Decide, per candidate table, what Find and Apply does, and name the classes, types, members and functions.

Never-overwrite rules are decided here from :class:`ExistingType` facts and
the ``type_state`` of each name: a table whose data already has a structure
with members, a user type or a type of an earlier run is kept; an empty or
unresolved ``*::VTable`` reference is filled under its exact name; a type
name that is taken is never reused (an address suffix is added).

Tables whose symbols name the same class (``Foo::`vftable'{for `A'}`` and
``Foo::`vftable'{for `B'}``) are one class.  When no vptr store says at
which offset such a ``{for Base}`` table sits, it is typed as
``Foo::VTable_for_Base`` and gets no member in the class structure.

Offsets come from the binary: secondary vptr offsets and base offsets are
used only when they are pointer-aligned and at most ``MAX_VPTR_OFFSET``,
so a class structure is never sized past ``MAX_VPTR_OFFSET`` plus a pointer.
"""

from __future__ import annotations

import dataclasses
from typing import AbstractSet, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .errors import AnalysisCancelled
from .hierarchy import MAX_DEPTH
from .model import (APPLY, BELOW, CODE, FILL, FUNC, KEPT_OURS, KEPT_TYPED, KEPT_USER, PURE, SHARED, STATE_EMPTY,
                    STATE_OURS, STATE_STRUCT, STATE_USER, STATUSES, TOO_SHORT, TYPE_ABSENT, TYPE_EMPTY, TYPE_OTHER,
                    TYPE_OURS, TYPE_STRUCT, WRITING_STATUSES, ClassPlan, Edge, ExistingType, FunctionName, HuntOptions,
                    HuntResult, Table, TablePlan, vptr_offset_ok)
from .names import (MAX_COMPONENT_CHARS, MAX_COMPONENTS, is_default_name, member_name, sanitize_component,
                    vtable_type_components)
from .report import comment_lines

__all__ = ["MAX_FUNCTION_NAMES", "build_plan"]

#: Most functions one run names.
MAX_FUNCTION_NAMES = 200_000
_TYPE_STATES = (TYPE_ABSENT, TYPE_EMPTY, TYPE_STRUCT, TYPE_OTHER, TYPE_OURS)
#: Items handled between two cancellation checks.
_POLL = 256
#: Units of work (slots planned, base edges scanned, owner steps) between two cancellation checks.
_WORK_POLL = 4096

TypeState = Callable[[Tuple[str, ...]], str]


def _absent(_name: Tuple[str, ...]) -> str:
    return TYPE_ABSENT


def _recorded_class(known: Optional[ExistingType]) -> Optional[Tuple[str, ...]]:
    """Class Foo for a table an earlier run typed ``Foo::VTable*`` itself, else None.

    Only that run's own unchanged type applied at the table's own address
    counts, and only when the stored state names Foo for that address: a type
    applied by the user or another analysis (a base class's ``VTable`` type on
    a derived table is common) or one inherited from a neighbouring data
    variable names no class.
    """
    if known is None or known.state != STATE_OURS or len(known.type_name) < 2 or \
            not known.type_name[-1].startswith("VTable"):
        return None
    name = known.type_name[:-1]
    return name if known.recorded == name else None


def build_plan(tables: Sequence[Table], scores: Mapping[int, Tuple[int, Tuple[str, ...]]], edges: Sequence[Edge],
               groups: Mapping[int, Tuple[int, int]], existing: Mapping[int, ExistingType],
               function_names: Mapping[int, str], options: HuntOptions, *, confirmed: AbstractSet[int] = frozenset(),
               type_state: Optional[TypeState] = None, ptrsize: int = 8, stats: Optional[Mapping[str, int]] = None,
               notes: Sequence[str] = (), max_function_names: int = MAX_FUNCTION_NAMES,
               primary_tables: AbstractSet[int] = frozenset(), should_cancel: Optional[Callable[[], bool]] = None,
               progress: Optional[Callable[[str], None]] = None) -> HuntResult:
    """The plan for ``tables`` (see the module documentation).

    ``scores``: ``(confidence, evidence)`` per table; ``groups``: secondary
    table -> ``(primary table, offset)``; ``existing``: what the view holds at
    each table (and at other anchored addresses, for the empty-type count);
    ``function_names``: the current name of each slot target that has one;
    ``confirmed``: tables with a vptr store or a symbol (exempt from the
    minimum slot count); ``type_state``: what a named type is in the view;
    ``primary_tables``: tables stored at offset 0 of an object (their vptr
    offset is known).  ``should_cancel`` is polled every 256 items and every
    4096 units of work (slots planned, base edges scanned while naming
    functions), and :class:`AnalysisCancelled` is raised when it returns true.
    """
    state_of: TypeState = type_state if type_state is not None else _absent
    plan_notes: List[str] = list(notes)
    work = 0

    def check(count: int) -> None:
        if should_cancel is not None and not count % _POLL and should_cancel():
            raise AnalysisCancelled("cancelled")

    def charge(units: int) -> bool:
        """Count ``units`` of work; poll ``should_cancel`` each time the total passes a multiple of _WORK_POLL."""
        nonlocal work
        before = work
        work += units
        if work // _WORK_POLL == before // _WORK_POLL:
            return False
        if should_cancel is not None and should_cancel():
            raise AnalysisCancelled("cancelled")
        return True

    def say(text: str) -> None:
        if progress is not None:
            progress(text)

    def tstate(name: Tuple[str, ...]) -> str:
        found = state_of(name)
        return found if found in _TYPE_STATES else TYPE_OTHER

    by_addr: Dict[int, Table] = {}
    for table in sorted(tables, key=lambda t: t.address):
        by_addr.setdefault(table.address, table)
    ordered = [by_addr[a] for a in sorted(by_addr)]

    primary_of: Dict[int, Tuple[int, int]] = {a: (a, 0) for a in by_addr}
    claims = {secondary: (primary, offset) for secondary, (primary, offset) in groups.items()
              if secondary in by_addr and primary in by_addr and secondary != primary and
              vptr_offset_ok(offset, ptrsize) and offset > 0}
    for secondary, (primary, offset) in sorted(claims.items()):
        if primary not in claims:  # a secondary table is never another table's primary
            primary_of[secondary] = (primary, offset)
    members_of: Dict[int, List[Tuple[int, int]]] = {}
    for address, (primary, offset) in primary_of.items():
        members_of.setdefault(primary, []).append((offset, address))

    # ------------------------------------------------------------------ class names
    say("Naming classes")
    proposed: Dict[int, Tuple[Tuple[str, ...], bool]] = {}
    #: primaries named after the class an earlier run gave them (see _recorded_class); they are named last
    recorded: Set[int] = set()
    for count, primary in enumerate(sorted(members_of)):
        check(count)
        name: Optional[Tuple[str, ...]] = None
        anchored = False
        for _offset, address in sorted(members_of[primary]):
            anchor = by_addr[address].anchor
            if anchor is not None and anchor.components:
                name, anchored = anchor.components, True
                break
        if name is None:
            known = existing.get(primary)
            if known is not None and known.state == STATE_EMPTY and len(known.type_name) >= 2 and \
                    known.type_name[-1] == "VTable":
                name = known.type_name[:-1]
            else:
                name = _recorded_class(known)
                if name is not None:
                    recorded.add(primary)
        if name is None:
            name = (f"class_{primary:x}",)
        # one component is left for the VTable type name
        proposed[primary] = (tuple(sanitize_component(part, address=primary) for part in name[:MAX_COMPONENTS - 1]),
                             anchored)

    def placed(primary: int) -> bool:
        """The vptr offset of the primary table is known (0): a store, a secondary or a plain symbol says so."""
        anchor = by_addr[primary].anchor
        return len(members_of[primary]) > 1 or primary in primary_tables or anchor is None or not anchor.for_base

    # anchored primaries that name one class: unless two of them are known to sit at offset 0, they are one
    # class; the {for Base} tables whose offset is unknown get no class member
    unplaced: Dict[int, Tuple[str, ...]] = {}
    same_name: Dict[Tuple[str, ...], List[int]] = {}
    for primary in sorted(proposed):
        name, anchored = proposed[primary]
        if anchored:
            same_name.setdefault(name, []).append(primary)
    for primaries in same_name.values():
        if len(primaries) < 2:
            continue
        known_offset = [p for p in primaries if placed(p)]
        if len(known_offset) > 1:
            continue
        for primary in primaries:
            anchor = by_addr[primary].anchor
            if primary not in known_offset and anchor is not None:
                unplaced[primary] = tuple(sanitize_component(part, address=primary) for part in anchor.for_base)

    class_name: Dict[int, Tuple[str, ...]] = {}
    taken: Set[Tuple[str, ...]] = set()

    def free_name(primary: int, name: Tuple[str, ...]) -> Tuple[str, ...]:
        """``name``, with an address suffix when it is taken; it is taken from then on."""
        if name in taken:
            stem = name[-1]
            name = name[:-1] + (sanitize_component(f"{stem}_{primary:x}", address=primary),)
            serial = 0
            while name in taken:  # a symbol may already be called <name>_<address>; ends: taken is finite
                serial += 1
                tail = f"_{primary:x}_{serial}"  # kept whole (a clipped stem must not lose the serial)
                name = name[:-1] + (sanitize_component(stem, MAX_COMPONENT_CHARS - len(tail), address=primary)
                                    + tail,)
        taken.add(name)
        return name

    for primary in sorted(members_of):
        if primary in recorded:
            continue
        name = proposed[primary][0]
        class_name[primary] = name if primary in unplaced else free_name(primary, name)
    # a name an earlier run gave never takes one that a symbol, an empty type or an address gives now: when
    # it is taken, the table is anonymous again
    for primary in sorted(recorded):
        name = proposed[primary][0]
        class_name[primary] = free_name(primary, (f"class_{primary:x}",) if name in taken else name)

    def class_of(address: int) -> Tuple[str, ...]:
        return class_name[primary_of[address][0]]

    edges_by_derived: Dict[int, List[Edge]] = {}
    valid_edges = []
    for count, edge in enumerate(edges):
        check(count)
        if edge.derived in by_addr and edge.base in by_addr and edge.derived != edge.base and \
                vptr_offset_ok(edge.offset, ptrsize):
            edges_by_derived.setdefault(edge.derived, []).append(edge)
            valid_edges.append(edge)
    for items in edges_by_derived.values():
        items.sort(key=lambda e: (e.offset, -e.strength, e.base))

    def base_at(address: int, offset: int) -> Optional[Edge]:
        for edge in edges_by_derived.get(address, ()):
            if edge.offset == offset:
                return edge
        return None

    # ------------------------------------------------------------------ statuses
    say("Deciding what to type")
    status: Dict[int, str] = {}
    known_types: Dict[int, ExistingType] = {}
    for count, table in enumerate(ordered):
        check(count)
        address = table.address
        confidence = scores.get(address, (0, ()))[0]
        known = existing.get(address) or ExistingType(address)
        known_types[address] = known
        explicit = options.explicit_start is not None and address == options.explicit_start
        fillable = known.state == STATE_EMPTY and bool(known.type_name)
        if known.state == STATE_OURS:
            status[address] = KEPT_OURS
        elif known.state == STATE_STRUCT:
            status[address] = KEPT_TYPED
        elif known.state == STATE_USER:
            status[address] = KEPT_USER
        elif explicit:
            status[address] = FILL if fillable else APPLY
        elif len(table.slots) < options.min_slots and address not in confirmed:
            status[address] = TOO_SHORT
        elif confidence < options.min_confidence:
            status[address] = BELOW
        else:
            status[address] = FILL if fillable else APPLY

    fills: Dict[Tuple[str, ...], List[int]] = {}
    for count, address in enumerate(sorted(status)):
        check(count)
        if status[address] == FILL:
            fills.setdefault(known_types[address].type_name, []).append(address)
    claimed: Set[Tuple[str, ...]] = set()
    for type_name, addresses in sorted(fills.items()):
        own = [a for a in addresses if primary_of[a][1] == 0 and class_of(a) == type_name[:-1]]
        keep = own[0] if own else addresses[0]
        for address in addresses:
            if address != keep:
                status[address] = SHARED
        claimed.add(type_name)

    # ------------------------------------------------------------------ type names
    def allowed(name: Tuple[str, ...]) -> bool:
        return name not in claimed and tstate(name) in (TYPE_ABSENT, TYPE_EMPTY)

    type_names: Dict[int, Tuple[str, ...]] = {}
    extra_evidence: Dict[int, str] = {}
    for count, table in enumerate(ordered):
        check(count)
        address = table.address
        known = known_types[address]
        if status[address] == FILL:
            type_names[address] = known.type_name
        elif status[address] == APPLY:
            _primary, offset = primary_of[address]
            for_base: Tuple[str, ...] = ()
            if offset or address in unplaced:
                if table.anchor is not None and table.anchor.for_base:
                    for_base = tuple(sanitize_component(p, address=address) for p in table.anchor.for_base)
                elif offset:
                    edge = base_at(address, offset)
                    if edge is not None:
                        for_base = class_of(edge.base)
            desired = vtable_type_components(class_of(address), for_base, offset)
            if not allowed(desired):
                desired = desired[:-1] + (sanitize_component(f"{desired[-1]}_{address:x}", address=address),)
            if allowed(desired):
                claimed.add(desired)
                type_names[address] = desired
            else:
                status[address] = KEPT_TYPED
                type_names[address] = ()
                extra_evidence[address] = "every type name for it is taken"
        else:
            type_names[address] = known.type_name

    # ------------------------------------------------------------------ per-table plans
    say(f"Planning {len(ordered)} tables")
    plans: List[TablePlan] = []
    for count, table in enumerate(ordered):
        check(count)
        if charge(len(table.slots)):  # a member name per slot: poll by slots, not only per 256 tables
            say(f"Planning tables ({count}/{len(ordered)})")
        address = table.address
        confidence, evidence = scores.get(address, (0, ()))
        if address in extra_evidence:
            evidence = tuple(evidence) + (extra_evidence[address],)
        primary, offset = primary_of[address]
        type_name = type_names[address]
        writes = status[address] in WRITING_STATUSES
        if status[address] == FILL and len(type_name) >= 2:
            this_class = type_name[:-1]
        elif offset:
            edge = base_at(address, offset)
            this_class = class_of(edge.base) if edge is not None else class_of(address)
        else:
            this_class = class_of(address)
        members: Tuple[str, ...] = ()
        if writes:
            used: Set[str] = set()
            members = tuple(member_name(index, None if slot.kind == PURE else function_names.get(slot.target), used)
                            for index, slot in enumerate(table.slots))
        bases = tuple((class_of(edge.base), edge.offset, f"{edge.evidence}, {edge.support} function"
                       f"{'s' if edge.support != 1 else ''}") for edge in edges_by_derived.get(address, ()))
        plan = TablePlan(address, table.end, table.slots, status[address], confidence, tuple(evidence),
                         class_of(address), type_name, this_class, members, primary, offset, bases, (),
                         table.section, table.kind, table.anchor.symbol if table.anchor is not None else "",
                         known_types[address].state)
        if writes:
            plan = dataclasses.replace(plan, comment=tuple(comment_lines(plan)))
        plans.append(plan)
    plan_by_addr = {plan.address: plan for plan in plans}

    # ------------------------------------------------------------------ classes
    classes: List[ClassPlan] = []
    for count, primary in enumerate(sorted(members_of)):
        check(count)
        if primary in unplaced:
            continue  # its vptr offset is unknown: no member, and no class structure of its own
        group = sorted((offset, address) for offset, address in members_of[primary] if vptr_offset_ok(offset, ptrsize))
        if not group or not any(plan_by_addr[a].writes for _o, a in group):
            continue
        name = class_name[primary]
        vptrs = tuple((offset, address, type_names.get(address, ())) for offset, address in group)
        size = max(offset for offset, _a in group) + ptrsize
        define = name not in claimed and tstate(name) in (TYPE_ABSENT, TYPE_EMPTY, TYPE_OURS)
        if define:
            claimed.add(name)
        else:
            plan_notes.append(f"the type {'::'.join(name)[:120]} exists; the class structure is kept as it is")
        classes.append(ClassPlan(name, primary, vptrs, size, define))

    # ------------------------------------------------------------------ functions
    say("Naming functions")
    occurrences: Dict[int, List[Tuple[int, int]]] = {}
    writing_targets: Set[int] = set()
    to_create: Set[int] = set()
    thumb: Set[int] = set()
    for count, plan in enumerate(plans):
        check(count)
        charge(len(plan.slots))
        for index, slot in enumerate(plan.slots):
            if slot.kind in (FUNC, CODE):
                occurrences.setdefault(slot.target, []).append((plan.address, index))
                if plan.writes:
                    writing_targets.add(slot.target)
                    if slot.kind == CODE:
                        to_create.add(slot.target)
                        if slot.value & 1 and slot.value - 1 == slot.target:
                            thumb.add(slot.target)  # an ARM Thumb pointer: the function is Thumb code

    # The owner walk only asks which base table holds the same function at the same index, so each derived
    # table's bases are scanned once each (an edge per offset to one base is one base), the step from a
    # (table, index) is computed once, and a walk that ends within MAX_DEPTH steps is remembered for every
    # table on its path: the work stays linear in the edges and slots, however the tables share functions.
    bases_of: Dict[int, List[int]] = {}
    for derived, items in edges_by_derived.items():
        unique: Dict[int, None] = {}
        for edge in items:
            unique.setdefault(edge.base, None)
        bases_of[derived] = list(unique)
    steps: Dict[Tuple[int, int], Optional[int]] = {}
    #: (table, index) -> (owner, steps to it), for walks that ended because no base holds the function
    walked: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def step(address: int, index: int, target: int) -> Optional[int]:
        """The first base of ``address`` (in edge order) that holds ``target`` at ``index``, else None."""
        key = (address, index)
        if key not in steps:
            found: Optional[int] = None
            bases = bases_of.get(address, ())
            for base_address in bases:
                base = by_addr[base_address]
                if index < len(base.slots):
                    slot = base.slots[index]
                    if slot.target == target and slot.kind in (FUNC, CODE):
                        found = base_address
                        break
            charge(len(bases) + 1)
            steps[key] = found
        return steps[key]

    def owner(address: int, index: int, target: int) -> int:
        """The base-most table (at most MAX_DEPTH steps up) that holds ``target`` at ``index``."""
        path: List[int] = []
        current = address
        use_memo = True
        while len(path) < MAX_DEPTH:
            if use_memo:
                known_end = walked.get((current, index))
                if known_end is not None:
                    end, moves = known_end
                    if len(path) + moves <= MAX_DEPTH:
                        for position, table_address in enumerate(path):
                            walked[(table_address, index)] = (end, len(path) - position + moves)
                        return end
                    use_memo = False  # too far for this walk: take the steps one by one
            charge(1)
            following = step(current, index, target)
            if following is None:
                walked[(current, index)] = (current, 0)
                for position, table_address in enumerate(path):
                    walked[(table_address, index)] = (current, len(path) - position)
                return current
            path.append(current)
            current = following
        return current

    function_plan: List[FunctionName] = []
    for count, target in enumerate(sorted(writing_targets)):
        check(count)
        current = function_names.get(target)
        if current is not None and not is_default_name(current):
            continue
        found = occurrences[target]
        indices = {index for _a, index in found}
        if len(indices) != 1:
            continue
        owners: Set[int] = set()
        for address, index in found:
            owners.add(owner(address, index, target))
            if len(owners) > 1:
                break  # shared by unrelated tables: not named, the other occurrences need no walk
        if len(owners) != 1:
            continue
        if len(function_plan) >= max_function_names:
            plan_notes.append(f"stopped naming functions after {max_function_names}")
            break
        owner_table = owners.pop()
        index = indices.pop()
        offset = primary_of[owner_table][1]
        if owner_table in unplaced:  # a {for Base} table at an unknown offset
            base_names = unplaced[owner_table]
            tag = base_names[-1] if base_names else format(owner_table, "x")
            method = f"vfunc_for_{tag}_{index}"
        else:
            method = f"vfunc_{offset:x}_{index}" if offset else f"vfunc_{index}"  # a secondary table's numbering
        function_plan.append(FunctionName(target, "::".join(class_of(owner_table)) + "::" + method, owner_table,
                                          index))

    # ------------------------------------------------------------------ statistics
    empty_before = {known.type_name for known in existing.values() if known.state == STATE_EMPTY and known.type_name}
    filled = {type_names[plan.address] for plan in plans if plan.status == FILL}
    counts = {status_name: 0 for status_name in STATUSES}
    for plan in plans:
        counts[plan.status] += 1
    result_stats: Dict[str, int] = dict(stats or {})
    result_stats.update({f"status_{key}": value for key, value in counts.items()})
    result_stats.update({
        "tables": len(plans), "empty_vtable_before": len(empty_before),
        "empty_vtable_after": len(empty_before - filled), "classes": len(classes), "edges": len(valid_edges),
        "functions_to_create": len(to_create), "functions_to_name": len(function_plan),
    })
    return HuntResult(tuple(plans), tuple(classes), tuple(sorted(valid_edges, key=lambda e: (e.derived, e.offset))),
                      tuple(function_plan), tuple(sorted(to_create)), result_stats, tuple(plan_notes), ptrsize,
                      options.abi, tuple(sorted(thumb)))
