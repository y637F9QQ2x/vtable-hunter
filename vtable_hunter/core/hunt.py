"""The search pipeline the adapter drives: it gathers facts from Binary Ninja, the core decides.

1. :meth:`Hunter.runs` finds runs of code pointers in the search ranges.
2. :meth:`Hunter.ref_queries` lists one ranged reference query per run; the
   adapter answers them (``refs``).
3. :meth:`Hunter.tables` splits the runs into candidate tables at references
   and virtual table symbols.
4. :meth:`Hunter.store_targets` are the table addresses whose vptr stores the
   adapter looks for in the Medium Level IL of the functions that reference
   them (``stores``, ``calls``); it also reads what the view holds at each
   table (``existing``) and the names of the slot functions.
5. :meth:`Hunter.finish` infers the hierarchy, scores every table and builds
   the plan.

:func:`hunt` runs all of it on given facts (tests, scripts); a table forced
to start at an address (Type VTable Here) is ``options.explicit_start``.
"""

from __future__ import annotations

import bisect
import dataclasses
from typing import AbstractSet, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .codemap import CodeMap
from .errors import AnalysisCancelled, ParseError
from .hierarchy import infer
from .memory import MemoryImage
from .model import (ITANIUM, MAX_VPTR_OFFSET, RAW, STATE_EMPTY, SYM_DATA, TABLE_KINDS, Anchor, CtorCall,
                    ExistingType, HuntOptions, HuntResult, RefInfo, Run, ScanRange, Symbol, Table, VptrStore)
from .names import VTableName, is_default_name, parse_vtable_symbol
from .plan import TypeState, build_plan
from .scan import MAX_RUN_SLOTS, MAX_TABLE_SLOTS, MAX_TOTAL_SLOTS, explicit_run, find_runs, itanium_header, ref_queries, split_runs
from .score import score

__all__ = ["Hunter", "MAX_SYMBOLS", "MAX_VBASE_SCAN", "MAX_VBASE_WORDS", "NO_FUNCTIONS_NOTE", "UNREAD_EVIDENCE", "choose_walk",
           "hunt", "hunt_at"]

#: Most symbols examined for anchors.
MAX_SYMBOLS = 4_000_000
#: Symbols examined between two cancellation checks.
_SYMBOL_POLL = 8192
#: Most virtual base and vcall offset words skipped after an Itanium group start to reach its address point.
MAX_VBASE_WORDS = 64
#: Most such words read for all anchors of one search together.
MAX_VBASE_SCAN = 1 << 20
#: The first evidence of a table none of whose referencing functions was read (the walk cap).
#: At most 80 characters, the length of one evidence item in a binary comment.
UNREAD_EVIDENCE = "constructors not read (walk cap): vptr stores unknown, score may be too low"
NO_FUNCTIONS_NOTE = ("Binary Ninja has found no functions in this view yet; run VTable Hunter after the initial "
                     "analysis finishes.")

Progress = Optional[Callable[[str], None]]
Cancel = Optional[Callable[[], bool]]


class Hunter:
    """One search over one view's facts (see the module documentation)."""

    def __init__(self, image: MemoryImage, codemap: CodeMap, ranges: Sequence[ScanRange], symbols: Iterable[Symbol],
                 options: HuntOptions, *, should_cancel: Cancel = None, progress: Progress = None) -> None:
        if not isinstance(image, MemoryImage) or not isinstance(codemap, CodeMap):
            raise TypeError("Hunter needs a MemoryImage and a CodeMap")
        if not isinstance(options, HuntOptions):
            raise TypeError("Hunter needs HuntOptions")
        self.image = image
        self.codemap = codemap
        self.ranges = [r for r in ranges if isinstance(r, ScanRange)]
        self.options = options
        self.should_cancel = should_cancel
        self.progress = progress
        self.notes: List[str] = []
        self.explicit_start = options.explicit_start
        self.symbol_addresses: Set[int] = set()
        self._named: List[Tuple[int, str, VTableName]] = []
        for count, symbol in enumerate(symbols):
            if not count % _SYMBOL_POLL:
                self._check()
            if count >= MAX_SYMBOLS:
                self.notes.append(f"only the first {MAX_SYMBOLS} symbols were examined")
                break
            if not isinstance(symbol, Symbol) or symbol.kind != SYM_DATA:
                continue
            if symbol.name and not is_default_name(symbol.name):
                self.symbol_addresses.add(symbol.address)
            for text in (symbol.raw_name, symbol.name):
                parsed = parse_vtable_symbol(text) if text else None
                if parsed is not None:
                    self._named.append((symbol.address, text, parsed))
                    break
        self._named.sort(key=lambda item: (item[0], item[1]))
        self._runs: Optional[List[Run]] = None
        self._anchors: Optional[Dict[int, Anchor]] = None
        self._tables: Optional[List[Table]] = None

    # ------------------------------------------------------------------ helpers

    def _check(self) -> None:
        if self.should_cancel is not None and self.should_cancel():
            raise AnalysisCancelled("cancelled")

    def _say(self, text: str) -> None:
        if self.progress is not None:
            self.progress(text)

    # ------------------------------------------------------------------ phases

    def runs(self) -> List[Run]:
        if self._runs is not None:
            return self._runs
        self._check()
        options = self.options
        if self.explicit_start is not None:
            self._runs = [self._explicit_run(self.explicit_start)]
            return self._runs
        self._say("Searching data for runs of code pointers")
        # every run gives at least one table, so no more runs than tables are kept; tables are clipped to
        # max_slots_per_table after splitting (a run of back-to-back tables may be much longer than one table)
        self._runs = find_runs(self.image, self.ranges, self.codemap, abi=options.abi,
                               symbol_addresses=self.symbol_addresses,
                               max_slots=max(MAX_RUN_SLOTS, options.max_slots_per_table), split_long=True,
                               max_runs=options.max_tables, max_total_slots=MAX_TOTAL_SLOTS,
                               should_cancel=self.should_cancel, notes=self.notes)
        return self._runs

    def _explicit_run(self, start: int) -> Run:
        options = self.options
        try:
            return explicit_run(self.image, self.codemap, start, abi=options.abi,
                                symbol_addresses=self.symbol_addresses, max_slots=options.max_slots_per_table,
                                notes=self.notes)
        except ParseError:
            if options.abi != ITANIUM:
                raise
            point = start + 2 * self.image.ptrsize
            header = itanium_header(self.image, point)
            if header is None or header.address != start:
                raise
            self.notes.append(f"{start:#x} is the start of an Itanium vtable group; its first slot is at {point:#x}")
            self.explicit_start = point
            return explicit_run(self.image, self.codemap, point, abi=options.abi,
                                symbol_addresses=self.symbol_addresses, max_slots=options.max_slots_per_table,
                                notes=self.notes)

    def anchors(self) -> Dict[int, Anchor]:
        """Virtual table symbols keyed by the address of the first slot they name."""
        if self._anchors is not None:
            return self._anchors
        runs = self.runs()
        starts = [run.start for run in runs]
        size = self.image.ptrsize

        def in_run(address: int) -> bool:
            index = bisect.bisect_right(starts, address) - 1
            if index < 0:
                return False
            run = runs[index]
            return run.start <= address < run.end and not (address - run.start) % size

        run_starts = frozenset(starts)
        budget = [MAX_VBASE_SCAN]
        anchors: Dict[int, Anchor] = {}
        for count, (address, text, parsed) in enumerate(self._named):
            if not count % _SYMBOL_POLL:
                self._check()
            delta = parsed.delta_pointers * size
            table = address + delta
            if delta and not in_run(table):
                if in_run(address):
                    table = address  # the symbol already marks the first slot
                elif parsed.delta_pointers == 2:
                    point = self._virtual_base_point(address, run_starts, budget)
                    if point is not None:
                        table = point
            if table not in anchors:
                anchors[table] = Anchor(address, text, parsed.components, parsed.scheme, parsed.for_base,
                                        table - address)
        if budget[0] < 0:
            self.notes.append(f"stopped looking past virtual base offsets after {MAX_VBASE_SCAN} words; some "
                              "Itanium vtable symbols of classes with virtual bases were not matched to a table")
        self._anchors = anchors
        return anchors

    def _virtual_base_point(self, address: int, run_starts: AbstractSet[int], budget: List[int]) -> Optional[int]:
        """The address point of an Itanium vtable group whose header follows virtual base / vcall offsets.

        A class with virtual bases puts vbase and vcall offsets in front of the
        offset-to-top and typeinfo words, so ``_ZTV`` (the group start) is more
        than two pointers in front of the first slot.  Words are skipped one at
        a time (at most ``MAX_VBASE_WORDS``); each must be a pointer-aligned
        offset of at most ``MAX_VPTR_OFFSET`` and no code pointer.  The first
        run start whose header has an offset-to-top of 0 right after the
        skipped words is the address point.
        """
        size = self.image.ptrsize
        if address < 0 or address % size:
            return None
        sign = 1 << (8 * size - 1)
        for extra in range(1, MAX_VBASE_WORDS + 1):
            if budget[0] <= 0:
                budget[0] = -1  # refused: noted once after the anchors
                return None
            budget[0] -= 1
            if not budget[0] % _SYMBOL_POLL:
                self._check()
            skipped = address + (extra - 1) * size
            value = self.image.try_ptr(skipped)
            if value is None:
                return None
            offset = value - 2 * sign if value & sign else value
            if offset % size or abs(offset) > MAX_VPTR_OFFSET or self.codemap.classify(value)[0] in TABLE_KINDS:
                return None
            point = address + (extra + 2) * size
            if point in run_starts:
                header = itanium_header(self.image, point)
                if header is not None and header.offset_to_top == 0 and header.address == point - 2 * size:
                    return point
        return None

    def anchor_addresses(self) -> List[int]:
        """Every address a virtual table symbol names (for the empty-type count)."""
        return sorted(set(self.anchors()))

    def ref_queries(self) -> List[Tuple[int, int]]:
        return ref_queries(self.runs())

    def tables(self, refs: Optional[Mapping[int, RefInfo]] = None) -> List[Table]:
        if self._tables is not None:
            return self._tables
        runs = self.runs()
        self._say(f"Splitting {len(runs)} runs into tables")
        found = split_runs(runs, refs or {}, self.anchors(), max_tables=self.options.max_tables,
                           max_slots=self.options.max_slots_per_table, notes=self.notes,
                           should_cancel=self.should_cancel, max_total_slots=MAX_TABLE_SLOTS)
        if self.explicit_start is not None:
            found = [table for table in found if table.address == self.explicit_start][:1]
        self._tables = found
        return found

    def store_targets(self) -> frozenset:
        return frozenset(table.address for table in self.tables())

    def slot_targets(self) -> List[int]:
        """The code addresses the tables' slots point to (whose names the plan reads)."""
        return sorted({slot.target for table in self.tables() for slot in table.slots if slot.target})

    def finish(self, stores: Iterable[VptrStore] = (), calls: Iterable[CtorCall] = (),
               existing: Optional[Mapping[int, ExistingType]] = None,
               function_names: Optional[Mapping[int, str]] = None, *,
               type_state: Optional[TypeState] = None, unread: AbstractSet[int] = frozenset()) -> HuntResult:
        """Infer the hierarchy, score every table and build the plan.

        ``unread``: tables none of whose referencing functions had its IL read
        (a work cap); their evidence says so first.
        """
        unread = frozenset(unread or ())
        tables = self.tables()
        self._check()
        self._say("Inferring the class hierarchy")
        targets = {table.address for table in tables}
        size = self.image.ptrsize
        # offsets come from the binary: a store far outside any plausible object is no vptr store
        stores = [s for s in stores if isinstance(s, VptrStore) and s.table in targets and
                  isinstance(s.offset, int) and -MAX_VPTR_OFFSET <= s.offset <= MAX_VPTR_OFFSET]
        calls = [c for c in calls if isinstance(c, CtorCall)]
        existing = dict(existing or {})
        by_address = {table.address: table for table in tables}
        edges, groups, hierarchy_notes = infer(by_address, stores, calls, max_edges=4 * len(tables) + 16,
                                               should_cancel=self.should_cancel, ptrsize=size)
        self._check()
        self._say(f"Scoring {len(tables)} tables")
        primary_objects = frozenset((s.function, s.base) for s in stores if s.offset == 0)
        edge_tables = frozenset({e.derived for e in edges} | {e.base for e in edges})
        by_table: Dict[int, List[VptrStore]] = {}
        for store in stores:
            by_table.setdefault(store.table, []).append(store)
        scores = {}
        for count, table in enumerate(tables):
            if not count % 4096:
                self._check()
            confidence, evidence = score(table, by_table.get(table.address, ()), edge_tables,
                                         existing.get(table.address), primary_objects=primary_objects,
                                         ptrsize=size)
            if table.address in unread and table.address not in by_table:
                evidence = (UNREAD_EVIDENCE,) + evidence
            scores[table.address] = (confidence, evidence)
        confirmed = set(by_table) | {t.address for t in tables if t.anchor is not None}
        confirmed |= {a for a, known in existing.items() if known.state == STATE_EMPTY and known.type_name}
        notes = list(self.notes) + list(hierarchy_notes)
        if not self.codemap.function_count:
            notes.insert(0, NO_FUNCTIONS_NOTE)
        if self.codemap.truncated:
            notes.append("the code map was capped; some code pointers may be missed")
        scanned = sum(max(0, r.end - r.start) for r in self.ranges) if self.explicit_start is None else 0
        stats = {"ranges": len(self.ranges) if self.explicit_start is None else 0, "scanned_bytes": scanned,
                 "runs": len(self.runs()), "functions": self.codemap.function_count, "stores": len(stores),
                 "calls": len(calls), "anchors": len(self.anchors())}
        self._say("Planning")
        options = self.options
        if self.explicit_start is not None and self.explicit_start != options.explicit_start:
            options = dataclasses.replace(options, explicit_start=self.explicit_start)
        return build_plan(tables, scores, edges, groups, existing, dict(function_names or {}), options,
                          confirmed=frozenset(confirmed), type_state=type_state, ptrsize=size, stats=stats,
                          notes=notes, primary_tables=frozenset(s.table for s in stores if s.offset == 0),
                          should_cancel=self.should_cancel, progress=self.progress)


def choose_walk(order: Sequence[int], by_table: Mapping[int, AbstractSet[int]],
                cap: int) -> Tuple[List[int], List[int]]:
    """``(functions to read, tables left without one)`` when at most ``cap`` of the functions ``order`` can be read.

    Each table (in address order) whose referencing functions (``by_table``)
    include none chosen so far gets its lowest one; the places left are
    filled from ``order``.  The functions are returned in address order, and
    the tables none of whose referencing functions was chosen are returned
    too, so a table whose constructors were cut away is known as such.
    """
    chosen: Set[int] = set()
    for address in sorted(by_table):
        if len(chosen) >= cap:
            break
        functions = by_table[address]
        if functions and not functions & chosen:
            chosen.add(min(functions))
    for start in order:
        if len(chosen) >= cap:
            break
        chosen.add(start)
    missed = sorted(address for address, functions in by_table.items() if functions and not functions & chosen)
    return sorted(chosen), missed


def hunt(image: MemoryImage, codemap: CodeMap, ranges: Sequence[ScanRange], symbols: Iterable[Symbol],
         options: HuntOptions, *, refs: Optional[Mapping[int, RefInfo]] = None, stores: Iterable[VptrStore] = (),
         calls: Iterable[CtorCall] = (), existing: Optional[Mapping[int, ExistingType]] = None,
         function_names: Optional[Mapping[int, str]] = None, type_state: Optional[TypeState] = None,
         should_cancel: Cancel = None, progress: Progress = None) -> HuntResult:
    """The whole pipeline on facts that were gathered beforehand."""
    hunter = Hunter(image, codemap, ranges, symbols, options, should_cancel=should_cancel, progress=progress)
    hunter.tables(refs)
    return hunter.finish(stores, calls, existing, function_names, type_state=type_state)


def hunt_at(address: int, image: MemoryImage, codemap: CodeMap, symbols: Iterable[Symbol], options: HuntOptions,
            **facts: object) -> HuntResult:
    """Type VTable Here: the table that starts at ``address`` (lenient: no threshold, one slot is enough).

    Raises :class:`ParseError` when no code pointer starts there.
    """
    forced = dataclasses.replace(options, explicit_start=address, min_slots=1, min_confidence=0)
    return hunt(image, codemap, [ScanRange(address, address, "", RAW)], symbols, forced, **facts)  # type: ignore[arg-type]
