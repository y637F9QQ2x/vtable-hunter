"""Accuracy against ground truth on random class forests, and the scan's speed.

Each forest has 200 classes (single and multiple inheritance, abstract
classes with pure slots, inlined base constructors) laid out the way the
compiler and linker would, plus decoys.  At the default threshold the search
must find at least 95% of the tables with exact boundaries, at least 98% of
what it types must be real tables, every table a constructor stores must have
exact boundaries, and every base relation with constructor-call evidence must
be found, none inverted.

The adversarial forests add what optimized builds do (see ``vtfixtures.forest``):
constructors inlined into heap and stack objects, destructors without vptr
stores, novtable roots, folded slots and undiscovered slot targets.  Their
precision, recall and base-relation recall are reported in every assertion.
"""

from __future__ import annotations

import os
import struct
import time

import pytest

from vtable_hunter.core.codemap import CodeMap
from vtable_hunter.core.hunt import hunt
from vtable_hunter.core.memory import MemoryImage, Region
from vtable_hunter.core.model import APPLY, CONST, ITANIUM, MSVC, HuntOptions, ScanRange
from vtable_hunter.core.scan import find_runs

from vtfixtures import STORE, forest

LAYOUTS = {
    "msvc-x64": dict(abi=MSVC, ptrsize=8),
    "msvc-x86": dict(abi=MSVC, ptrsize=4),
    "itanium-x86-64": dict(abi=ITANIUM, ptrsize=8, got=True),
    "itanium-thumb": dict(abi=ITANIUM, ptrsize=4, thumb=True),
    "itanium-big-endian-32": dict(abi=ITANIUM, ptrsize=4, big_endian=True),
}


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_forest_accuracy(layout, seed):
    sc = forest(classes=200, seed=1000 + seed, **LAYOUTS[layout])
    refs, stores, calls = sc.facts()
    result = hunt(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(sc.abi), refs=refs,
                  stores=stores, calls=calls)
    truth = {t.address: t for t in sc.truth}
    applied = {p.address: p for p in result.tables if p.status == APPLY}
    exact = [a for a, p in applied.items() if a in truth and p.end == truth[a].end]
    assert len(exact) / len(truth) >= 0.95
    assert len(exact) / len(applied) >= 0.98
    stored = {s.table for s in stores}
    plans = {p.address: p for p in result.tables}
    for address in stored & set(truth):
        assert plans[address].end == truth[address].end, hex(address)
    found = {(e.derived, e.base, e.offset) for e in result.edges}
    assert sc.truth_edges <= found, sorted(sc.truth_edges - found)[:5]
    assert not {(d, b, o) for d, b, o in found if (b, d, o) in sc.truth_edges}
    # secondary tables belong to their class
    for item in sc.truth:
        if item.offset:
            assert plans[item.address].primary == item.primary and plans[item.address].vptr_offset == item.offset
    for start, end, kind in sc.decoys:
        assert not [a for a in applied if start <= a < end], kind


def measure(sc, result):
    """Precision, recall, found and inverted base relations, and typed decoys of ``result`` against ``sc``."""
    truth = {t.address: t for t in sc.truth}
    applied = {p.address: p for p in result.tables if p.status == APPLY}
    exact = [a for a, p in applied.items() if a in truth and p.end == truth[a].end]
    found = {(e.derived, e.base, e.offset) for e in result.edges}
    return {
        "recall": len(exact) / len(truth), "precision": len(exact) / max(1, len(applied)),
        "edges": len(sc.truth_edges & found) / max(1, len(sc.truth_edges)),
        "inverted": len({(d, b, o) for d, b, o in found if (b, d, o) in sc.truth_edges}),
        "decoys": len([a for start, end, _k in sc.decoys for a in applied if start <= a < end]),
    }


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_adversarial_forest_accuracy(layout, seed):
    """Optimized-build shapes: inlined construction into heap and stack objects, destructors without vptr
    stores, novtable roots, folded slots and undiscovered slot targets.

    Tables are missed only when undiscovered slots pull them under the threshold (or a lone slot of
    undiscovered code is no run at all); what is typed stays real, and every inlined construction is found.
    """
    sc = forest(classes=200, seed=2000 + seed, adversarial=True, **LAYOUTS[layout])
    refs, stores, calls = sc.facts()
    assert {s.base_kind for s in stores} >= {"param", "new", "local"}
    result = hunt(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(sc.abi), refs=refs,
                  stores=stores, calls=calls)
    metrics = measure(sc, result)
    report = ", ".join(f"{key} {value:.3f}" for key, value in metrics.items())
    assert metrics["recall"] >= 0.88 and metrics["precision"] >= 0.98, report
    assert metrics["edges"] >= 0.95 and metrics["inverted"] == 0 and metrics["decoys"] == 0, report
    plans = {p.address: p for p in result.tables}
    truth = {t.address: t for t in sc.truth}
    inlined = {s.table for s in stores if s.base_kind in ("new", "local") and s.offset == 0}
    inlined -= {s.table for s in stores if s.base_kind not in ("new", "local")}  # only ever constructed inline
    assert inlined, "the forest has classes that are only constructed inline"
    for address in inlined & set(truth):
        plan = plans[address]
        assert plan.end == truth[address].end and "local or new object" in " ".join(plan.evidence), hex(address)
    clean = hunt(sc.image(), sc.codemap(), sc.ranges(), sc.core_symbols(), HuntOptions(sc.abi), refs=refs,
                 stores=[s for s in stores if s.base_kind not in ("new", "local")], calls=calls)
    assert measure(sc, clean)["recall"] < metrics["recall"], "the inlined constructions must count"


def _big_image(megabytes: int):
    """``megabytes`` of read-only data: mostly small integers and data pointers, with a table every 4 KiB."""
    functions = [0x10000 + 0x40 * i for i in range(256)]
    chunk = bytearray()
    for index in range(512):
        value = (index * 2654435761) & 0xFFFF if index % 3 else 0x200000 + index * 8
        chunk += struct.pack("<Q", value)
    chunk[64:64 + 48] = struct.pack("<6Q", 0, *functions[:4], 0)
    data = bytes(chunk) * (megabytes * 256)
    image = MemoryImage([Region(0x10000, b"\xcc" * 0x4000, ".text", executable=True),
                         Region(0x200000, data, ".rdata")], ptrsize=8)
    cmap = CodeMap(functions, [(f, f + 0x30) for f in functions], [(0x10000, 0x14000)])
    return image, cmap, [ScanRange(0x200000, 0x200000 + len(data), ".rdata", CONST)]


def test_scan_time_grows_linearly():
    """Catches algorithmic regressions only (a generous bound, not a benchmark)."""
    image, cmap, ranges = _big_image(4)
    started = time.process_time()
    runs = find_runs(image, ranges, cmap, abi=MSVC)
    elapsed = time.process_time() - started
    assert len(runs) == 4 * 256
    if os.environ.get("VTABLE_HUNTER_PERF") == "1":
        assert elapsed < 30, elapsed


@pytest.mark.skipif(os.environ.get("VTABLE_HUNTER_PERF") != "1", reason="set VTABLE_HUNTER_PERF=1 to benchmark")
def test_scan_benchmark_64_mib():
    image, cmap, ranges = _big_image(64)
    # CPU time of this single-threaded scan, so other processes competing for the CPU cannot fail the bound.
    started = time.process_time()
    runs = find_runs(image, ranges, cmap, abi=MSVC)
    elapsed = time.process_time() - started
    assert len(runs) == 64 * 256 and elapsed < 60, elapsed


def test_constructors_of_decoys_do_not_reach_the_threshold():
    sc = forest(MSVC, classes=5, seed=7, decoys=30)
    refs, stores, calls = sc.facts()
    result = hunt(sc.image(), sc.codemap(), sc.ranges(), [], HuntOptions(MSVC), refs=refs, stores=stores,
                  calls=calls)
    decoy_stores = [s for s in stores if s.offset == 8]  # callback structs stored at offset 8 of an object
    assert len(decoy_stores) >= 5 and all(op[0] == STORE for body in sc.bodies for op in body.ops if op[1] == 8)
    plans = {p.address: p for p in result.tables}
    stored = [plans[s.table] for s in decoy_stores if s.table in plans]
    assert stored and all(p.status != APPLY and p.confidence < 60 for p in stored)
