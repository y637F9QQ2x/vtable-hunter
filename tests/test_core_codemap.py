"""core.codemap: classification of pointer values, Thumb, alignment, spans and caps."""

from __future__ import annotations

from vtable_hunter.core import codemap as codemap_module
from vtable_hunter.core.codemap import CodeMap
from vtable_hunter.core.model import CODE, EXTERN, FUNC, NULL, OTHER, PURE


def make(**kwargs) -> CodeMap:
    defaults = dict(function_starts=[0x1000, 0x1100], function_spans=[(0x1000, 0x1040), (0x1100, 0x1180)],
                    exec_ranges=[(0x1000, 0x2000)], externs={0x9000: "memcpy", 0x9010: "__cxa_pure_virtual"},
                    pure=[0x1100])
    defaults.update(kwargs)
    return CodeMap(**defaults)


def test_classification_kinds():
    cmap = make()
    assert cmap.classify(0) == (NULL, 0)
    assert cmap.classify(0x1000) == (FUNC, 0x1000)
    assert cmap.classify(0x1100) == (PURE, 0x1100)
    assert cmap.classify(0x9000) == (EXTERN, 0x9000)
    assert cmap.classify(0x9010) == (PURE, 0x9010)
    assert cmap.classify(0x1800) == (CODE, 0x1800)  # executable, not inside a known function
    assert cmap.classify(0x1010) == (OTHER, 0)  # inside a function: a jump-table target
    assert cmap.classify(0x5000) == (OTHER, 0)  # mapped data between code and imports
    assert cmap.classify(0x10) == (OTHER, 0) and cmap.classify(1 << 40) == (OTHER, 0)
    assert cmap.classify("0x1000") == (OTHER, 0) and cmap.classify(True) == (OTHER, 0)  # type: ignore[arg-type]
    assert cmap.function_count == 2 and cmap.is_function(0x1000) and not cmap.is_function(0x1800)
    assert cmap.extern_name(0x9000) == "memcpy" and cmap.extern_name(0x1000) is None
    assert cmap.is_interior(0x1010) and not cmap.is_interior(0x1000) and not cmap.is_interior(0x1050)
    assert cmap.is_executable(0x1FFF) and not cmap.is_executable(0x2000) and not cmap.is_executable(0x10)


def test_thumb_and_alignment():
    cmap = make(thumb=True, alignment=2)
    assert cmap.classify(0x1001) == (FUNC, 0x1000)
    assert cmap.classify(0x1801) == (CODE, 0x1800)
    assert cmap.classify(0x1803) == (CODE, 0x1802)
    aligned = make(alignment=4)
    assert aligned.classify(0x1802) == (OTHER, 0) and aligned.classify(0x1804) == (CODE, 0x1804)
    assert make(alignment=0).alignment == 1 and make(alignment=True).alignment == 1 and make(alignment=128).alignment == 1
    assert make().classify(0x1001) == (OTHER, 0)  # interior without Thumb


def test_empty_map_knows_no_code():
    cmap = CodeMap()
    assert cmap.classify(0x1000) == (OTHER, 0) and cmap.classify(0) == (NULL, 0)
    assert cmap.function_count == 0 and not cmap.truncated and (cmap.low, cmap.high) == (1, 0)


def test_hostile_inputs_are_ignored():
    cmap = CodeMap([-5, "x", True, 0x1000, 1 << 70], [(1, 2, 3), (5, 2), ("a", "b"), [0, 4], (-1, 3), (0x1000, 1 << 65),
                                                   (0x1000, 0x1010), (0x1008, 0x1020)],
                   [(0x1000, 0x2000), (0x1800, 0x2800)], {-1: "x", "a": "b", 0x9000: None, True: "y"})
    assert cmap.function_count == 1 and cmap.classify(0x1018) == (OTHER, 0)
    assert cmap.classify(0x2400) == (CODE, 0x2400)  # executable ranges are merged
    assert cmap.classify(0x9000) == (EXTERN, 0x9000) and cmap.extern_name(0x9000) == ""


def test_caps_drop_the_rest(monkeypatch):
    monkeypatch.setattr(codemap_module, "MAX_FUNCTIONS", 3)
    cmap = CodeMap(range(0x1000, 0x1100, 0x10), [(a, a + 8) for a in range(0x1000, 0x1100, 0x10)],
                   [(0, 1), (2, 3), (4, 5), (6, 7)], {a: "f" for a in range(5)}, pure=range(10, 20))
    assert cmap.truncated and cmap.function_count == 3
    for name in ("function_starts", "function_spans", "exec_ranges", "externs", "pure"):
        kwargs = {name: {a: "f" for a in range(5)} if name == "externs" else
                  [(a, a + 1) for a in range(0, 10, 2)] if name in ("function_spans", "exec_ranges") else range(5)}
        assert CodeMap(**kwargs).truncated, name
