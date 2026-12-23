"""core.report: Markdown and plain-text reports, escaping, caps, and the comment lines."""

from __future__ import annotations

from vtable_hunter.core import report
from vtable_hunter.core.model import (APPLY, BELOW, FUNC, MSVC, Edge, HuntResult, Slot, TablePlan)
from vtable_hunter.core.report import (COMMENT_PREFIX, REPORT_TRUNCATED, comment_lines, markdown, md_escape,
                                       merge_comment, name_text, plaintext, strip_comment)


def plan(address: int, name=("A",), status=APPLY, evidence=("store (+45)",), bases=()) -> TablePlan:
    slots = (Slot(address, 0x1000, FUNC, 0x1000), Slot(address + 8, 0x1010, FUNC, 0x1010))
    return TablePlan(address, address + 16, slots, status, 75, evidence, name, name + ("VTable",), name,
                     ("vfunc_0", "vfunc_1"), address, 0, bases)


def result(tables=(), edges=(), notes=(), **stats) -> HuntResult:
    base = {"ranges": 2, "scanned_bytes": 4096, "functions": 10, "runs": 3, "empty_vtable_before": 2,
            "empty_vtable_after": 1}
    base.update(stats)
    return HuntResult(tuple(tables), (), tuple(edges), (), (), base, tuple(notes), 8, MSVC)


def test_markdown_lists_tables_edges_notes_and_changes():
    tables = [plan(0x100, ("Base",)), plan(0x200, ("Derived",), bases=((("Base",), 0, "call, 1 function"),))]
    text = markdown(result(tables, [Edge(0x200, 0x100, 0, "constructor/destructor call", 3, 2)], ["a note"]),
                    "VTable Hunter: app", [("Tables typed", "2")])
    assert text.startswith("# VTable Hunter: app\n")
    assert "| `0x100` | Base | 2 | 75 | apply | - | store (+45) |" in text
    assert "| Derived (`0x200`) | Base (`0x100`) | +0x0 | constructor/destructor call (2) |" in text
    assert "| Tables typed | 2 |" in text and "* a note" in text
    assert "before 2, after 1" in text and "MSVC layout" in text and "Preview" not in text
    preview = markdown(result(tables), "t", preview=True)
    assert "Preview: nothing was changed" in preview and "after applying 1" in preview


def test_plaintext_mirrors_the_markdown():
    tables = [plan(0x100), plan(0x200, status=BELOW)]
    text = plaintext(result(tables, [Edge(0x200, 0x100, 8, "overwrite", 2, 1)], ["n"]), "title",
                     [("Comments", "1")], preview=True)
    assert text.startswith("title\n") and "Preview: nothing was changed." in text
    assert "0x200  A  slots=2  confidence=75  below-threshold" in text and "A -> A at +0x8 (overwrite)" in text
    assert "Comments: 1" in text and "Notes:\n  n" in text


def test_empty_results_explain_why():
    no_functions = markdown(result(functions=0), "t")
    assert "no functions yet" in no_functions
    nothing = markdown(result(), "t")
    assert "No runs of code pointers" in nothing and "Search writable data" in nothing
    assert "no functions yet" in plaintext(result(functions=0), "t")


def test_escaping_and_clipping():
    hostile = "a|b`c*d_e[f]g#h<i>j&k\\l\nm\x00n"
    assert md_escape(hostile) == "a\\|b'c\\*d\\_e\\[f\\]g\\#h&lt;i&gt;j&amp;k\\\\l m n"
    assert len(md_escape("x" * 1000)) == 120 and md_escape("x" * 1000).endswith("...")
    assert name_text(()) == "-" and name_text(("a", "b")) == "a::b"
    text = markdown(result([plan(0x100, ("A|B\n# heading",))]), "t\n# injected")
    assert "\n# heading" not in text and "\n# injected" not in text and "A\\|B \\# heading" in text


def test_row_caps(monkeypatch):
    monkeypatch.setattr(report, "MAX_ROWS", 2)
    tables = [plan(0x100 * i) for i in range(1, 6)]
    edges = [Edge(0x100 * i, 0x100, 0, "e", 3, 1) for i in range(2, 6)]
    notes = [f"note {i}" for i in range(4)]
    text = markdown(result(tables, edges, notes), "t")
    assert text.count(REPORT_TRUNCATED) == 3 and "3 more rows are not listed." in text
    plain = plaintext(result(tables, edges, notes), "t")
    # the notes (where every cap is reported) say they were cut, as in the Markdown
    assert plain.count(REPORT_TRUNCATED) == 3
    assert plain.endswith(f"Notes:\n  note 0\n  note 1\n  2 {REPORT_TRUNCATED}\n")


def test_comment_lines():
    lines = comment_lines(plan(0x100, ("A",), bases=((("B",), 16, "call, 2 functions"),)))
    assert lines[0] == "A virtual table, 2 slots, confidence 75"
    assert lines[1] == "derives from B at +0x10 (call, 2 functions)" and lines[2] == "evidence: store (+45)"
    secondary = TablePlan(0x100, 0x108, (), APPLY, 60, (), ("A",), ("A", "VTable_10"), ("A",), (), 0x80, 16)
    assert comment_lines(secondary) == ["A virtual table, 0 slots, confidence 60", "secondary vptr at +0x10 of A"]


def test_merge_and_strip_keep_foreign_text():
    existing = f"user note\n{COMMENT_PREFIX} old line\nmore user text"
    merged = merge_comment(existing, ["new\nline"])
    assert merged == f"user note\nmore user text\n{COMMENT_PREFIX} new line"
    assert strip_comment(merged) == "user note\nmore user text"
    assert merge_comment("", ["only"]) == f"{COMMENT_PREFIX} only"
    assert merge_comment(f"{COMMENT_PREFIX} x", []) == "" and merge_comment(None, []) == ""  # type: ignore[arg-type]
    assert strip_comment(None) == ""  # type: ignore[arg-type]
    assert len(merge_comment("", ["z" * 1000]).split(" ", 1)[1]) == 240


def test_csv_export_lists_every_table_and_quotes_formulas():
    import csv
    import io

    tables = [plan(0x100 * i) for i in range(1, report.MAX_ROWS + 3)]
    tables.append(plan(0x900000, ("=cmd|' /C calc'!A0",), evidence=("+45 store", "x"),
                       bases=((("@Base",), 8, "call"),)))
    text = report.csv_text(result(tables))
    rows = list(csv.reader(io.StringIO(text)))
    assert tuple(rows[0]) == report.CSV_COLUMNS and len(rows) == len(tables) + 1
    assert REPORT_TRUNCATED not in text and text.endswith("\n") and "\r" not in text
    first = dict(zip(rows[0], rows[1]))
    assert first["address"] == "0x100" and first["end"] == "0x110" and first["class"] == "A"
    assert first["type"] == "A::VTable" and first["slots"] == "2" and first["confidence"] == "75"
    assert first["status"] == APPLY and first["evidence"] == "store (+45)" and first["bases"] == ""
    hostile = dict(zip(rows[0], rows[-1]))
    assert hostile["class"].startswith("'=") and hostile["evidence"] == "'+45 store; x"
    assert hostile["bases"] == "'@Base +0x8 (call)"
    assert report.csv_text(result()) == ",".join(report.CSV_COLUMNS) + "\n"


def test_json_export_lists_every_table_edge_and_note():
    import json

    tables = [plan(0x100, ("Base",)), plan(0x200, ("Derived",), bases=((("Base",), 0, "call\x00x"),))]
    tables += [plan(0x1000 + 0x10 * i) for i in range(report.MAX_ROWS)]
    edges = [Edge(0x200, 0x100, 0, "constructor/destructor call", 3, 2), Edge(0x300, 0x100, 8, "e", 1, 1)]
    notes = [f"note {i}" for i in range(report.MAX_ROWS + 1)]
    document = json.loads(report.json_text(result(tables, edges, notes)))
    assert document["format"] == report.EXPORT_FORMAT and document["version"] == report.EXPORT_VERSION
    assert document["abi"] == MSVC and document["pointer_size"] == 8 and document["stats"]["runs"] == 3
    assert len(document["tables"]) == len(tables) and len(document["notes"]) == len(notes)
    derived = document["tables"][1]
    assert derived["address"] == "0x200" and derived["class"] == "Derived"
    assert derived["bases"] == [{"class": "Base", "offset": 0, "evidence": "call x"}]
    assert derived["evidence"] == ["store (+45)"] and derived["existing"] == "none" and derived["vptr_offset"] == 0
    assert document["edges"][0] == {"derived": "0x200", "derived_class": "Derived", "base": "0x100",
                                    "base_class": "Base", "offset": 0, "evidence": "constructor/destructor call",
                                    "support": 2}
    assert document["edges"][1]["derived_class"] == ""  # no table at that address
    long_name = report.export_rows(result([plan(0x100, ("x" * 10_000,))]))[0]["class"]
    assert len(long_name) == report.MAX_EXPORT_CHARS and long_name.endswith("...")


def test_csv_export_keeps_the_notes_as_note_rows():
    import csv
    import io

    cap = "stopped after 1 candidate tables (Maximum tables)"
    text = report.csv_text(result([plan(0x100)], notes=[cap, "-1 bad\x00read"]))
    rows = list(csv.reader(io.StringIO(text)))
    assert len(rows) == 4 and rows[1][0] == "0x100"
    notes = [dict(zip(rows[0], row)) for row in rows[2:]]
    assert [n["status"] for n in notes] == [report.NOTE_STATUS] * 2
    assert [n["evidence"] for n in notes] == [cap, "'-1 bad read"]  # plain text, formulas quoted
    assert all(value == "" for n in notes for column, value in n.items() if column not in ("status", "evidence"))


def test_only_cap_or_unread_notes_may_miss_tables():
    informational = [
        "0x140001000 is the start of an Itanium vtable group; its first slot is at 0x140001010",
        "the type Foo::Bar exists; the class structure is kept as it is",
        "the table at 0x1000 has more than 2 slots; only the first 2 are kept",
        "the table at 0x1000 has 9 slots; only the first 4 are kept",
        "2 more tables were clipped",
        "stopped naming functions after 50000",
    ]
    assert not report.notes_may_miss_tables(())
    assert not report.notes_may_miss_tables(informational)
    for cap in ("stopped after 1 candidate tables (Maximum tables)",
                "only 0 of 4 functions that reference tables were read for vptr stores (one per table first, then "
                "by address)",
                "the code map was capped; some code pointers may be missed",
                "the memory to search is larger than 0x100 bytes; the 0x20 bytes at 0x1000 are not searched",
                "a note this version does not know",
                "2 more tables were clipped and 3 tables were not read",
                None):
        assert report.notes_may_miss_tables(informational + [cap]), cap
