"""Markdown and plain-text reports, and the ``[vtable-hunter]`` comment lines.

Every name in a report comes from the binary, so it is clipped
(``MAX_NAME_CHARS``) and escaped for Markdown (pipes, backticks, emphasis
and link characters, angle brackets, newlines and control characters).
Reports list at most ``MAX_ROWS`` tables and ``MAX_ROWS`` edges and say when
more exist.  The exports (:func:`csv_text`, :func:`json_text`) list every
table, edge and note.
"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Dict, Iterable, List, Sequence, Tuple

from .model import (APPLY, BELOW, FILL, KEPT_OURS, KEPT_TYPED, KEPT_USER, SHARED, TOO_SHORT, HuntResult, TablePlan)

__all__ = ["COMMENT_PREFIX", "CSV_COLUMNS", "EXPORT_FORMAT", "EXPORT_VERSION", "MAX_EXPORT_CHARS", "MAX_NAME_CHARS",
           "MAX_ROWS", "NOTE_STATUS", "REPORT_TRUNCATED", "comment_lines", "csv_text", "export_rows", "json_text", "markdown",
           "md_escape", "merge_comment", "name_text", "notes_may_miss_tables", "plaintext", "strip_comment",
           "summary_lines"]

COMMENT_PREFIX = "[vtable-hunter]"
MAX_NAME_CHARS = 120
MAX_ROWS = 2000
MAX_COMMENT_LINE = 240
REPORT_TRUNCATED = "more rows are not listed"
#: The ``format`` and ``version`` of the JSON export.
EXPORT_FORMAT = "vtable-hunter-report"
EXPORT_VERSION = 1
#: Longest text of one exported name or evidence item (names come from the binary).
MAX_EXPORT_CHARS = 4096
CSV_COLUMNS = ("address", "end", "class", "type", "slots", "confidence", "status", "existing", "section",
               "vptr_offset", "anchor", "bases", "evidence")
#: The ``status`` of a CSV row that carries a note (a cap or a failed read) instead of a table.
NOTE_STATUS = "note"
#: Notes that only describe what was found, so the number of tables is exact (every other note may
#: report a cap or unread data).  Each pattern matches one note text of scan.py, hunt.py or plan.py.
_INFO_NOTES = tuple(re.compile(pattern, re.DOTALL) for pattern in (
    r"0x[0-9a-f]+ is the start of an Itanium vtable group; its first slot is at 0x[0-9a-f]+",
    r"the type .* exists; the class structure is kept as it is",
    r"the table at 0x[0-9a-f]+ has (more than )?[0-9]+ slots; only the first [0-9]+ are kept",
    r"[0-9]+ more tables were clipped",
    r"stopped naming functions after [0-9]+",
))
#: A CSV cell starting with one of these is a formula in spreadsheet programs.
_FORMULA_START = ("=", "+", "-", "@")

_STATUS_LABELS = (
    (APPLY, "to type (apply)"), (FILL, "to fill (empty *::VTable)"), (BELOW, "below the minimum confidence"),
    (TOO_SHORT, "too short"), (KEPT_TYPED, "kept (already typed)"), (KEPT_USER, "kept (user type)"),
    (KEPT_OURS, "kept (typed by an earlier run)"), (SHARED, "share a filled type"),
)


def _plain(text: object, limit: int = MAX_NAME_CHARS) -> str:
    """One line of printable text, clipped to ``limit`` characters."""
    raw = str(text)[:max(limit * 4, 64)]
    cleaned = "".join(char if char.isprintable() else " " for char in raw)
    cleaned = " ".join(cleaned.split())
    return cleaned if len(cleaned) <= limit else cleaned[:limit - 3] + "..."


def md_escape(text: object, limit: int = MAX_NAME_CHARS) -> str:
    """``text`` as one line of literal Markdown (table-cell safe)."""
    out = []
    for char in _plain(text, limit):
        if char in "\\|*_[]#":
            out.append("\\" + char)
        elif char == "`":
            out.append("'")
        elif char == "<":
            out.append("&lt;")
        elif char == ">":
            out.append("&gt;")
        elif char == "&":
            out.append("&amp;")
        else:
            out.append(char)
    return "".join(out)


def name_text(components: Sequence[str], limit: int = MAX_NAME_CHARS) -> str:
    return _plain("::".join(components), limit) if components else "-"


def comment_lines(plan: TablePlan) -> List[str]:
    """The comment lines (without the prefix) for a typed table."""
    lines = [f"{name_text(plan.class_name)} virtual table, {len(plan.slots)} slots, confidence {plan.confidence}"]
    if plan.vptr_offset:
        lines.append(f"secondary vptr at +{plan.vptr_offset:#x} of {name_text(plan.class_name)}")
    for base, offset, evidence in plan.bases[:8]:
        lines.append(f"derives from {name_text(base)} at +{offset:#x} ({_plain(evidence, 80)})")
    if plan.evidence:
        lines.append("evidence: " + "; ".join(_plain(item, 80) for item in plan.evidence[:5]))
    return [_plain(line, MAX_COMMENT_LINE) for line in lines]


def strip_comment(text: str) -> str:
    """``text`` without the ``[vtable-hunter]`` lines (other text is kept)."""
    if not isinstance(text, str):
        return ""
    kept = [line for line in text.split("\n") if not line.startswith(COMMENT_PREFIX)]
    return "\n".join(kept).strip("\n")


def merge_comment(existing: str, lines: Iterable[str]) -> str:
    """``existing`` with its ``[vtable-hunter]`` lines replaced by ``lines``."""
    base = strip_comment(existing or "")
    added = [f"{COMMENT_PREFIX} {_plain(line, MAX_COMMENT_LINE)}" for line in lines]
    if not added:
        return base
    return (base + "\n" if base else "") + "\n".join(added)


def _counts(result: HuntResult) -> Dict[str, int]:
    counts = {status: 0 for status, _label in _STATUS_LABELS}
    for plan in result.tables:
        counts[plan.status] = counts.get(plan.status, 0) + 1
    return counts


def summary_lines(result: HuntResult, *, preview: bool) -> List[str]:
    stats = result.stats
    counts = _counts(result)
    lines = [
        f"Searched {stats.get('ranges', 0)} data ranges ({stats.get('scanned_bytes', 0):,} bytes) with "
        f"{stats.get('functions', 0):,} known functions ({result.abi.upper()} layout).",
        f"Runs of code pointers: {stats.get('runs', 0)}; candidate tables: {len(result.tables)}.",
        "Tables: " + ", ".join(f"{counts.get(status, 0)} {label}" for status, label in _STATUS_LABELS) + ".",
        f"Empty or unresolved *::VTable types referenced by tables: before {stats.get('empty_vtable_before', 0)}, "
        f"after {'applying ' if preview else ''}{stats.get('empty_vtable_after', 0)}.",
        f"Classes: {len(result.classes)}; hierarchy edges: {len(result.edges)}; functions to create: "
        f"{len(result.functions_to_create)}; functions to name: {len(result.function_names)}.",
    ]
    return lines


def _explanation(result: HuntResult) -> str:
    if result.tables:
        return ""
    if not result.stats.get("functions", 0):
        return ("Binary Ninja has found no functions yet, so no value can be recognized as code. Run this again "
                "after the initial analysis finishes.")
    return ("No runs of code pointers that could be virtual tables were found in the searched data sections "
            "(turn on Search writable data to include writable sections).")


def _class_of(result: HuntResult) -> Dict[int, Tuple[str, ...]]:
    return {plan.address: plan.class_name for plan in result.tables}


def markdown(result: HuntResult, title: str, applied: Sequence[Tuple[str, str]] = (), *,
             preview: bool = False) -> str:
    out: List[str] = [f"# {md_escape(title, 200)}", ""]
    if preview:
        out += ["Preview: nothing was changed. Find and Apply VTables types the tables marked apply or fill.", ""]
    out += [f"* {md_escape(line, 400)}" for line in summary_lines(result, preview=preview)]
    explanation = _explanation(result)
    if explanation:
        out += ["", md_escape(explanation, 400)]
    if applied:
        out += ["", "## Changes", "", "| Change | Count |", "| --- | --- |"]
        out += [f"| {md_escape(label, 100)} | {md_escape(value, 40)} |" for label, value in applied]
    if result.tables:
        out += ["", "## Tables", "", "| Address | Class | Slots | Confidence | Status | Base | Evidence |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        for plan in result.tables[:MAX_ROWS]:
            base = "; ".join(f"{name_text(b)} +{o:#x}" for b, o, _e in plan.bases[:3]) or "-"
            evidence = "; ".join(plan.evidence[:4]) or "-"
            out.append(f"| `{plan.address:#x}` | {md_escape(name_text(plan.class_name))} | {len(plan.slots)} | "
                       f"{plan.confidence} | {md_escape(plan.status, 40)} | {md_escape(base, 160)} | "
                       f"{md_escape(evidence, 300)} |")
        if len(result.tables) > MAX_ROWS:
            out += ["", f"{len(result.tables) - MAX_ROWS} {REPORT_TRUNCATED}."]
    if result.edges:
        classes = _class_of(result)
        out += ["", "## Hierarchy", "", "| Derived | Base | Offset | Evidence |", "| --- | --- | --- | --- |"]
        for edge in result.edges[:MAX_ROWS]:
            out.append(f"| {md_escape(name_text(classes.get(edge.derived, ())))} (`{edge.derived:#x}`) | "
                       f"{md_escape(name_text(classes.get(edge.base, ())))} (`{edge.base:#x}`) | +{edge.offset:#x} | "
                       f"{md_escape(edge.evidence, 80)} ({edge.support}) |")
        if len(result.edges) > MAX_ROWS:
            out += ["", f"{len(result.edges) - MAX_ROWS} {REPORT_TRUNCATED}."]
    if result.notes:
        out += ["", "## Notes", ""]
        out += [f"* {md_escape(note, 300)}" for note in result.notes[:MAX_ROWS]]
        if len(result.notes) > MAX_ROWS:
            out.append(f"* {len(result.notes) - MAX_ROWS} {REPORT_TRUNCATED}.")
    return "\n".join(out) + "\n"


def plaintext(result: HuntResult, title: str, applied: Sequence[Tuple[str, str]] = (), *,
              preview: bool = False) -> str:
    out: List[str] = [_plain(title, 200), ""]
    if preview:
        out += ["Preview: nothing was changed.", ""]
    out += summary_lines(result, preview=preview)
    explanation = _explanation(result)
    if explanation:
        out += ["", explanation]
    if applied:
        out += ["", "Changes:"] + [f"  {_plain(label, 100)}: {_plain(value, 40)}" for label, value in applied]
    if result.tables:
        out += ["", "Tables:"]
        for plan in result.tables[:MAX_ROWS]:
            out.append(f"  {plan.address:#x}  {name_text(plan.class_name)}  slots={len(plan.slots)}  "
                       f"confidence={plan.confidence}  {plan.status}")
        if len(result.tables) > MAX_ROWS:
            out.append(f"  {len(result.tables) - MAX_ROWS} {REPORT_TRUNCATED}")
    if result.edges:
        classes = _class_of(result)
        out += ["", "Hierarchy:"]
        for edge in result.edges[:MAX_ROWS]:
            out.append(f"  {name_text(classes.get(edge.derived, ()))} -> {name_text(classes.get(edge.base, ()))} "
                       f"at +{edge.offset:#x} ({_plain(edge.evidence, 80)})")
        if len(result.edges) > MAX_ROWS:
            out.append(f"  {len(result.edges) - MAX_ROWS} {REPORT_TRUNCATED}")
    if result.notes:
        out += ["", "Notes:"] + [f"  {_plain(note, 300)}" for note in result.notes[:MAX_ROWS]]
        if len(result.notes) > MAX_ROWS:
            out.append(f"  {len(result.notes) - MAX_ROWS} {REPORT_TRUNCATED}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- full exports


def _text(value: object) -> str:
    return _plain(value, MAX_EXPORT_CHARS)


def _name(components: Sequence[str]) -> str:
    return name_text(components, MAX_EXPORT_CHARS) if components else ""


def export_rows(result: HuntResult) -> List[Dict[str, object]]:
    """One record per table (every table, in the order of the report), with plain-text names."""
    rows: List[Dict[str, object]] = []
    for plan in result.tables:
        rows.append({
            "address": f"{plan.address:#x}",
            "end": f"{plan.end:#x}",
            "class": _name(plan.class_name),
            "type": _name(plan.type_name),
            "slots": len(plan.slots),
            "confidence": plan.confidence,
            "status": plan.status,
            "existing": plan.existing,
            "section": _text(plan.section),
            "vptr_offset": plan.vptr_offset,
            "anchor": _text(plan.anchor),
            "bases": [{"class": _name(base), "offset": offset, "evidence": _text(evidence)}
                      for base, offset, evidence in plan.bases],
            "evidence": [_text(item) for item in plan.evidence],
        })
    return rows


def _cell(value: object) -> object:
    """A CSV cell: numbers as they are, text that a spreadsheet would run as a formula quoted with ``'``."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    text = str(value)
    return "'" + text if text.startswith(_FORMULA_START) else text


def notes_may_miss_tables(notes: Iterable[object]) -> bool:
    """Whether a note may report a cap or unread data (so more tables may exist than were found).

    Notes that only describe a found table (a slot clip, an Itanium group
    start, a kept user type, a naming cap) do not; an unknown note does.
    """
    return any(not (isinstance(note, str) and any(p.fullmatch(note) for p in _INFO_NOTES)) for note in notes)


def csv_text(result: HuntResult) -> str:
    """Every table as one CSV row (:data:`CSV_COLUMNS`; bases and evidence joined with ``; ``).

    Each note follows as a row with status ``note``, its text in ``evidence``
    and the other cells empty, so caps and failed reads are not lost.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for plan, row in zip(result.tables, export_rows(result)):
        row["bases"] = "; ".join(f"{_name(base)} +{offset:#x} ({_text(evidence)})"
                                 for base, offset, evidence in plan.bases)
        row["evidence"] = "; ".join(_text(item) for item in plan.evidence)
        writer.writerow([_cell(row[column]) for column in CSV_COLUMNS])
    for note in result.notes:
        cells = {"status": NOTE_STATUS, "evidence": _text(note)}
        writer.writerow([_cell(cells.get(column, "")) for column in CSV_COLUMNS])
    return buffer.getvalue()


def json_text(result: HuntResult) -> str:
    """Every table, hierarchy edge and note, with the statistics, as one JSON document."""
    classes = _class_of(result)
    document = {
        "format": EXPORT_FORMAT,
        "version": EXPORT_VERSION,
        "abi": result.abi,
        "pointer_size": result.ptrsize,
        "stats": {str(key): value for key, value in sorted(result.stats.items())},
        "tables": export_rows(result),
        "edges": [{"derived": f"{edge.derived:#x}", "derived_class": _name(classes.get(edge.derived, ())),
                   "base": f"{edge.base:#x}", "base_class": _name(classes.get(edge.base, ())),
                   "offset": edge.offset, "evidence": _text(edge.evidence), "support": edge.support}
                  for edge in result.edges],
        "notes": [_text(note) for note in result.notes],
    }
    return json.dumps(document, indent=2) + "\n"
