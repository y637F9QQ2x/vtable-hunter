"""Plugin registration (commands, settings) and the command implementations.

Every command runs as a cancellable background task, and only one task runs
per view at a time.  Find and Apply VTables and Type VTable Here write all
their changes in one undo step; cancelling reverts them.
"""

from __future__ import annotations

import functools
import json
import os
import stat
import tempfile
import threading
import traceback
from dataclasses import dataclass
from typing import Callable, Optional, Set, Tuple

import binaryninja as bn

from . import bn_adapter as adapter
from .core.errors import AnalysisCancelled, ParseError
from .core.model import HuntResult
from .core.report import csv_text, json_text, markdown, notes_may_miss_tables, plaintext

__all__ = ["COMMANDS", "ExportTask", "HereTask", "HuntTask", "MENU", "Options", "SETTINGS", "SETTINGS_GROUP",
           "register"]

#: The file types Export VTable Report offers (a name ending in .json is written as JSON, anything else as CSV).
EXPORT_FILTER = "CSV (*.csv);;JSON (*.json)"

MENU = "VTable Hunter"
SETTINGS_GROUP = "vtable_hunter"

_REGISTERED = False
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("minConfidence", {
        "title": "Minimum confidence",
        "type": "number",
        "default": 60,
        "minValue": 0,
        "maxValue": 100,
        "description": ("Find and Apply VTables types a table only when its score (0 to 100, from vptr stores, "
                        "references, symbols, headers and slots) is at least this."),
    }),
    ("minSlots", {
        "title": "Minimum slots without a constructor",
        "type": "number",
        "default": 2,
        "minValue": 1,
        "maxValue": 64,
        "description": ("A table with fewer slots is only typed when code stores its address (a constructor) or a "
                        "symbol names it."),
    }),
    ("scanWritable", {
        "title": "Search writable data",
        "type": "boolean",
        "default": False,
        "description": ("Also search writable data sections such as .data (read-only data and RELRO sections are "
                        "always searched). Tables found there score lower."),
    }),
    ("createFunctions", {
        "title": "Create functions at slot targets",
        "type": "boolean",
        "default": True,
        "description": "Create a function at each slot of a typed table that points to code analysis has not found.",
    }),
    ("nameFunctions", {
        "title": "Name virtual functions",
        "type": "boolean",
        "default": True,
        "description": ("Name default-named slot functions (sub_...) Class::vfunc_N after the base-most class whose "
                        "table holds them at that index. Functions shared by unrelated tables are not named."),
    }),
    ("commentTables", {
        "title": "Comment tables",
        "type": "boolean",
        "default": True,
        "description": "Comment each typed table with its class, base classes and evidence ([vtable-hunter] lines).",
    }),
    ("tagTables", {
        "title": "Tag tables",
        "type": "boolean",
        "default": True,
        "description": "Tag each typed table with the VTable Hunter tag type.",
    }),
    ("maxTables", {
        "title": "Maximum tables",
        "type": "number",
        "default": 100000,
        "minValue": 1,
        "maxValue": 1000000,
        "description": "Stop after this many candidate tables.",
    }),
    ("showReport", {
        "title": "Show report after applying",
        "type": "boolean",
        "default": True,
        "description": "Show the Markdown report after Find and Apply VTables and Type VTable Here.",
        "ignore": ["SettingsProjectScope", "SettingsResourceScope"],
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


def _clamp(value: object, low: int, high: int, default: int) -> int:
    try:
        number = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(high, number))


@dataclass(frozen=True)
class Options:
    min_confidence: int = 60
    min_slots: int = 2
    scan_writable: bool = False
    create_functions: bool = True
    name_functions: bool = True
    comment_tables: bool = True
    tag_tables: bool = True
    max_tables: int = 100_000
    show_report: bool = True

    @classmethod
    def from_settings(cls, bv=None) -> "Options":
        settings = bn.Settings()

        def read(name: str, getter: str):
            try:
                if not settings.contains(_key(name)):
                    return _DEFAULTS[name]
                return getattr(settings, getter)(_key(name), bv)
            except Exception:  # API differences: fall back to the default
                return _DEFAULTS[name]

        return cls(min_confidence=_clamp(read("minConfidence", "get_integer"), 0, 100, 60),
                   min_slots=_clamp(read("minSlots", "get_integer"), 1, 64, 2),
                   scan_writable=bool(read("scanWritable", "get_bool")),
                   create_functions=bool(read("createFunctions", "get_bool")),
                   name_functions=bool(read("nameFunctions", "get_bool")),
                   comment_tables=bool(read("commentTables", "get_bool")),
                   tag_tables=bool(read("tagTables", "get_bool")),
                   max_tables=_clamp(read("maxTables", "get_integer"), 1, 1_000_000, 100_000),
                   show_report=bool(read("showReport", "get_bool")))

    def apply_options(self) -> adapter.ApplyOptions:
        return adapter.ApplyOptions(create_functions=self.create_functions, name_functions=self.name_functions,
                                    comment_tables=self.comment_tables, tag_tables=self.tag_tables)


def _file_name(bv) -> str:
    raw = str(getattr(getattr(bv, "file", None), "filename", "") or "view")
    return raw.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


def _view_key(bv) -> object:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _finish(task: "_Task") -> None:
    """End a task that will never run: constructing it already listed it among Binary Ninja's running tasks."""
    try:
        task.finish()
    except Exception as exc:  # finishing is best effort; the caller reports the real problem
        adapter.log("debug", f"could not finish the task: {exc}")


def _launch(bv, task: "_Task") -> Optional["_Task"]:
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        _finish(task)
        _notify(f"{MENU} is already running on {_file_name(bv)}. Wait for it to finish (or cancel it in the status "
                "bar) and try again.", level="warn")
        return None
    task.guard = key
    try:
        task.start()
    except Exception:
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        _finish(task)
        raise
    return task


class _Task(bn.BackgroundTaskThread):
    """A cancellable background task that reports failures and releases the per-view guard."""

    def __init__(self, bv, label: str, options: Optional[Options] = None) -> None:
        super().__init__(f"{MENU}: {label}", True)
        self.bv = bv
        self.options = options or Options.from_settings(bv)
        self.guard: Optional[object] = None
        self.completed = False
        self.result: Optional[HuntResult] = None
        self.summary: Optional[adapter.ApplySummary] = None

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self._run()
        except AnalysisCancelled:
            adapter.log("warn", "cancelled; nothing was changed")
        except Exception:
            adapter.log("error", f"{type(self).__name__} failed:\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, "The command failed and nothing was changed; the details are in the log.",
                                     error=True)
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _apply(self, result: HuntResult) -> Optional[adapter.ApplySummary]:
        summary = self.summary = adapter.apply_plan(self.bv, result, self.options.apply_options(),
                                                    progress=self._progress, cancelled=self._cancelled)
        if summary.cancelled:
            _notify("Cancelled; every change of this run was reverted.", level="warn")
            return None
        return summary

    def _report(self, result: HuntResult, title: str, summary: Optional[adapter.ApplySummary], *,
                preview: bool = False, always: bool = False) -> None:
        rows = summary.rows() if summary is not None else ()
        if preview or always or self.options.show_report:
            adapter.show_report(self.bv, title, markdown(result, title, rows, preview=preview),
                                plaintext(result, title, rows, preview=preview))


class HuntTask(_Task):
    """Find the tables of the view; ``mode`` ``preview`` only reports, ``apply`` also types them."""

    MODES = ("preview", "apply")

    def __init__(self, bv, mode: str = "preview", options: Optional[Options] = None) -> None:
        if mode not in self.MODES:
            raise ValueError(f"unknown mode {mode!r}")
        super().__init__(bv, "finding virtual tables", options)
        self.mode = mode

    def _run(self) -> None:
        options = self.options
        result = self.result = adapter.hunt_view(
            self.bv, min_confidence=options.min_confidence, min_slots=options.min_slots,
            max_tables=options.max_tables, scan_writable=options.scan_writable, progress=self._progress,
            cancelled=self._cancelled)
        name = _file_name(self.bv)
        writing = result.writing
        line = (f"{name}: {len(result.tables)} candidate tables, {len(writing)} at or above confidence "
                f"{options.min_confidence}, {len(result.edges)} hierarchy edges")
        if self.mode == "preview":
            adapter.log("info", line + " (preview, nothing changed)")
            self._report(result, f"{MENU}: {name} (preview)", None, preview=True)
            self.completed = True
            return
        if not writing:
            adapter.log("info", line + "; nothing to type")
            if options.show_report:
                self._report(result, f"{MENU}: {name}", None)
            else:
                _notify(f"No table in {name} is ready to type (see Find VTables (Preview)); nothing was changed.")
            self.completed = True
            return
        summary = self._apply(result)
        if summary is None:
            return
        adapter.log("info", f"{line}; typed {summary.tables} tables, named {summary.functions_named} functions, "
                            f"{summary.errors} errors")
        if options.show_report:
            self._report(result, f"{MENU}: {name}", summary)
        else:
            _notify(f"Typed {summary.tables} virtual tables in {name}; Undo reverts them.")
        self.completed = True


class HereTask(_Task):
    """Type the table that starts at ``address`` (lenient: no threshold, one slot is enough)."""

    def __init__(self, bv, address: int, options: Optional[Options] = None) -> None:
        super().__init__(bv, "typing a virtual table", options)
        self.address = address

    def _run(self) -> None:
        try:
            result = self.result = adapter.hunt_view(self.bv, explicit_start=self.address, progress=self._progress,
                                                     cancelled=self._cancelled)
        except ParseError as exc:
            _notify(f"No virtual table starts at {self.address:#x}: {exc.message}", level="warn")
            return
        title = f"{MENU}: table at {self.address:#x}"
        plan = result.tables[0] if result.tables else None
        if plan is None:
            _notify(f"No virtual table starts at {self.address:#x}.", level="warn")
            return
        if not plan.writes:
            _notify(f"The table at {plan.address:#x} is kept ({plan.status}); nothing was changed.", level="warn")
            self._report(result, title, None)
            self.completed = True
            return
        summary = self._apply(result)
        if summary is None:
            return
        if self.options.show_report:
            self._report(result, title, summary)
        else:
            _notify(f"Typed the table at {plan.address:#x} as {'::'.join(plan.type_name)}.")
        self.completed = True


class ExportTask(_Task):
    """Find every table, as the preview does, and save the full result to ``path`` (CSV, or JSON for .json)."""

    def __init__(self, bv, path: str, options: Optional[Options] = None) -> None:
        super().__init__(bv, "exporting the virtual table report", options)
        self.path = path
        self.written = 0

    def _run(self) -> None:
        options = self.options
        result = self.result = adapter.hunt_view(
            self.bv, min_confidence=options.min_confidence, min_slots=options.min_slots,
            max_tables=options.max_tables, scan_writable=options.scan_writable, progress=self._progress,
            cancelled=self._cancelled)
        text = json_text(result) if self.path.lower().endswith(".json") else csv_text(result)
        self._progress("Writing the report")
        try:
            _write_report(self.path, text)
        except OSError as exc:
            _notify(f"Could not write {self.path}: {exc}", level="error")
            return
        self.written = len(result.tables)
        count = len(result.tables)
        noted = f"{len(result.notes)} note{'' if len(result.notes) == 1 else 's'}"
        if notes_may_miss_tables(result.notes):
            # a note says what was capped or could not be read, so more tables may exist than were found
            found = (f"at least {count} candidate tables of {_file_name(self.bv)} to {self.path} with "
                     f"{noted} (caps and unread data, listed in the file)")
        elif result.notes:
            # informational notes only (a slot clip, a kept user type): the number of tables is exact
            found = (f"{count} candidate tables of {_file_name(self.bv)} to {self.path} with {noted} "
                     "(listed in the file)")
        else:
            found = f"{count} candidate tables of {_file_name(self.bv)} to {self.path}"
        _notify(f"Exported {found} (nothing in the view was changed).")
        self.completed = True


def _remove_own_partial(partial: str) -> None:
    """Delete ``partial``, the temporary file :func:`_write_report` created itself (never the user's file)."""
    try:
        os.remove(partial)
    except OSError:
        pass


#: Whether exported files get POSIX permission bits (not on Windows).
_POSIX_MODES = os.name != "nt"


def _report_mode(path: str) -> int:
    """The permission bits for the report at ``path``: an existing file's, else ``0o666`` less the umask."""
    try:
        return stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        pass
    # the umask can only be read by setting it; the most restrictive value is set meanwhile, so a file another
    # thread creates in that moment is never more open than it should be
    mask = os.umask(0o077)
    os.umask(mask)
    return 0o666 & ~mask


def _write_report(path: str, text: str) -> None:
    """Write ``text`` to ``path`` through a new temporary file beside it, so a failed write keeps the old file.

    A symbolic link is written through (its target is replaced, not the
    link), and on POSIX the file keeps the mode an existing file had, or a new
    one gets ``0o666`` less the umask, as a plain ``open(path, "w")`` would.
    """
    path = os.path.realpath(path)
    fd, partial = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".partial",
                                   dir=os.path.dirname(path) or ".")
    opened = False
    try:
        with open(fd, "w", encoding="utf-8", newline="") as handle:
            opened = True
            handle.write(text)
        if _POSIX_MODES:  # mkstemp makes the file 0o600; Windows has only a read-only bit, left as it is
            os.chmod(partial, _report_mode(path))
        os.replace(partial, path)
    except BaseException:
        if not opened:
            try:
                os.close(fd)
            except OSError:
                pass
        _remove_own_partial(partial)
        raise


# --------------------------------------------------------------------------- commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


def find_preview(bv) -> Optional[HuntTask]:
    """Command: find and score every table and report them, changing nothing."""
    return _launch(bv, HuntTask(bv, "preview"))  # type: ignore[return-value]


def find_apply(bv) -> Optional[HuntTask]:
    """Command: find every table and type those at or above the minimum confidence."""
    return _launch(bv, HuntTask(bv, "apply"))  # type: ignore[return-value]


def type_here(bv, address: int) -> Optional[HereTask]:
    """Command: type the table that starts at the current address."""
    if bv is None or not isinstance(address, int) or isinstance(address, bool):
        raise ValueError("Type VTable Here needs a view and an address")
    return _launch(bv, HereTask(bv, address))  # type: ignore[return-value]


def export_report(bv) -> Optional[ExportTask]:
    """Command: ask for a file, then find every table and save all of them there (no change to the view)."""
    if bv is None:
        raise ValueError("Export VTable Report needs a view")
    default = f"{_file_name(bv)}.vtables.csv"
    path = bn.get_save_filename_input("Export the VTable Hunter report", EXPORT_FILTER, default)
    if isinstance(path, bytes):
        path = path.decode("utf-8", "replace")
    if not path:
        return None
    return _launch(bv, ExportTask(bv, str(path)))  # type: ignore[return-value]


def _has_view(bv) -> bool:
    return bv is not None


def _has_address(bv, address) -> bool:
    return bv is not None and isinstance(address, int) and not isinstance(address, bool)


COMMANDS = (
    ("register", "Find VTables (Preview)", "Find and score C++ virtual tables without RTTI; report only, no changes",
     find_preview, _has_view),
    ("register", "Find and Apply VTables",
     "Find C++ virtual tables without RTTI and type those at or above the minimum confidence", find_apply, _has_view),
    ("register_for_address", "Type VTable Here", "Type the virtual table that starts at this address",
     type_here, _has_address),
    ("register", "Export VTable Report...",
     "Find and score C++ virtual tables and save every table to a CSV or JSON file; no changes", export_report,
     _has_view),
)


def register() -> None:
    """Register the settings and commands once; later calls do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({exc}); their defaults are used")
    for method, name, description, action, check in COMMANDS:
        getattr(bn.PluginCommand, method)(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))
