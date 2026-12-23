"""plugin: settings, the three commands as background tasks, the per-view guard and the failure paths."""

from __future__ import annotations

import binaryninja as bn
import pytest

from vtable_hunter import bn_adapter as adapter
from vtable_hunter import plugin
from vtable_hunter.core.model import KEPT_OURS

from bnviews import view_from_scenario
from vtfixtures import msvc_pair


@pytest.fixture(autouse=True)
def _fresh_plugin_state():
    plugin._RUNNING.clear()
    plugin._REGISTERED = False
    plugin._register_settings()
    yield
    plugin._RUNNING.clear()


def _key(name: str) -> str:
    return f"vtable_hunter.{name}"


def test_options_from_settings_and_defaults():
    options = plugin.Options.from_settings()
    assert options == plugin.Options()
    settings = bn.Settings()
    settings.set_integer(_key("minConfidence"), 250)
    settings.set_integer(_key("minSlots"), -4)
    settings.set_integer(_key("maxTables"), "lots")  # type: ignore[arg-type]
    settings.set_bool(_key("scanWritable"), True)
    settings.set_bool(_key("showReport"), False)
    options = plugin.Options.from_settings()
    assert (options.min_confidence, options.min_slots, options.max_tables) == (100, 1, 100_000)
    assert options.scan_writable and not options.show_report
    assert options.apply_options() == adapter.ApplyOptions()
    bn.Settings.reset()
    assert plugin.Options.from_settings() == plugin.Options()  # nothing registered: defaults


def test_options_survive_a_broken_settings_api(monkeypatch):
    monkeypatch.setattr(bn.Settings, "get_integer", lambda self, key, resource=None: 1 / 0)
    assert plugin.Options.from_settings().min_confidence == 60


def test_settings_registration_warns_when_refused(monkeypatch):
    bn.Settings.reset()
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    plugin._register_settings()
    assert sum("could not be registered" in t for _l, t, _g in bn.LOG) == len(plugin.SETTINGS)


def test_preview_changes_nothing():
    sc, w = msvc_pair()
    view = view_from_scenario(sc, filename="C:/samples/app.exe")
    task = plugin.find_preview(view)
    assert task.completed and view.mutations == [] and view.undo_groups == 0
    _view, title, contents, plaintext = bn.REPORTS[-1]
    assert title == "VTable Hunter: app.exe (preview)" and "Preview: nothing was changed" in contents
    assert f"| `{w['base']:#x}` |" in contents and "| apply |" in contents
    assert task.result.table_at(w["base"]) is not None and "Preview" in plaintext
    assert any("preview, nothing changed" in t for _l, t, _g in bn.LOG)


def test_apply_types_tables_and_reports():
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    task = plugin.find_apply(view)
    assert task.completed and task.summary.tables == 2 and view.undo_groups == 1
    assert "## Changes" in bn.REPORTS[-1][2] and "| Tables typed | 2 |" in bn.REPORTS[-1][2]
    again = plugin.find_apply(view)
    assert again.completed and {p.status for p in again.result.tables} == {KEPT_OURS}
    assert any("nothing to type" in t for _l, t, _g in bn.LOG)


def test_apply_without_report_notifies_in_the_ui():
    sc, _w = msvc_pair()
    bn.Settings().set_bool(_key("showReport"), False)
    bn.STATE["ui"] = True
    view = view_from_scenario(sc)
    task = plugin.find_apply(view)
    assert task.completed and bn.REPORTS == [] and "Typed 2 virtual tables" in bn.MESSAGES[-1][1]
    task = plugin.find_apply(view)
    assert "No table in" in bn.MESSAGES[-1][1]


def test_headless_runs_show_no_message_boxes():
    sc, _w = msvc_pair()
    bn.Settings().set_bool(_key("showReport"), False)
    plugin.find_apply(view_from_scenario(sc))
    plugin.find_preview(bn.BinaryView(b"\0" * 32))
    assert bn.MESSAGES == [] and any("Typed 2 virtual tables" in t for _l, t, _g in bn.LOG)


def test_type_here():
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    task = plugin.type_here(view, w["derived"])
    assert task.completed and task.summary.tables == 1 and bn.REPORTS[-1][1].endswith(f"{w['derived']:#x}")
    kept = plugin.type_here(view, w["derived"])
    assert kept.completed and kept.summary is None and any("is kept" in t for _l, t, _g in bn.LOG)
    nothing = plugin.type_here(view, w["base"] - 8)
    assert not nothing.completed and any("No virtual table starts" in t for _l, t, _g in bn.LOG)
    bn.Settings().set_bool(_key("showReport"), False)
    quiet = plugin.type_here(view_from_scenario(sc), w["base"])
    assert quiet.completed and any("Typed the table at" in t for _l, t, _g in bn.LOG)
    with pytest.raises(ValueError):
        plugin.type_here(view, None)  # type: ignore[arg-type]


def test_type_here_without_a_table(monkeypatch):
    sc, w = msvc_pair()
    view = view_from_scenario(sc)
    empty = adapter.hunt_view(view)
    monkeypatch.setattr(adapter, "hunt_view", lambda *a, **k: type(empty)())
    task = plugin.type_here(view, w["base"])
    assert not task.completed and any("No virtual table starts" in t for _l, t, _g in bn.LOG)


def test_one_task_per_view():
    view = bn.BinaryView(b"\0" * 32)
    plugin._RUNNING.add(plugin._view_key(view))
    assert plugin.find_preview(view) is None
    assert any("already running" in t for _l, t, _g in bn.LOG)
    plugin._RUNNING.clear()

    class Anonymous:
        file = None

    assert plugin._view_key(Anonymous())[0] == "object" and plugin._file_name(Anonymous()) == "view"


def test_a_failing_start_releases_the_guard(monkeypatch):
    view = bn.BinaryView(b"\0" * 32)
    monkeypatch.setattr(bn.BackgroundTaskThread, "start", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin.find_preview(view)
    assert not plugin._RUNNING
    task = plugin.HuntTask(view, "preview")
    with pytest.raises(ZeroDivisionError):
        plugin._launch(view, task)
    assert task.finished and not plugin._RUNNING  # no started, never-finished task is left in the status bar


def test_a_refused_launch_finishes_its_task(monkeypatch):
    """Constructing a BackgroundTaskThread already lists it as running; a refused launch must end it."""
    view = bn.BinaryView(b"\0" * 32)
    plugin._RUNNING.add(plugin._view_key(view))
    busy = plugin.HuntTask(view, "preview")
    here = plugin.HereTask(view, 0x10)
    assert plugin._launch(view, busy) is None and plugin._launch(view, here) is None
    assert busy.finished and here.finished and not busy.started and not here.started
    plugin._RUNNING.clear()
    unfinishable = plugin.HuntTask(view, "preview")
    plugin._RUNNING.add(plugin._view_key(view))
    monkeypatch.setattr(unfinishable, "finish", lambda: 1 / 0)
    assert plugin._launch(view, unfinishable) is None  # a failing finish is logged, not raised
    assert any("could not finish the task" in t for level, t, _g in bn.LOG if level == "debug")


def test_failures_are_logged_and_reported(monkeypatch):
    sc, _w = msvc_pair()
    view = view_from_scenario(sc)
    bn.STATE["ui"] = True
    monkeypatch.setattr(adapter, "hunt_view", lambda *a, **k: 1 / 0)
    task = plugin.find_apply(view)
    assert not task.completed and not plugin._RUNNING
    assert any("HuntTask failed" in t for level, t, _g in bn.LOG if level == "error")
    assert "nothing was changed" in bn.MESSAGES[-1][1]
    wrapped = plugin._safe(lambda bv: 1 / 0)
    assert wrapped(view) is None and "division by zero" in bn.MESSAGES[-1][1]
    assert plugin._safe_check(lambda bv: 1 / 0)(view) is False


def test_cancelling_the_search_or_the_apply():
    sc, _w = msvc_pair()
    bn.BackgroundTaskThread.cancel_after = 2
    task = plugin.find_apply(view_from_scenario(sc))
    assert not task.completed and any("cancelled; nothing was changed" in t for _l, t, _g in bn.LOG)
    bn.BackgroundTaskThread.cancel_after = None
    view = view_from_scenario(sc)
    task = plugin.HuntTask(view, "apply")
    original = adapter.apply_plan

    def cancelled_apply(bv, result, options, **kwargs):
        return original(bv, result, options, cancelled=lambda: True)

    adapter.apply_plan, saved = cancelled_apply, adapter.apply_plan
    try:
        plugin._launch(view, task)
    finally:
        adapter.apply_plan = saved
    assert not task.completed and task.summary.cancelled and view.user_types == {}
    assert any("every change of this run was reverted" in t for _l, t, _g in bn.LOG)
    here = plugin.HereTask(view, _w["base"])
    adapter.apply_plan = cancelled_apply
    try:
        plugin._launch(view, here)
    finally:
        adapter.apply_plan = saved
    assert not here.completed


def test_task_modes_are_checked():
    with pytest.raises(ValueError):
        plugin.HuntTask(bn.BinaryView(b""), "everything")


def test_commands_and_checks():
    assert [c[1] for c in plugin.COMMANDS] == ["Find VTables (Preview)", "Find and Apply VTables", "Type VTable Here",
                                               "Export VTable Report..."]
    assert plugin._has_view(object()) and not plugin._has_view(None)
    assert plugin._has_address(object(), 4) and not plugin._has_address(object(), True)
    plugin.register()
    plugin.register()
    assert len(bn.PluginCommand.registered) == 4


def test_a_settings_failure_does_not_lose_the_commands(monkeypatch):
    def refuse(self, group, title):
        raise RuntimeError("schema rejected")

    bn.Settings.reset()
    monkeypatch.setattr(bn.Settings, "register_group", refuse)
    plugin.register()
    assert len(bn.PluginCommand.registered) == 4 and plugin._REGISTERED
    assert any("settings could not be registered (schema rejected)" in t for level, t, _g in bn.LOG if level == "warn")
    assert plugin.Options.from_settings() == plugin.Options()  # the defaults are used


def test_export_saves_every_table_and_changes_nothing(tmp_path):
    import csv
    import json

    sc, w = msvc_pair()
    view = view_from_scenario(sc, filename="C:/samples/app.exe")
    target = tmp_path / "out.csv"
    bn.STATE["save_path"] = str(target)
    task = plugin.export_report(view)
    assert task.completed and task.written == 2 and view.mutations == [] and view.undo_groups == 0
    assert bn.SAVE_PROMPTS[-1] == ("Export the VTable Hunter report", plugin.EXPORT_FILTER, "app.exe.vtables.csv")
    rows = list(csv.reader(target.read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 3 and {r[0] for r in rows[1:]} == {f"{w['base']:#x}", f"{w['derived']:#x}"}
    assert b"\r" not in target.read_bytes() and bn.REPORTS == []
    assert any("Exported 2 candidate tables of app.exe" in t for _l, t, _g in bn.LOG)
    as_json = tmp_path / "out.JSON"
    bn.STATE["save_path"] = str(as_json).encode("utf-8")
    assert plugin.export_report(view).completed
    document = json.loads(as_json.read_text(encoding="utf-8"))
    assert document["format"] == "vtable-hunter-report" and len(document["tables"]) == 2


def test_export_cancelled_unwritable_or_without_a_view(tmp_path):
    sc, _w = msvc_pair()
    view = view_from_scenario(sc)
    bn.STATE["save_path"] = None
    assert plugin.export_report(view) is None and not plugin._RUNNING
    bn.STATE["save_path"] = ""
    assert plugin.export_report(view) is None
    bn.STATE["save_path"] = str(tmp_path)  # a directory cannot be written as a file
    bn.STATE["ui"] = True
    task = plugin.export_report(view)
    assert not task.completed and not plugin._RUNNING and "Could not write" in bn.MESSAGES[-1][1]
    with pytest.raises(ValueError):
        plugin.export_report(None)
    plugin._RUNNING.add(plugin._view_key(view))
    bn.STATE["save_path"] = str(tmp_path / "busy.csv")
    assert plugin.export_report(view) is None and not (tmp_path / "busy.csv").exists()


def test_export_failure_keeps_the_previous_file_and_leaves_no_partial_file(tmp_path, monkeypatch):
    import builtins

    sc, _w = msvc_pair()
    view = view_from_scenario(sc, filename="C:/samples/app.exe")
    target = tmp_path / "out.csv"
    target.write_bytes(b"previous report\n")
    bn.STATE["save_path"] = str(target)
    real_open = builtins.open

    class FullDisk:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def write(self, text):
            self.handle.write(text[:7])
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(plugin, "open", lambda *a, **k: FullDisk(real_open(*a, **k)), raising=False)
    task = plugin.export_report(view)
    assert not task.completed and task.written == 0 and not plugin._RUNNING
    assert any("Could not write" in t and "No space left" in t for _l, t, _g in bn.LOG)
    assert target.read_bytes() == b"previous report\n" and sorted(p.name for p in tmp_path.iterdir()) == ["out.csv"]

    def refuse(*args, **kwargs):
        raise OSError(13, "refused")

    monkeypatch.setattr(plugin, "open", refuse, raising=False)  # the temporary file cannot even be opened
    assert not plugin.export_report(view).completed
    assert target.read_bytes() == b"previous report\n" and sorted(p.name for p in tmp_path.iterdir()) == ["out.csv"]
    monkeypatch.undo()
    folder = tmp_path / "folder"
    folder.mkdir()
    bn.STATE["save_path"] = str(folder)  # the rename onto a folder fails
    assert not plugin.export_report(view).completed
    assert sorted(p.name for p in tmp_path.iterdir()) == ["folder", "out.csv"] and not any(folder.iterdir())
    bn.STATE["save_path"] = str(target)
    assert plugin.export_report(view).completed and target.read_bytes().startswith(b"address,end,class")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["folder", "out.csv"]


def test_export_with_capped_work_keeps_the_notes_and_says_at_least(tmp_path, monkeypatch):
    import csv

    sc, _w = msvc_pair()
    view = view_from_scenario(sc, filename="C:/samples/app.exe")
    target = tmp_path / "out.csv"
    bn.STATE["save_path"] = str(target)
    monkeypatch.setattr(adapter, "MAX_WALK_FUNCTIONS", 0)
    task = plugin.export_report(view)
    assert task.completed and task.written == 2 and task.result.notes
    rows = list(csv.reader(target.read_text(encoding="utf-8").splitlines()))
    notes = [dict(zip(rows[0], row)) for row in rows[1:] if row[rows[0].index("status")] == "note"]
    assert len(notes) == len(task.result.notes) and len(rows) == 3 + len(notes)
    assert any(n["evidence"].startswith("only 0 of ") for n in notes)
    message = [t for _l, t, _g in bn.LOG if t.startswith("Exported")][-1]
    assert message.startswith("Exported at least 2 candidate tables of app.exe")
    assert f"with {len(task.result.notes)} notes" in message


def test_export_with_only_informational_notes_gives_the_exact_count(tmp_path):
    from test_adapter import struct_type

    sc, _w = msvc_pair()
    view = view_from_scenario(sc, filename="C:/samples/app.exe")
    view.define_user_type(["class_140101008"], struct_type((0, "x")))  # the class type the base table maps to
    target = tmp_path / "out.csv"
    bn.STATE["save_path"] = str(target)
    task = plugin.export_report(view)
    assert task.completed and task.written == 2
    assert task.result.notes == ("the type class_140101008 exists; the class structure is kept as it is",)
    message = [t for _l, t, _g in bn.LOG if t.startswith("Exported")][-1]
    assert message == (f"Exported 2 candidate tables of app.exe to {target} with 1 note (listed in the file) "
                       "(nothing in the view was changed).")


def test_export_keeps_the_mode_of_the_file_or_uses_the_umask(tmp_path, monkeypatch):
    import os
    import stat

    sc, _w = msvc_pair()
    view = view_from_scenario(sc, filename="C:/samples/app.exe")
    modes = []
    masks = []
    real_chmod = os.chmod

    def chmod(path, mode):
        modes.append((os.path.basename(path).endswith(".partial"), mode))
        real_chmod(path, mode | stat.S_IWRITE)  # Windows knows only the read-only bit: keep the file writable

    def umask(mask):
        masks.append(mask)
        return 0o027

    monkeypatch.setattr(plugin, "_POSIX_MODES", True)
    monkeypatch.setattr(os, "chmod", chmod)
    monkeypatch.setattr(os, "umask", umask)
    target = tmp_path / "new.csv"
    bn.STATE["save_path"] = str(target)
    assert plugin.export_report(view).completed and target.read_bytes().startswith(b"address,")
    assert modes == [(True, 0o666 & ~0o027)] and masks == [0o077, 0o027]  # the umask is read and put back
    existing_mode = stat.S_IMODE(os.stat(target).st_mode)
    assert plugin.export_report(view).completed
    assert modes[1:] == [(True, existing_mode)] and len(masks) == 2  # an existing file keeps its mode
    monkeypatch.setattr(plugin, "_POSIX_MODES", False)
    assert plugin.export_report(view).completed and len(modes) == 2  # Windows: no chmod


@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX permission bits")
def test_export_on_posix_keeps_permission_bits(tmp_path):
    import os
    import stat

    sc, _w = msvc_pair()
    view = view_from_scenario(sc, filename="C:/samples/app.exe")
    shared = tmp_path / "shared.csv"
    shared.write_text("old\n")
    os.chmod(shared, 0o644)
    bn.STATE["save_path"] = str(shared)
    assert plugin.export_report(view).completed
    assert stat.S_IMODE(os.stat(shared).st_mode) == 0o644 and shared.read_bytes().startswith(b"address,")
    mask = os.umask(0o022)
    try:
        fresh = tmp_path / "fresh.csv"
        bn.STATE["save_path"] = str(fresh)
        assert plugin.export_report(view).completed
        assert stat.S_IMODE(os.stat(fresh).st_mode) == 0o644
    finally:
        os.umask(mask)


def test_export_writes_through_a_symbolic_link(tmp_path):
    import os

    sc, _w = msvc_pair()
    view = view_from_scenario(sc, filename="C:/samples/app.exe")
    folder = tmp_path / "shared"
    folder.mkdir()
    real = folder / "report.csv"
    real.write_bytes(b"old\n")
    link = tmp_path / "link.csv"
    try:
        os.symlink(real, link)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links cannot be created here")
    bn.STATE["save_path"] = str(link)
    assert plugin.export_report(view).completed
    assert link.is_symlink() and real.read_bytes().startswith(b"address,")
    assert sorted(p.name for p in folder.iterdir()) == ["report.csv"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["link.csv", "shared"]
