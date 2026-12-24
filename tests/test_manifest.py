"""plugin.json must satisfy the Binary Ninja extension-repository rules, and the repository the suite's layout."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VALID_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)(\.(0|[1-9]\d*))?$")
SERVER_VERSION_RE = re.compile(r"^v?(\d+)([.-](\d+))?([.-](\d+))?$")
INSTALL = "Install via the Extension Manager (Plugins > Manage Extensions)."
MIT_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
#: Claims of superiority that the README and the long description must not make.
BOASTS = re.compile(r"\b(?:the first|the only|best|better than|faster|superior|state[- ]of[- ]the[- ]art)\b", re.I)
#: The long dash and the en dash, which no shipped text may contain.
DASHES = (chr(0x2014), chr(0x2013))


def _no_duplicates(pairs):
    keys = [k for k, _v in pairs]
    assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
    return dict(pairs)


@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)


def _readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, key
        assert isinstance(manifest[key], kind) and not isinstance(manifest[key], bool), key
    assert set(manifest) == set(REQUIRED)


def test_metadata_values(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]
    assert manifest["type"] == ["helper"] and set(manifest["type"]) <= VALID_TYPES
    assert manifest["platforms"] == ["Darwin", "Linux", "Windows"]
    assert manifest["installinstructions"] == {platform: INSTALL for platform in manifest["platforms"]}
    assert manifest["dependencies"] == {}
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert manifest["author"] == "Kazuma Matsumoto"


def test_long_description(manifest):
    long = manifest["longdescription"]
    assert "## Features" in long and "## Usage" in long and len(long) < 4000
    from vtable_hunter import plugin

    assert "Settings > VTable Hunter" in long
    for _method, name, *_rest in plugin.COMMANDS:
        assert f"Plugins > VTable Hunter > {name}" in long, name
    assert not BOASTS.search(long) and not any(dash in long for dash in DASHES)
    assert "credited in the README" in long


def test_name_and_description(manifest):
    name = manifest["name"]
    assert name == "VTable Hunter" and 1 <= len(name) <= 64
    assert not [word for word in FORBIDDEN_NAME_WORDS if word in name.lower()]
    assert manifest["description"] == "Find and type C++ vtables without RTTI"
    assert 0 < len(manifest["description"]) <= 50 and "\n" not in manifest["description"]


def test_version(manifest):
    version = manifest["version"]
    assert VERSION_RE.match(version) and SERVER_VERSION_RE.match(version) and len(version) <= 16
    assert version == "1.0.3"
    from vtable_hunter import __version__

    assert __version__ == version


def test_license(manifest):
    raw = (ROOT / "LICENSE").read_bytes()
    assert b"\r" not in raw and raw.decode("utf-8") == MIT_TEXT
    assert manifest["license"] == {"name": "MIT", "text": MIT_TEXT}
    assert manifest["license"]["text"].encode("utf-8") == raw


def test_manifest_formatting(manifest):
    """UTF-8 without BOM, 2-space indent, non-ASCII kept, one trailing newline: exactly what the writer produces."""
    expected = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    assert (ROOT / "plugin.json").read_bytes() == expected


def test_repository_files_exist():
    for name in ("README.md", "LICENSE", "plugin.json", "__init__.py", ".gitignore", ".gitattributes",
                 "pyproject.toml", ".github/workflows/ci.yml", ".github/workflows/release.yml",
                 ".github/PROVENANCE.md", "tests/fake_binaryninja/PROVENANCE.md"):
        assert (ROOT / name).is_file(), name
    assert (ROOT / ".gitattributes").read_bytes() == b"* text=auto eol=lf\n"
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage",
            "htmlcov/"} <= set(gitignore)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert pyproject.splitlines()[0] == ("# VTable Hunter is a Binary Ninja plugin, not an installable Python "
                                         "distribution.")
    assert 'testpaths = ["tests"]' in pyproject and 'addopts = "--import-mode=importlib -q"' in pyproject
    for line in ('source = ["vtable_hunter/core"]', "branch = true", 'include = ["vtable_hunter/core/*"]',
                 "fail_under = 90", "show_missing = true"):
        assert line in pyproject, line
    assert "[project]" not in pyproject
    assert (ROOT / "vtable_hunter" / "__init__.py").is_file()
    assert (ROOT / "vtable_hunter" / "core" / "__init__.py").is_file()


def test_readme_documents_commands_settings_and_test_variables():
    readme = _readme()
    from vtable_hunter import plugin

    assert plugin.MENU == "VTable Hunter" and plugin.SETTINGS_GROUP == "vtable_hunter"
    for _method, name, *_rest in plugin.COMMANDS:
        assert f"Plugins > {plugin.MENU} > {name}" in readme, name
    for key, properties in plugin.SETTINGS:
        assert f"`vtable_hunter.{key}`" in readme and properties["title"] in readme, key
    assert "Settings > VTable Hunter" in readme
    variables = set()
    for path in sorted((ROOT / "tests").glob("*.py")):
        variables |= set(re.findall(r"""os\.environ(?:\.get\(|\[)\s*["']([A-Z][A-Z0-9_]*)["']""",
                                    path.read_text(encoding="utf-8")))
    variables.discard("LOCALAPPDATA")  # where Binary Ninja is looked for, not a switch
    variables -= {"ProgramFiles", "ProgramFiles(x86)"}
    assert {"BN_PYTHON_API", "VTABLE_HUNTER_PERF"} <= variables
    for variable in sorted(variables):
        assert f"| `{variable}` |" in readme, variable
    assert 'bv.query_metadata("vtable_hunter.state")' in readme
    for status in ("apply", "fill", "below-threshold", "too-short", "kept-typed", "kept-user", "kept-ours", "shared"):
        assert f"| `{status}` |" in readme, status


def test_readme_states_the_class_naming_rule_and_the_caps_of_the_code():
    """The README's naming rule and caps match the code (an empty ``Class::VTable`` names its class; the virtual
    base scan and the hierarchy's cycle checks are bounded by the constants named here)."""
    from vtable_hunter.core import hierarchy, hunt, model

    assert model.MAX_VPTR_OFFSET == 16 << 20  # the "16 MiB" below
    text = " ".join(_readme().split())
    # only a structure with members names no class; an empty or unresolved one (from PDB import) is filled
    assert ("a `Class::VTable` structure with members that you or another analysis applied (often a base "
            "class's type on a derived table) names no class") in text
    assert "a `Class::VTable` type that you or another analysis applied" not in text
    assert "types each `` Class::`vftable' `` with an empty or unresolved `Class::VTable`. Those exact types are " \
           "filled" in text
    assert (f"when at most {hunt.MAX_VBASE_WORDS} such offsets, each pointer-aligned and at most 16 MiB, precede "
            "its offset-to-top word and that word is 0") in text
    assert f"at most {hunt.MAX_VBASE_SCAN} virtual base and vcall offset words" in text
    assert f"the hierarchy's cycle checks read at most {hierarchy.MAX_CYCLE_WORK} base entries together" in text


def test_readme_sections_and_credits_are_humble(manifest):
    readme = _readme()
    headings = re.findall(r"^## (.+)$", readme, re.M)
    for heading in ("Features", "Installation", "Usage", "Settings", "Limitations", "Prior art", "Development",
                    "License"):
        assert heading in headings, heading
    assert headings[-1] == "License"
    prior = readme.split("\n## Prior art\n", 1)[1].split("\n## ", 1)[0]
    assert "No code from these projects is used" in prior and "not affiliated with or endorsed by" in prior
    assert "thanks" in prior.lower()
    for text in (readme, manifest["longdescription"]):
        assert not BOASTS.search(text), BOASTS.search(text)
    assert readme.endswith("\nMIT, see [LICENSE](LICENSE).\n")
    assert "Kazuma Matsumoto" not in readme and "Matsumoto" not in readme


def test_no_long_dashes_or_ai_wording_in_shipped_text():
    banned = ("co-authored" + "-by", "generated with cl" + "aude", "anthro" + "pic", "chat" + "gpt", "open" + "ai",
              "cl" + "aude")
    shipped = [ROOT / name for name in ("README.md", "plugin.json", "LICENSE", "pyproject.toml", "__init__.py",
                                        ".github/PROVENANCE.md", "tests/fake_binaryninja/PROVENANCE.md",
                                        ".github/workflows/ci.yml")]
    shipped += sorted((ROOT / "vtable_hunter").rglob("*.py")) + sorted((ROOT / "tests").rglob("*.py"))
    for path in shipped:
        text = path.read_text(encoding="utf-8")
        assert not any(dash in text for dash in DASHES), path
        lowered = text.lower()
        if path.name != "test_manifest.py":
            assert not [word for word in banned if word in lowered], path


def test_no_machine_paths_in_shipped_files():
    """No file of the repository names a home directory or a path of the development machine."""
    patterns = [p.lower() for p in ("C:" + "/Users", "C:" + "\\Users", "C:" + "/Tools", "C:" + "\\Tools",
                                    "/" + "home/", "/" + "Users/", "$" + "HOME", "\\App" + "Data", "/App" + "Data")]
    skipped = {".git", "__pycache__", ".pytest_cache", "htmlcov", ".venv"}
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or skipped & set(path.relative_to(ROOT).parts) or path.name == ".coverage":
            continue
        text = path.read_bytes().decode("utf-8", "replace").lower()
        assert not [p for p in patterns if p in text], path
        checked += 1
    assert checked >= 30


def test_workflows():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "python -m coverage run -m pytest tests/" in ci and "python -m coverage report" in ci
    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f'"{version}"' in ci, version
    assert "os: [ubuntu-latest, windows-latest]" in ci and "fail-fast: false" in ci
    assert "macos" not in ci
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "uses: Vector35/plugin_actions@v1" in release and "workflow_dispatch:" in release
    provenance = (ROOT / ".github" / "PROVENANCE.md").read_text(encoding="utf-8")
    assert "VTable Hunter is not affiliated with or endorsed by Vector 35." in provenance
