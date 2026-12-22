"""Symbol names: virtual table anchors, pure-virtual stubs, analysis defaults and member names.

Every function here takes untrusted text, clips it first (``MAX_SYMBOL_CHARS``)
and works iteratively over the bounded string, so no input can make it
recurse, allocate without bound or raise anything but ``TypeError`` for a
non-string argument.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Optional, Set, Tuple

__all__ = [
    "MAX_COMPONENT_CHARS", "MAX_COMPONENTS", "MAX_SYMBOL_CHARS", "VTableName", "is_default_name", "is_pure_virtual",
    "member_name", "parse_vtable_symbol", "sanitize_component", "short_member", "split_scope", "state_class",
    "vtable_type_components",
]

#: Longest symbol text examined (longer input is clipped first).
MAX_SYMBOL_CHARS = 4096
#: Longest type-name component created.
MAX_COMPONENT_CHARS = 256
#: Most ``::`` components accepted in one name.
MAX_COMPONENTS = 64
#: Longest structure member name created.
MAX_MEMBER_CHARS = 120

_DEFAULT_PREFIXES = ("j_sub_", "sub_", "data_", "fcn_", "func_", "nullsub_", "unknown_")
_HEX = frozenset("0123456789abcdefABCDEF_")
_PURE = frozenset(("purecall", "cxa_pure_virtual", "cxa_deleted_virtual"))
_IDENT_START = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_$")
#: ASCII digits only: ``str.isdigit`` also accepts other scripts' digits (U+0660, U+FF10) and superscripts.
_DIGITS = frozenset("0123456789")
_IDENT = _IDENT_START | _DIGITS
_OPENERS = "<([{"
_CLOSERS = ">)]}"
_MSVC_MARKER = "::`vftable'"


@dataclass(frozen=True, slots=True)
class VTableName:
    """A parsed virtual table symbol: the class, the base it is ``{for}``, and where its first slot is.

    ``delta_pointers`` is the distance from the symbol to the first slot in
    pointers: 2 for Itanium ``_ZTV`` / ``vtable for`` (offset-to-top and
    typeinfo come first), 0 for MSVC and for Binary Ninja's ``_vtable_for_``
    symbols (which name the address point itself).
    """

    components: Tuple[str, ...]
    scheme: str
    for_base: Tuple[str, ...] = ()
    delta_pointers: int = 0


def _clip(text: object, limit: int = MAX_SYMBOL_CHARS) -> str:
    if not isinstance(text, str):
        raise TypeError(f"expected str, not {type(text).__name__}")
    return text[:limit]


def split_scope(text: str) -> Optional[Tuple[str, ...]]:
    """``A::B<C::D>::E`` -> ``('A', 'B<C::D>', 'E')``; ``None`` for unbalanced brackets or empty parts."""
    text = _clip(text)
    parts = []
    stack = []
    current = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        opener = _OPENERS.find(char)
        if opener >= 0:
            stack.append(_CLOSERS[opener])
            if len(stack) > 64:
                return None
        elif char in _CLOSERS:
            if not stack or stack.pop() != char:
                return None
        elif char == ":" and not stack and text.startswith("::", index):
            parts.append("".join(current).strip())
            current = []
            index += 2
            if len(parts) > MAX_COMPONENTS:
                return None
            continue
        current.append(char)
        index += 1
    if stack:
        return None
    parts.append("".join(current).strip())
    if not all(parts) or len(parts) > MAX_COMPONENTS:
        return None
    return tuple(parts)


def _msvc_fragments(text: str, position: int) -> Optional[Tuple[Tuple[str, ...], int]]:
    """The ``Name@Scope@@`` fragments of a mangled MSVC name starting at ``position`` (simple names only)."""
    fragments = []
    while True:
        end = text.find("@", position)
        if end < 0:
            return None
        fragment = text[position:end]
        position = end + 1
        if not fragment:
            return (tuple(fragments), position) if fragments else None
        if fragment[0] not in _IDENT_START or not all(char in _IDENT for char in fragment):
            return None  # a template (?$), a back-reference (digit) or another encoding
        fragments.append(fragment)
        if len(fragments) > MAX_COMPONENTS:
            return None


def _parse_msvc_raw(text: str) -> Optional[VTableName]:
    """``??_7Name@Scope@@6B@`` and ``??_7Name@@6BBase@@@``."""
    found = _msvc_fragments(text, 4)
    if found is None:
        return None
    fragments, position = found
    rest = text[position:]
    if not rest.startswith("6B"):
        return None
    rest = rest[2:]
    for_base: Tuple[str, ...] = ()
    if rest != "@":
        base = _msvc_fragments(rest, 0)
        if base is None or rest[base[1]:] != "@":
            return None
        for_base = tuple(reversed(base[0]))
    return VTableName(tuple(reversed(fragments)), "msvc", for_base, 0)


def _parse_msvc_demangled(text: str) -> Optional[VTableName]:
    """``[const ]A::B::`vftable'`` with an optional ``{for `Base'}`` (or ``{for `A's `B'}``)."""
    if text.startswith("const "):
        text = text[6:].lstrip()
    index = text.find(_MSVC_MARKER)
    if index <= 0:
        return None
    components = split_scope(text[:index])
    if components is None:
        return None
    rest = text[index + len(_MSVC_MARKER):].strip()
    for_base: Tuple[str, ...] = ()
    if rest:
        if not (rest.startswith("{for `") and rest.endswith("'}")):
            return None
        path = rest[6:-2].split("'s `")
        base = split_scope(path[-1])
        if base is None:
            return None
        for_base = base
    return VTableName(components, "msvc", for_base, 0)


def _source_name(text: str, position: int) -> Optional[Tuple[str, int]]:
    """An Itanium ``<length><identifier>`` at ``position`` (the length is ASCII digits without a leading zero)."""
    digits = position
    while digits < len(text) and text[digits] in _DIGITS and digits - position < 5:
        digits += 1
    if digits == position or text[position] == "0":
        return None
    length = int(text[position:digits])
    name = text[digits:digits + length]
    if length < 1 or not name or len(name) != length or name[0] not in _IDENT_START or \
            not all(char in _IDENT for char in name):
        return None
    return name, digits + length


def _parse_itanium_raw(text: str) -> Optional[VTableName]:
    """``_ZTV3Foo``, ``_ZTVSt9exception`` and ``_ZTVN2ns3FooE`` (templates and substitutions are refused)."""
    body = text[4:]
    components = []
    if body.startswith("N"):
        position = 1
        if body.startswith("St", position):
            components.append("std")
            position += 2
        while position < len(body) and body[position] != "E":
            part = _source_name(body, position)
            if part is None:
                return None
            components.append(part[0])
            position = part[1]
            if len(components) > MAX_COMPONENTS:
                return None
        if position != len(body) - 1 or len(components) < 1:
            return None
    else:
        position = 0
        if body.startswith("St"):
            components.append("std")
            position = 2
        part = _source_name(body, position)
        if part is None or part[1] != len(body):
            return None
        components.append(part[0])
    return VTableName(tuple(components), "itanium", (), 2)


def parse_vtable_symbol(name: str) -> Optional[VTableName]:
    """The class a virtual table symbol names, or ``None`` when ``name`` is not one this module understands.

    Understood: MSVC ``??_7...6B@`` (simple names) and the demangled
    ``[const ]X::`vftable'[{for `Y'}]`` that Binary Ninja's demangler, PDB
    import and RTTI analysis produce; Itanium ``_ZTV...`` (simple names),
    ``vtable for X``, and ``_vtable_for_X[{for `Y'}]`` / ``vtable_for_X`` as
    Binary Ninja's RTTI analysis names them.  Construction tables (``_ZTC``) and
    VTTs (``_ZTT``) are not virtual tables of one class and give ``None``.
    """
    text = _clip(name).strip()
    if not text:
        return None
    if text.startswith("??_7"):
        return _parse_msvc_raw(text)
    if _MSVC_MARKER in text:
        return _parse_msvc_demangled(text)
    raw = text.split("@", 1)[0]  # an ELF symbol version
    if raw.startswith("__ZTV"):
        raw = raw[1:]  # Mach-O adds an underscore
    if raw.startswith("_ZTV"):
        return _parse_itanium_raw(raw)
    if text.startswith("vtable for "):
        components = split_scope(text[len("vtable for "):])
        return VTableName(components, "itanium", (), 2) if components is not None else None
    for prefix in ("_vtable_for_", "vtable_for_"):
        if text.startswith(prefix):
            return _parse_bn_itanium(text[len(prefix):])
    return None


def _parse_bn_itanium(text: str) -> Optional[VTableName]:
    """``X`` or ``X{for `Y'}`` after Binary Ninja's ``_vtable_for_`` prefix.

    Binary Ninja's Itanium RTTI analysis puts this symbol on the address
    point (the first slot), not on the start of the vtable group, so the
    distance to the first slot is 0.
    """
    for_base: Tuple[str, ...] = ()
    marker = text.rfind("{for `")
    if marker >= 0 and text.endswith("'}"):
        base = split_scope(text[marker + 6:-2]) if marker else None
        if base is None:
            return None
        for_base = base
        text = text[:marker]
    components = split_scope(text)
    return VTableName(components, "bn", for_base, 0) if components is not None else None


def is_pure_virtual(name: str) -> bool:
    """``_purecall``, ``__cxa_pure_virtual`` or ``__cxa_deleted_virtual``, also as an import or a jump stub."""
    text = _clip(name, 256).strip().split("@", 1)[0]
    for _ in range(4):
        text = text.lstrip("_")
        if text.startswith("imp_"):
            text = text[4:]
        elif text.startswith("j_"):
            text = text[2:]
        else:
            break
    return text.lstrip("_") in _PURE


def is_default_name(name: str) -> bool:
    """A name analysis generated (``sub_401000``, ``data_4010``, ``j_sub_...``)."""
    text = _clip(name, 256)
    for prefix in _DEFAULT_PREFIXES:
        if text.startswith(prefix):
            rest = text[len(prefix):]
            return bool(rest) and all(char in _HEX for char in rest)
    return False


def sanitize_component(text: str, limit: int = MAX_COMPONENT_CHARS, address: Optional[int] = None) -> str:
    """``text`` without control or format characters, clipped to ``limit`` (with an address suffix when clipped)."""
    raw = _clip(text, MAX_SYMBOL_CHARS)
    limit = max(16, int(limit))
    cleaned = "".join(char for char in raw if unicodedata.category(char)[0] != "C").strip()
    suffix = f"_{address:x}" if isinstance(address, int) and address >= 0 else ""
    if not cleaned:
        return "anon" + suffix
    if len(cleaned) > limit:
        cleaned = cleaned[:limit - len(suffix)] + suffix
    return cleaned


def vtable_type_components(class_components: Tuple[str, ...], for_base: Tuple[str, ...] = (),
                           offset: int = 0) -> Tuple[str, ...]:
    """The type name of a class's virtual table, following Binary Ninja's ``Class::VTable`` convention.

    A secondary table is ``Class::VTable_for_Base`` (``Class::VTable_<offset>``
    when the base is unknown).
    """
    if for_base:
        last = sanitize_component(for_base[-1], MAX_COMPONENT_CHARS - 11)
        return tuple(class_components) + (f"VTable_for_{last}",)
    if offset:
        return tuple(class_components) + (f"VTable_{offset:x}",)
    return tuple(class_components) + ("VTable",)


def _identifier(text: str) -> str:
    out = []
    for char in text:
        out.append(char if char in _IDENT and char != "$" else "_")
    result = "".join(out).strip("_")
    while "__" in result:
        result = result.replace("__", "_")
    if result and result[0].isdigit():
        result = "_" + result
    return result[:MAX_MEMBER_CHARS]


def short_member(name: str) -> str:
    """The method part of a function name: ``Foo::bar(int) const`` -> ``bar``, ``Foo::~Foo`` -> ``dtor``."""
    text = _clip(name).strip()
    depth = 0
    cut = len(text)
    for index, char in enumerate(text):
        if char == "<":
            depth += 1
        elif char == ">" and depth:
            depth -= 1
        elif char == "(" and depth == 0 and index > 0:
            cut = index
            break
    text = text[:cut].strip()
    if "deleting destructor" in text:
        return "deleting_dtor"
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char in "<([":
            depth += 1
        elif char in ">)]" and depth:
            depth -= 1
        elif char == " " and depth == 0:
            start = index + 1
    text = text[start:]
    parts = split_scope(text)
    last = parts[-1] if parts else text
    if last.startswith("~"):
        return "dtor"
    return _identifier(last)


def member_name(index: int, function_name: Optional[str], used: Set[str]) -> str:
    """A unique structure member name for slot ``index`` (added to ``used``).

    The method part of a name that is not an analysis default is used
    (``bar`` for ``Foo::bar``); a repeated name gets ``_<index>``; anything
    else is ``vfunc_<index>``.
    """
    base = ""
    if isinstance(function_name, str) and function_name and not is_default_name(function_name) and \
            not is_pure_virtual(function_name):
        base = short_member(function_name)
    if not base:
        base = f"vfunc_{index}"
    candidate = base
    if candidate in used:
        candidate = f"{base}_{index}"
    serial = 0
    while candidate in used:
        serial += 1
        candidate = f"{base}_{index}_{serial}"
    used.add(candidate)
    return candidate


def state_class(entry: object, type_name: Tuple[str, ...]) -> Tuple[str, ...]:
    """The class of a stored ``(class, slots, confidence)`` entry as components; ``()`` when unreadable."""
    text = entry[0] if isinstance(entry, (tuple, list)) and entry and isinstance(entry[0], str) else ""
    if text and text == "::".join(type_name[:-1]):
        return tuple(type_name[:-1])
    return (split_scope(text) or ()) if text else ()
