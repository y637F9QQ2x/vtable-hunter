"""core.names: virtual table symbols, pure-virtual stubs, default names, sanitizing and member names."""

from __future__ import annotations

import pytest

from vtable_hunter.core.names import (MAX_SYMBOL_CHARS, VTableName, is_default_name, is_pure_virtual, member_name,
                                      parse_vtable_symbol, sanitize_component, short_member, split_scope,
                                      vtable_type_components)


@pytest.mark.parametrize("text, expected", [
    ("??_7Foo@@6B@", VTableName(("Foo",), "msvc")),
    ("??_7Foo@Bar@ns@@6B@", VTableName(("ns", "Bar", "Foo"), "msvc")),
    ("??_7Derived@@6BBase@@@", VTableName(("Derived",), "msvc", ("Base",))),
    ("??_7D@x@@6BB@y@@@", VTableName(("x", "D"), "msvc", ("y", "B"))),
    ("Foo::`vftable'", VTableName(("Foo",), "msvc")),
    ("const ns::Foo::`vftable'", VTableName(("ns", "Foo"), "msvc")),
    ("Derived::`vftable'{for `Base'}", VTableName(("Derived",), "msvc", ("Base",))),
    ("D::`vftable'{for `A's `B'}", VTableName(("D",), "msvc", ("B",))),
    ("std::basic_ios<char,struct std::char_traits<char> >::`vftable'",
     VTableName(("std", "basic_ios<char,struct std::char_traits<char> >"), "msvc")),
    ("_ZTV3Foo", VTableName(("Foo",), "itanium", (), 2)),
    ("__ZTV3Foo", VTableName(("Foo",), "itanium", (), 2)),
    ("_ZTV3Foo@@Base", VTableName(("Foo",), "itanium", (), 2)),
    ("_ZTVN2ns3FooE", VTableName(("ns", "Foo"), "itanium", (), 2)),
    ("_ZTVNSt3__14baseE", VTableName(("std", "__1", "base"), "itanium", (), 2)),
    ("_ZTVSt9exception", VTableName(("std", "exception"), "itanium", (), 2)),
    ("vtable for ns::Foo", VTableName(("ns", "Foo"), "itanium", (), 2)),
    # Binary Ninja's Itanium RTTI analysis names the address point (the first slot), not the group start
    ("_vtable_for_Foo", VTableName(("Foo",), "bn", (), 0)),
    ("vtable_for_a::B", VTableName(("a", "B"), "bn", (), 0)),
    ("_vtable_for_D{for `B'}", VTableName(("D",), "bn", ("B",), 0)),
    ("_vtable_for_ns::D{for `ns::B<int>'}", VTableName(("ns", "D"), "bn", ("ns", "B<int>"), 0)),
])
def test_vtable_symbols(text, expected):
    assert parse_vtable_symbol(text) == expected


@pytest.mark.parametrize("text", ["_vtable_for_D{for `B<'}", "_vtable_for_{for `B'}", "_vtable_for_D{for `'}"])
def test_malformed_binary_ninja_for_suffixes(text):
    assert parse_vtable_symbol(text) is None


@pytest.mark.parametrize("text", [
    "", "   ", "sub_1000", "??_7?$Tmpl@H@@6B@", "??_7Foo@0@6B@", "??_7Foo@@6A@", "??_7Foo@@6BBar@@X", "??_7Foo",
    "??_7Foo@", "??_7@@6B@", "??_7Foo@@6BBar@", "::`vftable'", "Foo::`vftable'{for Base}", "Foo<::`vftable'",
    "_ZTC3Foo0_3Bar", "_ZTT3Foo", "_ZTV", "_ZTV0", "_ZTV03Foo", "_ZTV3Fo", "_ZTV3Fo-", "_ZTV3Foo3Bar", "_ZTVN3FooE3",
    "_ZTVN3Foo", "_ZTVNE", "_ZTVN3FooIiEE", "_ZTVI3FooE", "_ZTVS_", "_ZTV3123", "_ZTV999999999X",
    "vtable for ", "vtable for A<", "construction vtable for A-in-B", "VTT for A", "_vtable_for_", "_ZTV\u00b23Foo",
])
def test_not_vtable_symbols(text):
    assert parse_vtable_symbol(text) is None


@pytest.mark.parametrize("text", [
    "_ZTV٠", "_ZTV０", "_ZTVN٠E", "__ZTV٠@GLIBCXX_3.4", "_ZTV١A", "_ZTV१A",
    "_ZTV１A", "_ZTVN١AE", "_ZTVSt١A", "_ZTV1١A", "_ZTV²AB",
])
def test_non_ascii_digits_are_no_length(text):
    """``str.isdigit`` accepts the digits of other scripts; an Itanium length is ASCII digits only."""
    assert parse_vtable_symbol(text) is None


def test_symbol_parsing_is_bounded_and_typed():
    huge = "vtable for " + "A::" * 5000 + "B"
    assert parse_vtable_symbol(huge) is None  # clipped, then too many components
    assert parse_vtable_symbol("vtable for " + "<" * 70 + ">" * 70) is None
    assert len(parse_vtable_symbol("vtable for " + "x" * (2 * MAX_SYMBOL_CHARS)).components[0]) < MAX_SYMBOL_CHARS
    with pytest.raises(TypeError):
        parse_vtable_symbol(b"_ZTV3Foo")  # type: ignore[arg-type]


def test_split_scope():
    assert split_scope("a::b<c::d>::e") == ("a", "b<c::d>", "e")
    assert split_scope("(anonymous namespace)::X") == ("(anonymous namespace)", "X")
    assert split_scope("a::") is None and split_scope("a<b") is None and split_scope("a>b") is None
    assert split_scope("a(]") is None and split_scope("::".join("a" * 70)) is None
    assert split_scope("::".join(["x"] * 66)) is None


@pytest.mark.parametrize("name, pure", [
    ("_purecall", True), ("__purecall", True), ("__cxa_pure_virtual", True), ("__cxa_deleted_virtual", True),
    ("___cxa_pure_virtual", True), ("__imp__purecall", True), ("__imp___purecall", True), ("j__purecall", True),
    ("__cxa_pure_virtual@CXXABI_1.3", True), ("j___imp___cxa_pure_virtual", True),
    ("purecall_wrapper", False), ("sub_1000", False), ("", False), ("_purecall2", False),
])
def test_pure_virtual_names(name, pure):
    assert is_pure_virtual(name) is pure


@pytest.mark.parametrize("name, default", [
    ("sub_401000", True), ("j_sub_401000", True), ("data_14000a000", True), ("fcn_00401000", True),
    ("func_1000", True), ("nullsub_1", True), ("unknown_ab_1", True), ("sub_", False), ("sub_xyz", False),
    ("Foo::bar", False), ("main", False), ("subroutine", False),
])
def test_default_names(name, default):
    assert is_default_name(name) is default


def test_sanitize_component():
    assert sanitize_component("Foo") == "Foo"
    assert sanitize_component("Fo\x00o\u200b\n") == "Foo"
    assert sanitize_component("\x01\x02", address=0x10) == "anon_10" and sanitize_component("") == "anon"
    clipped = sanitize_component("x" * 500, 64, 0x1234)
    assert len(clipped) == 64 and clipped.endswith("_1234")
    assert len(sanitize_component("y" * 500, 5)) == 16  # the limit is at least 16


def test_vtable_type_components():
    assert vtable_type_components(("ns", "A")) == ("ns", "A", "VTable")
    assert vtable_type_components(("A",), ("x", "Base")) == ("A", "VTable_for_Base")
    assert vtable_type_components(("A",), (), 0x10) == ("A", "VTable_10")


@pytest.mark.parametrize("name, short", [
    ("Foo::bar(int) const", "bar"), ("Foo::~Foo()", "dtor"), ("virtual void __cdecl Foo::run(void)", "run"),
    ("ns::T<a::b>::go", "go"), ("Foo::`scalar deleting destructor'", "deleting_dtor"), ("bar", "bar"),
    ("Foo::operator==(Foo const&)", "operator"), ("2bad::9x", "_9x"), ("a::b-c$d", "b_c_d"), ("x<y::", "x_y"),
])
def test_short_member(name, short):
    assert short_member(name) == short


def test_member_names_are_unique():
    used = set()
    names = [member_name(0, "Foo::run", used), member_name(1, "Bar::run", used), member_name(2, "sub_1000", used),
             member_name(3, None, used), member_name(4, "_purecall", used), member_name(5, "", used),
             member_name(6, "Foo::run", used), member_name(7, "!!!", used)]
    assert names == ["run", "run_1", "vfunc_2", "vfunc_3", "vfunc_4", "vfunc_5", "run_6", "vfunc_7"]
    crowded = {"vfunc_1", "vfunc_1_1"}
    assert member_name(1, None, crowded) == "vfunc_1_1_1"
