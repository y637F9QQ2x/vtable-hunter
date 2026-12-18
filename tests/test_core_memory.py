"""core.memory: the bounds-checked reader, the image, and the windowed slot iteration."""

from __future__ import annotations

import array
import struct

import pytest

from vtable_hunter.core.errors import AnalysisCancelled, ParseError
from vtable_hunter.core.memory import (ByteReader, Extent, MemoryImage, Region, merge_spans,
                                      split_executable)


def test_byte_reader_reads_both_byte_orders():
    data = bytes(range(16))
    little = ByteReader(memoryview(data), 0x100, "<", 8)
    big = ByteReader(memoryview(data), 0x100, ">", 4)
    assert len(little) == 16 and little.base == 0x100 and little.end == 0x110
    assert little.u8(0x101) == 1 and little.u16(0x100) == 0x0100 and little.u32(0x100) == 0x03020100
    assert little.u64(0x100) == 0x0706050403020100 and little.ptr(0x108) == 0x0F0E0D0C0B0A0908
    assert big.u16(0x100) == 0x0001 and big.ptr(0x104) == 0x04050607
    assert little.read(0x10E, 2) == b"\x0e\x0f" and bytes(little.window(0x100, 3)) == b"\x00\x01\x02"
    assert little.contains(0x10F) and not little.contains(0x110) and not little.contains(0x100, -1)


def test_byte_reader_signed_pointers():
    reader = ByteReader(memoryview(struct.pack("<qi", -16, -8)), 0, "<", 8)
    assert reader.sptr(0) == -16
    small = ByteReader(memoryview(struct.pack("<i", -8)), 0, "<", 4)
    assert small.sptr(0) == -8 and small.ptr(0) == 0xFFFFFFF8
    assert ByteReader(memoryview(struct.pack("<I", 8)), 0, "<", 4).sptr(0) == 8


@pytest.mark.parametrize("address, size", [(-1, 1), (0x100, 17), (0x10F, 2), (0x50, 1), (0x100, -1)])
def test_byte_reader_rejects_reads_outside(address, size):
    reader = ByteReader(memoryview(bytes(16)), 0x100)
    with pytest.raises(ParseError):
        reader.read(address, size)


def test_byte_reader_argument_errors():
    with pytest.raises(TypeError):
        ByteReader(b"abc")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ByteReader(memoryview(b""), 0, "=")
    with pytest.raises(ParseError, match="pointer size"):
        ByteReader(memoryview(b""), 0, "<", 2)
    with pytest.raises(TypeError):
        ByteReader(memoryview(b""), True)
    reader = ByteReader(memoryview(bytes(8)))
    with pytest.raises(TypeError):
        reader.u8(True)
    with pytest.raises(TypeError):
        reader.read(0, 1.5)  # type: ignore[arg-type]


def test_byte_reader_casts_wide_memoryviews():
    words = array.array("I", [1, 2])
    reader = ByteReader(memoryview(words), 0, "<", 4)
    assert len(reader) == 8 and reader.u32(4) == 2


def test_image_cuts_and_drops_overlaps():
    regions = [Region(0x1000, b"A" * 0x100, "a"), Region(0x1080, b"B" * 0x100, "b"),
               Region(0x1010, b"C" * 0x10, "inside"), Region(0x3000, b"", "empty"), Region(-4, b"neg"),
               Region((1 << 64) - 2, b"wrap", "high")]
    image = MemoryImage(regions, ptrsize=8)
    assert [(r.start, r.end, r.name) for r in image.regions] == [(0x1000, 0x1100, "a"), (0x1100, 0x1180, "b")]
    assert {r.name for r in image.dropped} == {"b", "inside", "", "high"}
    assert image.start == 0x1000 and image.end == 0x1180 and image.size == 0x180
    assert image.read(0x10FF, 1) == b"A" and image.read(0x1100, 1) == b"B"


def test_image_reads_and_permissions():
    data = struct.pack("<QQ", 0x401000, 0)
    image = MemoryImage([Region(0x2000, data, "d", writable=True), Region(0x401000, b"\xcc" * 16, "t",
                                                                            executable=True)], ptrsize=8)
    assert image.ptr(0x2000) == 0x401000 and image.u64(0x2000) == 0x401000 and image.u32(0x2004) == 0
    assert image.sptr(0x2008) == 0 and image.try_ptr(0x2008) == 0
    assert image.try_ptr(0x200C) is None and image.try_ptr(0x9999) is None
    assert image.is_writable(0x2000) and not image.is_writable(0x401000) and image.is_executable(0x401000)
    assert not image.is_executable(0x2000) and not image.is_executable(0x5000) and not image.is_writable(0x5000)
    assert image.is_mapped(0x2000, 16) and not image.is_mapped(0x2000, 17) and not image.is_mapped(0x5000)
    assert not image.is_mapped(0x2000, -1)
    assert image.region_at(0x2010) is None and image.region_at(True) is None and image.region_at("x") is None
    assert 0x2000 in image.regions[0] and "x" not in image.regions[0]
    with pytest.raises(ParseError):
        image.ptr(0x3000)
    with pytest.raises(ParseError):
        image.read(0x200F, 2)
    with pytest.raises(ParseError):
        image.u32(-8)


def test_image_validates_its_arguments():
    with pytest.raises(ParseError, match="pointer size"):
        MemoryImage([], ptrsize=3)
    with pytest.raises(TypeError):
        MemoryImage([("not", "a region")])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        MemoryImage([Region("0", b"x")])  # type: ignore[arg-type]
    empty = MemoryImage([])
    assert empty.start == 0 and empty.end == 0 and empty.size == 0 and list(empty.slots(0, 100)) == []


def test_image_freezes_mutable_data():
    data = bytearray(struct.pack("<I", 7))
    image = MemoryImage([Region(0, data)], ptrsize=4)  # type: ignore[arg-type]
    data[0] = 9
    assert image.ptr(0) == 7


def test_slots_are_aligned_windowed_and_skip_gaps():
    first = struct.pack("<5Q", 1, 2, 3, 4, 5)
    second = struct.pack("<2Q", 6, 7)
    image = MemoryImage([Region(0x1000, first), Region(0x2000, second)], ptrsize=8)
    everything = list(image.slots(0, 0x3000, window=16))
    assert everything == [(0x1000, 1), (0x1008, 2), (0x1010, 3), (0x1018, 4), (0x1020, 5), (0x2000, 6), (0x2008, 7)]
    assert list(image.slots(0x1003, 0x1019)) == [(0x1008, 2), (0x1010, 3)]
    assert list(image.slots(0x1021, 0x1028)) == []
    assert list(image.slots(0x2000, 0x2008, window=1)) == [(0x2000, 6)]
    big = MemoryImage([Region(0, struct.pack(">3I", 9, 8, 7))], ptrsize=4, big_endian=True)
    assert [v for _a, v in big.slots(0, 12, window=4)] == [9, 8, 7] and big.order == ">"


def test_slots_poll_cancellation_between_windows():
    image = MemoryImage([Region(0, bytes(64))], ptrsize=8)
    polls = []

    def cancel():
        polls.append(1)
        return len(polls) > 2

    with pytest.raises(AnalysisCancelled):
        list(image.slots(0, 64, window=16, should_cancel=cancel))
    assert len(polls) == 3
    with pytest.raises(TypeError):
        list(image.slots(0, "end"))  # type: ignore[arg-type]


def test_extents_map_memory_whose_bytes_were_not_read():
    image = MemoryImage([Region(0x2000, struct.pack("<Q", 7), "d")], ptrsize=8,
                        extents=[Extent(0x1000, 0x3000, writable=False, executable=False),
                                 Extent(0x401000, 0x402000, executable=True), Extent(0x401800, 0x403000, writable=True),
                                 Extent(0x401100, 0x401200), Extent(-8, 0x10), Extent(0x10, 0x10),
                                 Extent((1 << 64) - 8, (1 << 64) + 8)])
    assert [(e.start, e.end) for e in image.extents] == [(0x1000, 0x3000), (0x401000, 0x402000), (0x402000, 0x403000)]
    assert image.is_mapped(0x1000, 8) and image.is_mapped(0x2008, 16) and not image.is_mapped(0x2ff8, 16)
    assert image.is_executable(0x401004) and not image.is_writable(0x401004) and image.is_writable(0x402800)
    assert not image.is_executable(0x1000) and not image.is_mapped(0x5000) and image.extent_at(0x5000) is None
    assert image.extent_at(True) is None and not image.is_mapped(0x1000, -1)
    # reads never come from an extent
    assert image.try_ptr(0x2000) == 7 and image.try_ptr(0x1000) is None and image.size == 8
    with pytest.raises(ParseError):
        image.ptr(0x1000)
    assert MemoryImage([]).extent_at(0x10) is None
    with pytest.raises(TypeError):
        MemoryImage([], extents=[(0, 8)])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        MemoryImage([], extents=[Extent("0", 8)])  # type: ignore[arg-type]


def test_merge_spans():
    assert merge_spans([(5, 9), (0, 2), (2, 3), (8, 12), (20, 20), (30, 25)]) == [(0, 3), (5, 12)]
    assert merge_spans([]) == []


def test_executable_spans_are_split_at_data_sections():
    """.rodata in the R-X segment (no ``-z separate-code``) is data: its part of the span is not executable."""
    spans = [(0x1000, 0x5000, True, False, True), (0x6000, 0x7000, True, True, False),
             (0x8000, 0x8000, True, False, True)]
    data = [(0x4f00, 0x6800), (0x2000, 0x2100), (0x0800, 0x1100), (0x2080, 0x2100)]  # unsorted, overlapping
    assert split_executable(spans, data) == [
        (0x1000, 0x1100, True, False, False), (0x1100, 0x2000, True, False, True), (0x2000, 0x2100, True, False, False),
        (0x2100, 0x4f00, True, False, True), (0x4f00, 0x5000, True, False, False), (0x6000, 0x7000, True, True, False)]
    assert split_executable(spans[:1], []) == spans[:1]
    code = [(0x1000, 0x2000, True, False, True)]
    assert split_executable(code, [(0x0, 0x3000)]) == [(0x1000, 0x2000, True, False, False)]
    assert split_executable(code, [(0x3000, 0x4000)]) == code


def test_empty_executable_spans_inside_data_are_dropped():
    """A zero-length (or inverted) executable span inside a data section gives no piece, like any empty span."""
    data = [(0x80, 0x200)]
    assert split_executable([(0x100, 0x100, True, False, True)], data) == []
    assert split_executable([(0x180, 0x100, True, False, True)], data) == []
    assert split_executable([(0x100, 0x100, True, False, False), (0x180, 0x100, True, True, False)], data) == []
    assert split_executable([(0x100, 0x100, True, False, True), (0x1f0, 0x210, True, False, True)], data) == [
        (0x1f0, 0x200, True, False, False), (0x200, 0x210, True, False, True)]
