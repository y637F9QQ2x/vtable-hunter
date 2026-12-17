"""Fake Binary Ninja views built from ``vtfixtures`` scenarios, with Medium Level IL for every body."""

from __future__ import annotations

from typing import Dict, List, Optional

import binaryninja as bn

from vtable_hunter.core.model import CONST, DATA, MSVC, RELRO

from vtfixtures import (CALL, GOT_STORE, OBJ_LOCAL, OBJ_NEW, STORE, STYLE_COPY, STYLE_DIRECT, STYLE_STRUCT, Body,
                        Scenario)

Op = bn.MediumLevelILOperation


def il(op: Op, address: int = 0, index: int = 0, **operands) -> bn.FakeMLILInstruction:
    return bn.FakeMLILInstruction(op, list(operands.items()), address, index)


def var(v) -> bn.FakeMLILInstruction:
    return il(Op.MLIL_VAR, src=v, var=v)


def const_ptr(value: int) -> bn.FakeMLILInstruction:
    return il(Op.MLIL_CONST_PTR, constant=value)


def const(value: int) -> bn.FakeMLILInstruction:
    return il(Op.MLIL_CONST, constant=value)


def add(left, right) -> bn.FakeMLILInstruction:
    return il(Op.MLIL_ADD, left=left, right=right)


def load(src) -> bn.FakeMLILInstruction:
    return il(Op.MLIL_LOAD, src=src)


def pointer(base, offset: int):
    return base if not offset else add(base, const(offset))


def arch_for(sc: Scenario) -> bn.Architecture:
    endian = bn.Endianness.BigEndian if sc.big_endian else bn.Endianness.LittleEndian
    if sc.thumb:
        return bn.Architecture("armv7eb" if sc.big_endian else "armv7", 4, endian, 4)
    if sc.ptrsize == 4 and sc.big_endian:
        return bn.Architecture("ppc", 4, endian, 4)
    if sc.ptrsize == 4:
        return bn.Architecture("x86", 4, endian, 1, ("cdecl", "stdcall", "thiscall", "fastcall"))
    return bn.Architecture("x86_64", 8, endian, 1, ("win64", "sysv"))


def address_of(local, offset: int) -> bn.FakeMLILInstruction:
    if offset:
        return il(Op.MLIL_ADDRESS_OF_FIELD, src=local, offset=offset)
    return il(Op.MLIL_ADDRESS_OF, src=local)


def _local_ops(sc: Scenario, func: bn.Function, body: Body, emit) -> None:
    """A constructor inlined into a function that builds a local object: ``var_80`` is the object."""
    local = bn.Variable(func, bn.VariableSourceType.StackVariableSourceType, 103, -0x80)
    reg = bn.Variable(func, 1, 101, 101)
    for number, op in enumerate(body.ops):
        site = Scenario.site(body, number)
        if op[0] in (STORE, GOT_STORE):
            if op[0] == STORE:
                value = const_ptr(op[2])
            else:
                emit(Op.MLIL_SET_VAR, site - 4, dest=reg, src=load(const_ptr(op[2])))
                emit(Op.MLIL_SET_VAR, site - 2, dest=reg, src=add(var(reg), const(op[3])))
                value = var(reg)
            if op[1]:
                emit(Op.MLIL_SET_VAR_FIELD, site, dest=local, offset=op[1], src=value)
            else:
                emit(Op.MLIL_SET_VAR, site, dest=local, src=value)
        elif op[0] == CALL:
            emit(Op.MLIL_CALL, site, output=[], dest=const_ptr(op[1]), params=[address_of(local, op[2])])
    # the object is used after its construction: use_object(0, &var_80)
    emit(Op.MLIL_CALL, body.function + 0x18, output=[], dest=const_ptr(sc.consumer()),
         params=[const(0), address_of(local, 0)])


def mlil_for(sc: Scenario, func: bn.Function, body: Body) -> List[bn.FakeMLILInstruction]:
    """IL for ``body``: ``this`` is parameter 0 (or a new or local object); each op is written in the body's style."""
    this = func.params[0]
    copy = bn.Variable(func, 1, 100, 100)
    reg = bn.Variable(func, 1, 101, 101)
    out: List[bn.FakeMLILInstruction] = []
    index = 0

    def emit(op: Op, address: int, **operands) -> None:
        nonlocal index
        out.append(il(op, address, index, **operands))
        index += 1

    if body.obj == OBJ_LOCAL:
        _local_ops(sc, func, body, emit)
        emit(Op.MLIL_RET, body.function + 0x1C)
        return out
    base = this
    if body.obj == OBJ_NEW:  # this = operator new(size): an untyped call, as in stripped code
        base = bn.Variable(func, 1, 102, 102)
        emit(Op.MLIL_CALL_UNTYPED, body.function + 2, output=[base], dest=const_ptr(sc.allocator()),
             params=[const(0x40)], stack=None)
        if body.style == STYLE_COPY:
            emit(Op.MLIL_SET_VAR, body.function + 4, dest=copy, src=var(base))
            base = copy
    elif body.style == STYLE_COPY:
        emit(Op.MLIL_SET_VAR, body.function, dest=copy, src=var(this))
        base = copy
    for number, op in enumerate(body.ops):
        site = Scenario.site(body, number)
        if op[0] == STORE:
            _kind, offset, table = op
            if body.style == STYLE_STRUCT:
                emit(Op.MLIL_STORE_STRUCT, site, dest=var(base), offset=offset, src=const_ptr(table))
            elif body.style == STYLE_DIRECT:
                emit(Op.MLIL_STORE, site, dest=pointer(var(base), offset), src=const_ptr(table))
            else:
                emit(Op.MLIL_SET_VAR, site - 4, dest=reg, src=const_ptr(table))
                emit(Op.MLIL_STORE, site, dest=pointer(var(base), offset), src=var(reg))
        elif op[0] == GOT_STORE:
            _kind, offset, slot, delta = op
            emit(Op.MLIL_SET_VAR, site - 4, dest=reg, src=load(const_ptr(slot)))
            emit(Op.MLIL_SET_VAR, site - 2, dest=reg, src=add(var(reg), const(delta)))
            emit(Op.MLIL_STORE, site, dest=pointer(var(base), offset), src=var(reg))
        elif op[0] == CALL:
            _kind, callee, offset = op
            emit(Op.MLIL_CALL, site, output=[reg], dest=const_ptr(callee), params=[pointer(var(base), offset)])
    emit(Op.MLIL_RET, body.function + 0x1C)
    return out


def view_from_scenario(sc: Scenario, *, platform: Optional[str] = None, with_il: bool = True,
                       filename: str = "/samples/app") -> bn.BinaryView:
    """A view whose segments, sections, symbols, functions, references and IL are the scenario's."""
    image = sc.image()
    lo = min(sc.extern_base, image.start) if sc.externs else image.start
    hi = image.end
    data = bytearray(hi - lo)
    for region in image.regions:
        data[region.start - lo:region.end - lo] = region.data
    arch = arch_for(sc)
    windows = sc.abi == MSVC
    thumb = bn.Platform("linux-thumb2", bn.Architecture("thumb2", 4, arch.endianness, 2)) if sc.thumb else None
    plat = bn.Platform(platform or (("windows-" if windows else "linux-") + arch.name), arch, thumb)
    segments = []
    sections = []
    if sc.externs:
        segments.append(bn.Segment(sc.extern_base, 0x1000, bn.SegmentFlag.SegmentReadable))
        sections.append(bn.Section("extern", sc.extern_base, 0x1000, bn.SectionSemantics.ExternalSectionSemantics))
    code = image.regions[0]
    segments.append(bn.Segment(code.start, len(code.data), bn.SegmentFlag.SegmentReadable |
                               bn.SegmentFlag.SegmentExecutable))
    sections.append(bn.Section(".text", code.start, len(code.data), bn.SectionSemantics.ReadOnlyCodeSectionSemantics))
    semantics = {CONST: bn.SectionSemantics.ReadOnlyDataSectionSemantics,
                 RELRO: bn.SectionSemantics.ReadWriteDataSectionSemantics,
                 DATA: bn.SectionSemantics.ReadWriteDataSectionSemantics}
    for section in sc.sections:
        if not section.data:
            continue
        flags = bn.SegmentFlag.SegmentReadable | (bn.SegmentFlag.SegmentWritable if section.writable else 0)
        segments.append(bn.Segment(section.base, len(section.data), flags))
        sections.append(bn.Section(section.name, section.base, len(section.data), semantics[section.kind]))
    view = bn.BinaryView(bytes(data), start=lo, arch=arch, platform=plat, segments=segments, sections=sections,
                         view_type="PE" if windows else "ELF", filename=filename)
    for start, size in sc.functions.items():
        func = view.add_fake_function(start, size)
        func.params = [bn.Variable(func, 1, 0, 0), bn.Variable(func, 1, 1, 1)]
    for address, name in sc.function_names.items():
        if address in sc.functions:
            view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.FunctionSymbol, address, name))
    for address, name in sc.externs.items():
        view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.ExternalSymbol, address, name))
    for address, name, raw in sc.symbols:
        view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, address, name or raw, name or raw,
                                              raw or name))
    refs, _stores, _calls = sc.facts()
    for target, info in refs.items():
        for site, function in info.code_sites:
            view.add_code_ref(site, target, function)
    for source, target in sc.data_refs:
        view.add_data_ref(source, target)
    if with_il:
        for body in sc.bodies:
            func = view.get_function_at(body.function)
            func.il = mlil_for(sc, func, body)
    return view


def by_address(view: bn.BinaryView) -> Dict[int, str]:
    """Test helper: the current symbol names of the view by address."""
    return {symbol.address: symbol.name for symbol in view.get_symbols()}
