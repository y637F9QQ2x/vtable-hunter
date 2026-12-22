"""Offline stand-in for the parts of the Binary Ninja Python API this plugin uses (tests only).

Signatures follow the real API (``tests/test_api_conformance.py`` compares
them with Binary Ninja 6.0's Python sources when an installation is found),
so a wrong argument list fails here as it would in the product.
Module-level lists record what the plugin did; ``_reset_all()`` clears every
piece of shared state between tests.

The views model what the plugin reads and writes: segments, sections,
symbols, functions (address ranges, parameter variables, function types and
Medium Level IL instruction lists), ranged code and data references, data
variables, named types (structures built with ``StructureBuilder``, named
type references, pointers and function types), comments, tags, metadata and
undo transactions that really revert on an exception.
"""

from __future__ import annotations

import enum
import json
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

FAKE = True

# --------------------------------------------------------------------------- enums (values copied from enums.py)


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class MetadataStoreFlag(enum.IntFlag):
    MetadataStoreEphemeral = 0
    MetadataStorePersistent = 1
    MetadataStoreMarksAnalysisChanged = 2


class TypeClass(enum.IntEnum):
    VoidTypeClass = 0
    BoolTypeClass = 1
    IntegerTypeClass = 2
    FloatTypeClass = 3
    StructureTypeClass = 4
    EnumerationTypeClass = 5
    PointerTypeClass = 6
    ArrayTypeClass = 7
    FunctionTypeClass = 8
    VarArgsTypeClass = 9
    ValueTypeClass = 10
    NamedTypeReferenceClass = 11
    WideCharTypeClass = 12


class NamedTypeReferenceClass(enum.IntEnum):
    UnknownNamedTypeClass = 0
    TypedefNamedTypeClass = 1
    ClassNamedTypeClass = 2
    StructNamedTypeClass = 3
    UnionNamedTypeClass = 4
    EnumNamedTypeClass = 5


class StructureVariant(enum.IntEnum):
    ClassStructureType = 0
    StructStructureType = 1
    UnionStructureType = 2


class MediumLevelILOperation(enum.IntEnum):
    MLIL_NOP = 0
    MLIL_SET_VAR = 1
    MLIL_SET_VAR_FIELD = 2
    MLIL_SET_VAR_SPLIT = 3
    MLIL_LOAD = 6
    MLIL_LOAD_STRUCT = 7
    MLIL_STORE = 8
    MLIL_STORE_STRUCT = 9
    MLIL_VAR = 10
    MLIL_VAR_FIELD = 11
    MLIL_ADDRESS_OF = 13
    MLIL_ADDRESS_OF_FIELD = 14
    MLIL_CONST = 17
    MLIL_CONST_PTR = 19
    MLIL_EXTERN_PTR = 20
    MLIL_IMPORT = 22
    MLIL_ADD = 23
    MLIL_SUB = 25
    MLIL_SX = 50
    MLIL_ZX = 51
    MLIL_LOW_PART = 52
    MLIL_CALL = 56
    MLIL_CALL_UNTYPED = 57
    MLIL_RET = 64
    MLIL_SYSCALL = 81
    MLIL_SYSCALL_UNTYPED = 82
    MLIL_TAILCALL = 83
    MLIL_TAILCALL_UNTYPED = 84
    MLIL_INTRINSIC = 85


class VariableSourceType(enum.IntEnum):
    StackVariableSourceType = 0
    RegisterVariableSourceType = 1
    FlagVariableSourceType = 2


# --------------------------------------------------------------------------- shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
STATE: Dict[str, Any] = {"ui": False, "save_path": None}
SAVE_PROMPTS: List[tuple] = []  # (prompt, ext, default_name)


def _reset_all() -> None:
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    STATE["ui"] = False
    STATE["save_path"] = None
    SAVE_PROMPTS.clear()
    PluginCommand.reset()
    Settings.reset()


# --------------------------------------------------------------------------- logging


def _logger(level: str) -> Callable[..., None]:
    def write(text: Any, logger: str = "") -> None:
        LOG.append((level, str(text), logger))
    write.__name__ = f"log_{level}"
    return write


log_debug = _logger("debug")
log_info = _logger("info")
log_warn = _logger("warn")
log_error = _logger("error")
log_alert = _logger("alert")


# --------------------------------------------------------------------------- plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action,
                               "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable,
                             is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def find(cls, name: str) -> Dict[str, Any]:
        matches = [c for c in cls.registered if c["name"] == name]
        if len(matches) != 1:
            raise KeyError(f"{len(matches)} commands named {name!r}")
        return matches[0]


# --------------------------------------------------------------------------- settings


class Settings:
    """Dict-backed settings; values are stored per (key, resource id)."""

    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        if props["type"] == "number" and not props.get("minValue", 0) <= props["default"] <= \
                props.get("maxValue", props["default"]):
            raise ValueError(f"setting {key} has a default outside its range")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    def keys(self) -> List[str]:
        return sorted(self._schema)

    @staticmethod
    def _resource_id(resource: Any) -> Any:
        return None if resource is None else id(resource)

    def _get(self, key: str, resource: Any, expected: str) -> Any:
        props = self._schema[key]
        if props["type"] != expected:
            raise TypeError(f"{key} is a {props['type']} setting, not {expected}")
        for scope in (self._resource_id(resource), None):
            if (key, scope) in self._values:
                return self._values[(key, scope)]
        return props.get("default")

    def _set(self, key: str, value: Any, resource: Any, expected: str) -> bool:
        if self._schema.get(key, {}).get("type") != expected:
            raise TypeError(f"{key} is not a {expected} setting")
        self._values[(key, self._resource_id(resource))] = value
        return True

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource, "boolean"))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, resource, "number"))

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, "boolean")

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, value, resource, "number")


# --------------------------------------------------------------------------- background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        self.progress_history: List[str] = [initial_progress_text]

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "progress" and "progress_history" in self.__dict__:
            self.__dict__["progress_history"].append(value)
        object.__setattr__(self, name, value)

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    cancel_after: Optional[int] = None  # test hook: report cancelled after this many progress updates

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def __getattribute__(self, name: str) -> Any:
        if name == "cancelled":
            limit = type(self).cancel_after
            if limit is not None and len(object.__getattribute__(self, "progress_history")) > limit:
                return True
        return object.__getattribute__(self, name)

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Can not call run more than once per thread")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


# --------------------------------------------------------------------------- interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    return MessageBoxButtonResult.OKButton


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


def get_save_filename_input(prompt: str, ext: str = "", default_name: str = "") -> Optional[str]:
    """The answer the test put in ``STATE["save_path"]`` (``None``: the dialog was cancelled)."""
    SAVE_PROMPTS.append((prompt, ext, default_name))
    return STATE["save_path"]


# --------------------------------------------------------------------------- architectures


class CallingConvention:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"<calling convention: {self.name}>"


class Architecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian, instr_alignment: int = 1,
                 conventions: Sequence[str] = ("cdecl",)) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness
        self.instr_alignment = instr_alignment
        self._conventions = {c: CallingConvention(c) for c in conventions}

    @property
    def calling_conventions(self) -> Dict[str, CallingConvention]:
        return dict(self._conventions)

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class Platform:
    """``thumb``: the associated platform for odd (Thumb) addresses, as ARM platforms have in Binary Ninja."""

    def __init__(self, name: str, arch: Optional[Architecture] = None, thumb: Optional["Platform"] = None) -> None:
        self.name = name
        self.arch = arch
        self.thumb = thumb

    def get_associated_platform_by_address(self, addr: int) -> Tuple["Platform", int]:
        """Like the real API: an odd address on ARM selects the Thumb platform and drops the low bit."""
        if self.thumb is not None and addr & 1:
            return self.thumb, addr & ~1
        return self, addr

    def __repr__(self) -> str:
        return f"<platform: {self.name}>"


# --------------------------------------------------------------------------- names and types


class QualifiedName:
    """Like ``types.QualifiedName``: ``name`` is the component list; equal to its string and list forms."""

    def __init__(self, name: Any = None, join: str = "::") -> None:
        if isinstance(name, QualifiedName):
            self._name = list(name.name)
        elif isinstance(name, (list, tuple)):
            self._name = [str(n) for n in name]
        elif isinstance(name, bytes):
            self._name = [name.decode("utf-8")]
        else:
            self._name = [] if name is None else [str(name)]
        self._join = join

    @property
    def name(self) -> List[str]:
        return list(self._name)

    def __str__(self) -> str:
        return self._join.join(self._name)

    def __repr__(self) -> str:
        return repr(str(self))

    def __len__(self) -> int:
        return len(self._name)

    def __hash__(self) -> int:
        return hash(tuple(self._name))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QualifiedName):
            return self._name == other._name
        if isinstance(other, str):
            return str(self) == other
        if isinstance(other, list):
            return self._name == other
        return NotImplemented


class BoolWithConfidence:
    def __init__(self, value: bool, confidence: int = 255) -> None:
        self.value = bool(value)
        self.confidence = confidence

    def __bool__(self) -> bool:
        return self.value


class Type:
    """An immutable type; ``type_class`` says which kind."""

    type_class = TypeClass.VoidTypeClass

    def __init__(self, width: int = 0, text: str = "void") -> None:
        self.width = width
        self.text = text

    def immutable_copy(self) -> "Type":
        return self

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<type: {self.text}>"

    @staticmethod
    def void() -> "VoidType":
        return VoidType()

    @staticmethod
    def int(width: int, sign: bool = True, alternate_name: str = "") -> "IntegerType":
        return IntegerType(width, sign)

    @staticmethod
    def array(type: "Type", count: int) -> "ArrayType":
        if not isinstance(type, Type) or not isinstance(count, int) or count < 0:
            raise TypeError("Type.array needs a Type and a count")
        return ArrayType(type, count)

    @staticmethod
    def pointer(arch: Optional[Architecture], type: "Type", const: Any = False, volatile: Any = False,
                ref_type: Any = None, width: Optional[int] = None) -> "PointerType":
        if arch is None and width is None:
            raise ValueError("Must specify either an architecture or a width to create a pointer")
        if not isinstance(type, Type):
            raise TypeError("a pointer needs a target Type")
        return PointerType(type, width if width is not None else arch.address_size)

    @staticmethod
    def function(ret: Optional["Type"] = None, params: Optional[Sequence[Any]] = None,
                 calling_convention: Optional[CallingConvention] = None, variable_arguments: Any = False,
                 stack_adjust: Any = None) -> "FunctionType":
        if ret is not None and not isinstance(ret, Type):
            raise TypeError("the return type must be a Type")
        if calling_convention is not None and not isinstance(calling_convention, CallingConvention):
            raise TypeError("a calling convention object is needed")
        parameters = []
        for param in params or []:
            if isinstance(param, FunctionParameter):
                parameters.append(param)
            elif isinstance(param, Type):
                parameters.append(FunctionParameter(param))
            elif isinstance(param, tuple) and len(param) == 2:
                parameters.append(FunctionParameter(param[0], param[1]))
            else:
                raise ValueError(f"unsupported parameter {param!r}")
        for param in parameters:
            if not isinstance(param.type, Type):
                raise TypeError("parameter types must be Types")
        return FunctionType(ret if ret is not None else VoidType(), parameters, calling_convention,
                            bool(variable_arguments), stack_adjust=stack_adjust)

    @staticmethod
    def structure_type(structure: "StructureBuilder") -> "StructureType":
        if not isinstance(structure, StructureBuilder):
            raise TypeError("structure_type needs a StructureBuilder")
        return structure.immutable_copy()

    @staticmethod
    def named_type_reference(type_class: NamedTypeReferenceClass, name: Any, type_id: Optional[str] = None,
                             alignment: int = 1, width: int = 0, const: Any = False,
                             volatile: Any = False) -> "NamedTypeReferenceType":
        if not isinstance(type_class, NamedTypeReferenceClass):
            raise ValueError("named_type_class must be a NamedTypeReferenceClass")
        return NamedTypeReferenceType(QualifiedName(name), type_class, type_id)

    @staticmethod
    def named_type_from_type(name: Any, type: "Type") -> "NamedTypeReferenceType":
        return NamedTypeReferenceType(QualifiedName(name), NamedTypeReferenceClass.TypedefNamedTypeClass, None)


class VoidType(Type):
    type_class = TypeClass.VoidTypeClass


class IntegerType(Type):
    type_class = TypeClass.IntegerTypeClass

    def __init__(self, width: int, signed: bool = True) -> None:
        super().__init__(width, f"{'' if signed else 'u'}int{8 * width}_t")


class ArrayType(Type):
    type_class = TypeClass.ArrayTypeClass

    def __init__(self, element: Type, count: int) -> None:
        super().__init__(element.width * count, f"{element.text}[{count:#x}]")
        self.element_type = element
        self.count = count


class PointerType(Type):
    type_class = TypeClass.PointerTypeClass

    def __init__(self, target: Type, width: int) -> None:
        super().__init__(width, f"{target.text}*")
        self.target = target


class FunctionParameter:
    def __init__(self, type: Any, name: str = "", location: Any = None, source: Any = None) -> None:
        self.type = type
        self.name = name
        self.location = location
        self.location_source = source if source is not None else ("custom" if location is not None else "default")

    def __repr__(self) -> str:
        return f"{self.type} {self.name}".strip()


class FunctionType(Type):
    type_class = TypeClass.FunctionTypeClass

    def __init__(self, return_value: Type, parameters: List[FunctionParameter],
                 calling_convention: Optional[CallingConvention] = None, variable_arguments: bool = False, *,
                 stack_adjust: Any = None, can_return: bool = True, pure: bool = False) -> None:
        params = ", ".join(repr(p) for p in parameters)
        super().__init__(0, f"{return_value.text} ({params})")
        self.return_value = return_value
        self._parameters = list(parameters)
        self.calling_convention = calling_convention
        self.has_variable_arguments = BoolWithConfidence(variable_arguments)
        self.stack_adjustment = stack_adjust if stack_adjust is not None else 0
        self.can_return = BoolWithConfidence(can_return)
        self.pure = BoolWithConfidence(pure)

    @property
    def parameters(self) -> List[FunctionParameter]:
        return list(self._parameters)

    def mutable_copy(self) -> "FunctionBuilder":
        return FunctionBuilder(self)


class FunctionBuilder:
    """A mutable copy of a function type: every attribute is kept, the parameters can be replaced."""

    type_class = TypeClass.FunctionTypeClass

    def __init__(self, source: FunctionType) -> None:
        self._source = source
        self._parameters = list(source.parameters)

    @property
    def parameters(self) -> List[FunctionParameter]:
        return list(self._parameters)

    @parameters.setter
    def parameters(self, params: List[FunctionParameter]) -> None:
        if not all(isinstance(p, FunctionParameter) and isinstance(p.type, Type) for p in params):
            raise ValueError("parameters are FunctionParameters with Types")
        self._parameters = list(params)

    def immutable_copy(self) -> FunctionType:
        source = self._source
        return FunctionType(source.return_value, self._parameters, source.calling_convention,
                            source.has_variable_arguments.value, stack_adjust=source.stack_adjustment,
                            can_return=source.can_return.value, pure=source.pure.value)


class StructureMember:
    def __init__(self, type: Type, name: str, offset: int) -> None:
        self.type = type
        self.name = name
        self.offset = offset

    def __repr__(self) -> str:
        return f"<member {self.offset:#x} {self.type} {self.name}>"


class StructureType(Type):
    type_class = TypeClass.StructureTypeClass

    def __init__(self, members: Sequence[StructureMember], width: int) -> None:
        super().__init__(width, "struct")
        self._members = list(members)

    @property
    def members(self) -> List[StructureMember]:
        return list(self._members)

    def mutable_copy(self) -> "StructureBuilder":
        builder = StructureBuilder(self.width)
        builder._members = [StructureMember(m.type, m.name, m.offset) for m in self._members]
        return builder


class StructureBuilder:
    def __init__(self, width: int = 0) -> None:
        self._members: List[StructureMember] = []
        self._width = width

    @classmethod
    def create(cls, members: Optional[Sequence[Any]] = None, type: StructureVariant = StructureVariant.StructStructureType,
               packed: bool = False, width: Optional[int] = None, platform: Any = None,
               confidence: int = 255) -> "StructureBuilder":
        builder = cls(width or 0)
        for member in members or []:
            builder.insert(builder.width, member[0], member[1])
        return builder

    def insert(self, offset: int, type: Type, name: str = "", overwrite_existing: bool = True, access: Any = None,
               scope: Any = None, bit_position: int = 0, bit_width: int = 0) -> None:
        if not isinstance(type, Type):
            raise TypeError("structure members are Types")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("member offsets are non-negative ints")
        if not isinstance(name, str):
            raise TypeError("member names are str")
        if any(m.offset == offset for m in self._members) and not overwrite_existing:
            raise ValueError("a member exists at that offset")
        self._members = [m for m in self._members if m.offset != offset] + [StructureMember(type, name, offset)]
        self._members.sort(key=lambda m: m.offset)
        self._width = max(self._width, offset + type.width)

    @property
    def members(self) -> List[StructureMember]:
        return list(self._members)

    @property
    def width(self) -> int:
        return self._width

    @width.setter
    def width(self, value: int) -> None:
        if not isinstance(value, int) or value < 0:
            raise ValueError("width is a non-negative int")
        self._width = value

    def immutable_copy(self) -> StructureType:
        return StructureType(self._members, self._width)


class NamedTypeReferenceType(Type):
    type_class = TypeClass.NamedTypeReferenceClass

    def __init__(self, name: QualifiedName, named_type_class: NamedTypeReferenceClass, type_id: Optional[str]) -> None:
        super().__init__(0, f"struct {name}")
        self._name = name
        self.named_type_class = named_type_class
        self.type_id = type_id or ""

    @property
    def name(self) -> QualifiedName:
        return self._name


# --------------------------------------------------------------------------- symbols


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        if isinstance(sym_type, str):
            sym_type = SymbolType[sym_type]
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal
        self.auto = auto

    @property
    def name(self) -> str:
        return self.raw_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.name!r} @ {self.address:#x}{' (auto)' if self.auto else ''}>"


class Symbol(CoreSymbol):
    def __init__(self, sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, namespace=None,
                 ordinal=0):
        if not isinstance(short_name, str):
            raise TypeError("symbol names are strings")
        super().__init__(sym_type, addr, short_name, full_name, raw_name, binding, namespace, ordinal, auto=False)


def auto_symbol(sym_type: SymbolType, addr: int, name: str, raw_name: Optional[str] = None,
                full_name: Optional[str] = None) -> CoreSymbol:
    """Test helper: a symbol as analysis or a loader would create it."""
    return CoreSymbol(sym_type, addr, name, full_name, raw_name, auto=True)


# --------------------------------------------------------------------------- view objects


class Segment:
    def __init__(self, start: int, length: int,
                 flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable,
                 data_length: Optional[int] = None) -> None:
        self._start = start
        self._length = length
        self._data_length = length if data_length is None else data_length
        self.flags = int(flags)

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def length(self) -> int:
        return self._length

    @property
    def data_length(self) -> int:
        return self._data_length

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)


class Section:
    def __init__(self, name: str, start: int, length: int,
                 semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self._name = name
        self._start = start
        self._length = length
        self._semantics = semantics

    @property
    def name(self) -> str:
        return self._name

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def semantics(self) -> SectionSemantics:
        return self._semantics


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self._session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1

    @property
    def session_id(self) -> int:
        return self._session_id


class DataVariable:
    def __init__(self, address: int, type_obj: Type, auto_discovered: bool = False) -> None:
        self.address = address
        self.type = type_obj
        self.auto_discovered = auto_discovered


class ReferenceSource:
    def __init__(self, function: Optional["Function"], arch: Optional[Architecture], address: int) -> None:
        self.function = function
        self.arch = arch
        self.address = address


class AddressRange:
    def __init__(self, start: int, end: int) -> None:
        self.start = start
        self.end = end


class Variable:
    """A function variable; equal when function and identifier match (like the real ``Variable``)."""

    def __init__(self, func: Any, source_type: int, index: int, storage: int) -> None:
        self._function = func
        self.source_type = source_type
        self.index = index
        self.storage = storage

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Variable) and (self._function, self.source_type, self.index, self.storage) == \
            (other._function, other.source_type, other.index, other.storage)

    def __hash__(self) -> int:
        return hash((id(self._function), self.source_type, self.index, self.storage))

    def __repr__(self) -> str:
        return f"<var {self.index}>"


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self.name = name
        self.icon = icon


# --------------------------------------------------------------------------- Medium Level IL


class FakeMLILInstruction:
    """An MLIL instruction: an operation and named operands (``detailed_operands``, also attributes)."""

    def __init__(self, operation: MediumLevelILOperation, operands: Sequence[Tuple[str, Any]], address: int = 0,
                 instr_index: int = 0) -> None:
        self._operation = MediumLevelILOperation(operation)
        self._operands = list(operands)
        self._address = address
        self._instr_index = instr_index
        self.broken = False

    @property
    def operation(self) -> MediumLevelILOperation:
        if self.broken:
            raise RuntimeError("the core rejected this expression")
        return self._operation

    @property
    def detailed_operands(self) -> List[Tuple[str, Any, str]]:
        return [(name, value, "") for name, value in self._operands]

    @property
    def address(self) -> int:
        return self._address

    @property
    def instr_index(self) -> int:
        return self._instr_index

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        for operand, value in self.__dict__.get("_operands", ()):
            if operand == name:
                return value
        raise AttributeError(name)

    def __repr__(self) -> str:
        return f"<{self._operation.name} @ {self._address:#x}>"


class FakeMLILFunction:
    def __init__(self, source_function: Any, instructions: Sequence[FakeMLILInstruction]) -> None:
        self.source_function = source_function
        self._instructions = list(instructions)

    @property
    def instructions(self) -> Iterator[FakeMLILInstruction]:
        yield from self._instructions


# --------------------------------------------------------------------------- functions


class Function:
    def __init__(self, view: "BinaryView", start: int, platform: Optional[Platform] = None, length: int = 0x40) -> None:
        self._view = view
        self._start = start
        self._platform = platform
        self.ranges: List[Tuple[int, int]] = [(start, start + length)]
        self.params: List[Variable] = []
        self.il: Optional[List[FakeMLILInstruction]] = None
        self.il_error: Optional[BaseException] = None
        self.function_type: Optional[FunctionType] = None
        self.ranges_error: Optional[BaseException] = None

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def platform(self) -> Optional[Platform]:
        return self._platform

    @property
    def arch(self) -> Optional[Architecture]:
        return self._platform.arch if self._platform is not None else self._view.arch

    @property
    def symbol(self) -> CoreSymbol:
        found = self._view.get_symbol_at(self._start)
        return found if found is not None else auto_symbol(SymbolType.FunctionSymbol, self._start,
                                                           f"sub_{self._start:x}")

    @property
    def name(self) -> str:
        return self.symbol.name

    @property
    def lowest_address(self) -> int:
        return min(lo for lo, _hi in self.ranges)

    @property
    def highest_address(self) -> int:
        return max(hi for _lo, hi in self.ranges) - 1

    @property
    def address_ranges(self) -> List[AddressRange]:
        if self.ranges_error is not None:
            raise self.ranges_error
        return [AddressRange(lo, hi) for lo, hi in self.ranges]

    @property
    def parameter_vars(self) -> List[Variable]:
        return list(self.params)

    @property
    def mlil(self) -> Optional[FakeMLILFunction]:
        if self.il_error is not None:
            raise self.il_error
        return FakeMLILFunction(self, self.il) if self.il is not None else None

    @property
    def type(self) -> FunctionType:
        if self.function_type is not None:
            return self.function_type
        size = self.arch.address_size if self.arch is not None else 8
        return FunctionType(IntegerType(size), [FunctionParameter(IntegerType(size), "arg1")])

    def __repr__(self) -> str:
        return f"<func: {self._start:#x}>"


_METADATA_TYPES = (str, bytes, int, float, bool, list, tuple, dict)


def _check_metadata(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("metadata nests too deeply")
    if value is None or not isinstance(value, _METADATA_TYPES):
        raise ValueError(f"{type(value).__name__} cannot be stored as metadata")
    if isinstance(value, int) and not isinstance(value, bool) and not -(1 << 63) <= value < (1 << 64):
        raise ValueError("integer metadata must fit in 64 bits")
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, depth + 1)
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata dictionary keys must be strings")
            _check_metadata(item, depth + 1)


# --------------------------------------------------------------------------- views


class BinaryView:
    """Bytearray-backed view with the subset of ``BinaryView`` the plugin uses."""

    def __init__(self, data: bytes = b"", *, start: int = 0, arch: Optional[Architecture] = None,
                 platform: Optional[Platform] = None, segments: Optional[Sequence[Segment]] = None,
                 sections: Optional[Sequence[Section]] = None, view_type: str = "ELF",
                 filename: str = "sample.bin", parent_view: Optional["BinaryView"] = None) -> None:
        self._data = bytearray(data)
        self._start = start
        self.arch = arch if arch is not None else Architecture()
        self.platform = platform
        self.view_type = view_type
        self.file = FileMetadata(filename)
        self.parent_view = parent_view
        self._segments = list(segments) if segments is not None else [Segment(start, len(data))]
        self._sections = {s.name: s for s in (sections or [])}
        self.comments: Dict[int, str] = {}
        self._functions: Dict[int, Function] = {}
        self._user_symbols: Dict[int, CoreSymbol] = {}
        self._auto_symbols: Dict[int, List[CoreSymbol]] = {}
        self._metadata: Dict[str, Any] = {}
        self.user_types: Dict[QualifiedName, Type] = {}
        self.type_ids: Dict[QualifiedName, str] = {}
        self.data_vars: Dict[int, DataVariable] = {}
        self.tag_types: Dict[str, TagType] = {}
        self.tags: List[Tuple[int, str, str, bool]] = []
        self.code_refs: List[Tuple[int, int, Optional[int]]] = []  # (source, target, function start)
        self.data_refs: List[Tuple[int, int]] = []  # (source, target)
        self.undo_groups = 0
        self.reverted = 0
        self.mutations: List[tuple] = []
        self._snapshots: List[tuple] = []
        self.fail_symbols = False
        self.fail_refs = False
        self.fail_metadata = False
        self.fail_types: Optional[BaseException] = None

    # -- undo state
    def _snapshot(self) -> tuple:
        return (dict(self._user_symbols), dict(self.comments), dict(self._functions), dict(self.user_types),
                dict(self.type_ids), dict(self.data_vars), dict(self.tag_types), list(self.tags))

    def _restore(self, snap: tuple) -> None:
        (self._user_symbols, self.comments, self._functions, self.user_types, self.type_ids, self.data_vars,
         self.tag_types, self.tags) = snap
        self.reverted += 1

    @contextmanager
    def undoable_transaction(self):
        self.undo_groups += 1
        snap = self._snapshot()
        try:
            yield
        except Exception:
            self._restore(snap)
            raise

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self._snapshots.append(self._snapshot())
        return f"undo-{len(self._snapshots)}"

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_groups += 1
        if self._snapshots:
            self._snapshots.pop()

    def revert_undo_actions(self, id: Optional[str] = None) -> None:
        if self._snapshots:
            self._restore(self._snapshots.pop())

    # -- geometry / bytes
    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    @property
    def address_size(self) -> int:
        return self.arch.address_size if self.arch is not None else 8

    @property
    def endianness(self) -> Endianness:
        return self.arch.endianness if self.arch is not None else Endianness.LittleEndian

    def read(self, addr: int, length: int) -> bytes:
        lo = max(addr, self._start) - self._start
        hi = min(addr + length, self.end) - self._start
        return bytes(self._data[lo:hi]) if hi > lo and addr >= self._start else b""

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    @property
    def sections(self) -> Dict[str, Section]:
        return dict(self._sections)

    # -- references (test setup through add_code_ref / add_data_ref)
    def add_code_ref(self, source: int, target: int, function: Optional[int] = None) -> None:
        """Test helper (not part of the real API): an instruction at ``source`` references ``target``."""
        self.code_refs.append((source, target, function))

    def add_data_ref(self, source: int, target: int) -> None:
        """Test helper (not part of the real API): the pointer at ``source`` points to ``target``."""
        self.data_refs.append((source, target))

    def get_code_refs(self, addr: int, length: Optional[int] = None,
                      max_items: Optional[int] = None) -> Iterator[ReferenceSource]:
        if self.fail_refs:
            raise RuntimeError("references are not available")
        end = addr + (length if length is not None else 1)
        seen = set()
        for source, target, function in self.code_refs:
            if addr <= target < end and (source, function) not in seen:
                if max_items is not None and len(seen) >= max_items:
                    return
                seen.add((source, function))
                func = self._functions.get(function) if function is not None else None
                yield ReferenceSource(func, self.arch, source)

    def get_code_refs_from(self, addr: int, func: Optional[Function] = None, arch: Optional[Architecture] = None,
                           length: Optional[int] = None) -> List[int]:
        end = addr + (length if length is not None else 1)
        out = []
        for source, target, function in self.code_refs:
            if addr <= source < end and (func is None or function == func.start) and target not in out:
                out.append(target)
        return out

    def get_data_refs(self, addr: int, length: Optional[int] = None,
                      max_items: Optional[int] = None) -> Iterator[int]:
        end = addr + (length if length is not None else 1)
        seen: List[int] = []
        for source, target in self.data_refs:
            if addr <= target < end and source not in seen:
                if max_items is not None and len(seen) >= max_items:
                    return
                seen.append(source)
                yield source

    def get_data_refs_from(self, addr: int, length: Optional[int] = None) -> Iterator[int]:
        end = addr + (length if length is not None else 1)
        for source, target in self.data_refs:
            if addr <= source < end:
                yield target

    # -- functions
    @property
    def functions(self) -> List[Function]:
        return [self._functions[a] for a in sorted(self._functions)]

    def add_fake_function(self, start: int, length: int = 0x40) -> Function:
        """Test helper (not part of the real API): a function found by analysis."""
        func = Function(self, start, self.platform, length)
        self._functions[start] = func
        return func

    def get_function_at(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        return self._functions.get(addr)

    def create_user_function(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        if plat is None:
            if self.platform is None:
                raise Exception("Attempting to call create_user_function with no specified platform")
            plat = self.platform
        if not self._start <= addr < self.end:
            return None
        func = Function(self, addr, plat)
        self._functions[addr] = func
        self.mutations.append(("function", addr))
        return func

    # -- symbols
    def define_user_symbol(self, sym: CoreSymbol) -> None:
        if not isinstance(sym, CoreSymbol):
            raise TypeError("define_user_symbol needs a Symbol")
        self._user_symbols[sym.address] = sym
        self.mutations.append(("symbol", sym.address))

    def define_auto_symbol(self, sym: CoreSymbol) -> None:
        sym.auto = True
        self._auto_symbols.setdefault(sym.address, []).append(sym)

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        if addr in self._user_symbols:
            return self._user_symbols[addr]
        found = self._auto_symbols.get(addr)
        return found[0] if found else None

    def get_symbols(self, start: Optional[int] = None, length: Optional[int] = None,
                    namespace: Any = None) -> List[CoreSymbol]:
        if self.fail_symbols:
            raise RuntimeError("symbols are not available")
        out = list(self._user_symbols.values())
        for symbols in self._auto_symbols.values():
            out.extend(symbols)
        if start is not None:
            out = [s for s in out if start <= s.address < start + (length or 1)]
        return sorted(out, key=lambda s: s.address)

    @property
    def symbols(self) -> Dict[str, List[CoreSymbol]]:
        result: Dict[str, List[CoreSymbol]] = {}
        for sym in self.get_symbols() if not self.fail_symbols else []:
            result.setdefault(sym.name, []).append(sym)
        return result

    # -- metadata
    def store_metadata(self, key: str, md: Any,
                       flags: Any = MetadataStoreFlag.MetadataStorePersistent
                       | MetadataStoreFlag.MetadataStoreMarksAnalysisChanged,
                       isAuto: Optional[bool] = None) -> None:
        if self.fail_metadata:
            raise RuntimeError("metadata cannot be stored")
        _check_metadata(md)
        self._metadata[key] = json.loads(json.dumps(md))

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    # -- comments
    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        if not isinstance(comment, str):
            raise TypeError("comments are str")
        self.mutations.append(("comment", addr))
        self.comments[addr] = comment

    # -- tags
    def get_tag_type(self, name: str) -> Optional[TagType]:
        return self.tag_types.get(name)

    def create_tag_type(self, name: str, icon: str) -> TagType:
        tag_type = TagType(name, icon)
        self.tag_types[name] = tag_type
        return tag_type

    def add_tag(self, addr: int, tag_type_name: str, data: str, user: bool = True) -> None:
        if self.get_tag_type(tag_type_name) is None:
            return  # as in Binary Ninja: nothing happens without the tag type
        self.tags.append((addr, tag_type_name, data, user))

    # -- types and data variables
    def define_user_type(self, name: Any, type_obj: Any) -> None:
        if self.fail_types is not None:
            raise self.fail_types
        if not isinstance(type_obj, Type):
            raise TypeError("define_user_type needs a Type")
        qualified = QualifiedName(name)
        if not len(qualified):
            raise ValueError("a type needs a name")
        self.user_types[qualified] = type_obj
        self.type_ids.setdefault(qualified, f"id-{len(self.type_ids) + 1}")
        self.mutations.append(("type", str(qualified)))

    def get_type_by_name(self, name: Any) -> Optional[Type]:
        return self.user_types.get(QualifiedName(name))

    def get_type_id(self, name: Any) -> str:
        qualified = QualifiedName(name)
        return self.type_ids.get(qualified, "") if qualified in self.user_types else ""

    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[DataVariable]:
        if not isinstance(var_type, Type):
            raise TypeError("define_user_data_var needs a Type here")
        self.data_vars[addr] = DataVariable(addr, var_type, False)
        self.mutations.append(("data_var", addr))
        return self.data_vars[addr]

    def add_auto_data_var(self, addr: int, var_type: Type) -> DataVariable:
        """Test helper (not part of the real API): a data variable analysis or a loader created."""
        self.data_vars[addr] = DataVariable(addr, var_type, True)
        return self.data_vars[addr]

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self.data_vars.get(addr)

    def get_previous_data_var_start_before(self, addr: int) -> int:
        """The start of the closest data variable below ``addr``; ``addr`` itself when there is none."""
        found = [a for a in self.data_vars if a < addr]
        return max(found) if found else addr

    def get_next_data_var_start_after(self, addr: int) -> int:
        """The start of the closest data variable above ``addr``; the end of the view when there is none."""
        found = [a for a in self.data_vars if a > addr]
        return min(found) if found else self.end

    # -- reports
    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))


FakeBinaryView = BinaryView
