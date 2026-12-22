"""Vptr stores and constructor calls in one function's Medium Level IL, read in instruction order.

The walk never imports Binary Ninja: it reads instructions the way the
Python API presents them (``operation.name`` and named operands such as
``dest``, ``src``, ``offset``, ``params``, ``output``) and variables by
their ``source_type``, ``index`` and ``storage``.  Pointers in memory are
read through the ``load`` callback, which answers only for memory that is
safe to fold (read-only data and the GOT).

What it records:

* a store of a table address into ``[p + offset]`` (``MLIL_STORE``,
  ``MLIL_STORE_STRUCT``), where ``p`` is followed through copies,
  constant offsets, parameters, call results and the addresses of locals;
* a table address written into a stack variable or a field of one
  (``MLIL_SET_VAR`` / ``MLIL_SET_VAR_FIELD``): the inlined constructor of a
  local object, when the function takes that variable's address somewhere
  (a stack slot that only holds a table address is a pointer, not an object);
* a call with ``p + offset`` as its first argument (a base constructor).

Each pointer gets a *root* (a parameter index below ``FIRST_ROOT``, else a
number of its own) and a kind (:data:`~vtable_hunter.core.model.BASE_KINDS`).
The work is capped (instructions, calls and stores per function, expression
depth) and ``should_cancel`` is polled every ``IL_POLL`` instructions.
"""

from __future__ import annotations

from typing import AbstractSet, Callable, Dict, Iterable, List, Optional, Set, Tuple

from .errors import AnalysisCancelled
from .model import BASE_GLOBAL, BASE_LOCAL, BASE_NEW, BASE_PARAM, CtorCall, VptrStore

__all__ = ["CALLS", "FIRST_ROOT", "IL_POLL", "STACK_VARIABLE", "WRITERS", "Walker", "is_stack_variable",
           "operation", "variable_key"]

#: Root keys below this are parameter indices.
FIRST_ROOT = 1000
#: IL instructions read between two cancellation checks.
IL_POLL = 4096
#: ``VariableSourceType.StackVariableSourceType``.
STACK_VARIABLE = 0
_CASTS = ("MLIL_ZX", "MLIL_SX", "MLIL_LOW_PART")
#: Calls whose first parameter may be ``this`` and whose outputs are new pointers.
CALLS = ("MLIL_CALL", "MLIL_TAILCALL", "MLIL_CALL_UNTYPED", "MLIL_TAILCALL_UNTYPED")
#: Other operations that write variables with values the walk cannot follow.
WRITERS = ("MLIL_SYSCALL", "MLIL_SYSCALL_UNTYPED", "MLIL_INTRINSIC")


def operation(expr: object) -> str:
    """The operation name of an IL expression ("" when it cannot be read)."""
    try:
        return expr.operation.name  # type: ignore[attr-defined]
    except Exception:  # an expression the core refuses to describe
        return ""


def _var(expr: object) -> object:
    found = getattr(expr, "src", None)
    return found if found is not None else getattr(expr, "var", None)


def variable_key(var: object) -> object:
    """A cheap dictionary key for a variable of the function being walked.

    Every variable of one walk belongs to the same function, so its source
    type, index and storage identify it; hashing the variable object itself
    would hash its function too, which costs several core calls per lookup.
    """
    try:
        return (int(var.source_type), var.index, var.storage)  # type: ignore[attr-defined]
    except Exception:  # not a variable: the object is its own key
        return var


def is_stack_variable(var: object) -> bool:
    try:
        return int(var.source_type) == STACK_VARIABLE  # type: ignore[attr-defined]
    except Exception:  # not a variable
        return False


class Walker:
    """Constants and pointer roots of one function's variables, in instruction order (see the module doc)."""

    def __init__(self, start: int, parameters: Iterable[object], targets: AbstractSet[int], ptrsize: int,
                 load: Callable[[int], Optional[int]], *, should_cancel: Optional[Callable[[], bool]] = None,
                 max_instructions: int = 100_000, max_calls: int = 256, max_stores: int = 4096,
                 max_depth: int = 16) -> None:
        self.start = start
        self.targets = targets
        self.ptrsize = ptrsize
        self.load = load
        self.should_cancel = should_cancel
        self.max_instructions = max_instructions
        self.max_calls = max_calls
        self.max_stores = max_stores
        self.max_depth = max_depth
        self.mask = (1 << (8 * ptrsize)) - 1
        self.params: Dict[object, int] = {}
        for index, var in enumerate(parameters):
            self.params.setdefault(variable_key(var), index)
        self.alias: Dict[object, Tuple[int, int]] = {}
        self.consts: Dict[object, int] = {}
        self.roots: Dict[object, int] = {}
        self.kinds: Dict[int, str] = {}
        #: Stack variables whose address the function takes (an object, not a pointer kept on the stack).
        self.address_taken: Set[object] = set()
        #: Stores into stack variables, kept only for variables whose address is taken somewhere.
        self.local_stores: List[Tuple[object, VptrStore]] = []
        #: More stores than ``max_stores`` were found (the rest were not recorded).
        self.clipped = False
        #: Direct calls with a first argument that were not read because ``max_calls`` were recorded already.
        self.calls_clipped = 0

    # ------------------------------------------------------------------ roots

    def _root(self, identity: object, kind: str = "") -> int:
        key = self.roots.get(identity)
        if key is None:
            key = self.roots[identity] = FIRST_ROOT + len(self.roots)
            if kind:
                self.kinds[key] = kind
        return key

    def _stack_root(self, var: object) -> int:
        """The local object that a stack variable is (its address is taken, or its fields are written)."""
        return self._root(("stack", variable_key(var)), BASE_LOCAL)

    def _var_root(self, key: object) -> Tuple[int, int]:
        if key in self.alias:
            return self.alias[key]
        if key in self.params:
            return self.params[key], 0
        return self._root(("var", key)), 0

    def kind_of(self, root: int) -> str:
        return BASE_PARAM if root < FIRST_ROOT else self.kinds.get(root, "")

    # ------------------------------------------------------------------ expressions

    def _load(self, address: Optional[int]) -> Optional[int]:
        return None if address is None else self.load(address)

    def const(self, expr: object, depth: int = 0) -> Optional[int]:
        """The constant value of ``expr``, folding loads from memory that ``load`` answers for."""
        if expr is None or depth > self.max_depth:
            return None
        op = operation(expr)
        if op in _CASTS:
            return self.const(getattr(expr, "src", None), depth + 1)
        if op in ("MLIL_CONST", "MLIL_CONST_PTR"):
            value = getattr(expr, "constant", None)
            return value & self.mask if isinstance(value, int) else None
        if op == "MLIL_EXTERN_PTR":
            value, offset = getattr(expr, "constant", None), getattr(expr, "offset", 0)
            return (value + offset) & self.mask if isinstance(value, int) and isinstance(offset, int) else None
        if op == "MLIL_IMPORT":  # the value loaded from an import (IAT or GOT) slot
            slot = getattr(expr, "constant", None)
            return self._load(slot & self.mask) if isinstance(slot, int) else None
        if op == "MLIL_VAR":
            return self.consts.get(variable_key(_var(expr)))
        if op in ("MLIL_ADD", "MLIL_SUB"):
            left = self.const(getattr(expr, "left", None), depth + 1)
            right = self.const(getattr(expr, "right", None), depth + 1)
            if left is None or right is None:
                return None
            return (left + right if op == "MLIL_ADD" else left - right) & self.mask
        if op == "MLIL_LOAD":
            return self._load(self.const(getattr(expr, "src", None), depth + 1))
        if op == "MLIL_LOAD_STRUCT":
            address = self.const(getattr(expr, "src", None), depth + 1)
            offset = getattr(expr, "offset", None)
            if address is not None and isinstance(offset, int):
                return self._load((address + offset) & self.mask)
        return None

    def address(self, expr: object, depth: int = 0) -> Optional[Tuple[int, int]]:
        """``(root, offset)`` of a pointer expression (a variable or a local's address, plus or minus constants)."""
        if expr is None or depth > self.max_depth:
            return None
        op = operation(expr)
        if op in _CASTS:
            return self.address(getattr(expr, "src", None), depth + 1)
        if op == "MLIL_VAR" or (op == "MLIL_VAR_FIELD" and getattr(expr, "offset", None) == 0):
            key = variable_key(_var(expr))
            if key in self.consts:
                return self._root(("global", self.consts[key]), BASE_GLOBAL), 0
            return self._var_root(key)
        if op in ("MLIL_ADDRESS_OF", "MLIL_ADDRESS_OF_FIELD"):
            var = getattr(expr, "src", None)
            offset = getattr(expr, "offset", 0) if op == "MLIL_ADDRESS_OF_FIELD" else 0
            if var is None or not isinstance(offset, int):
                return None
            self.address_taken.add(variable_key(var))
            return self._stack_root(var), offset
        if op in ("MLIL_CONST", "MLIL_CONST_PTR", "MLIL_EXTERN_PTR", "MLIL_IMPORT"):
            value = self.const(expr, depth + 1)
            return (self._root(("global", value), BASE_GLOBAL), 0) if value is not None else None
        if op in ("MLIL_ADD", "MLIL_SUB"):
            left, right = getattr(expr, "left", None), getattr(expr, "right", None)
            pairs = ((left, right),) if op == "MLIL_SUB" else ((left, right), (right, left))
            for base_expr, delta_expr in pairs:
                delta = self.const(delta_expr, depth + 1)
                if delta is None:
                    continue
                if delta >> (8 * self.ptrsize - 1):
                    delta -= self.mask + 1
                base = self.address(base_expr, depth + 1)
                if base is not None:
                    return base[0], base[1] + (delta if op == "MLIL_ADD" else -delta)
        return None

    # ------------------------------------------------------------------ instructions

    def define(self, var: object, src: object, serial: int, value: Optional[int] = None) -> None:
        key = variable_key(var)
        value = self.const(src) if value is None else value
        if value is not None:
            self.consts[key] = value
            self.alias.pop(key, None)
            return
        self.consts.pop(key, None)
        found = self.address(src)
        self.alias[key] = found if found is not None else (self._root(("def", serial)), 0)

    def forget(self, var: object, identity: object, kind: str = "") -> None:
        """``var`` was written with something unknown: it becomes a new pointer of its own."""
        key = variable_key(var)
        self.consts.pop(key, None)
        self.alias[key] = (self._root(identity, kind), 0)

    def _store(self, stores: List[VptrStore], instr: object, root: int, offset: int, table: int) -> None:
        if len(stores) >= self.max_stores:
            self.clipped = True
            return
        stores.append(VptrStore(self.start, getattr(instr, "address", 0), getattr(instr, "instr_index", 0), root,
                                root if root < FIRST_ROOT else -1, offset, table, self.kind_of(root)))

    def _local_store(self, instr: object, var: object, offset: int, table: int) -> None:
        """A table address written into a stack variable: an inlined constructor if the variable is an object."""
        if len(self.local_stores) >= self.max_stores:
            self.clipped = True
            return
        root = self._stack_root(var)
        self.local_stores.append((variable_key(var), VptrStore(
            self.start, getattr(instr, "address", 0), getattr(instr, "instr_index", 0), root, -1, offset, table,
            BASE_LOCAL)))

    def _finish(self, stores: List[VptrStore], calls: List[CtorCall], truncated: bool
                ) -> Tuple[List[VptrStore], List[CtorCall], bool]:
        # a local object is used through its address (a constructor, a method, its destructor); a stack slot that
        # only ever holds the address of a table is a pointer variable, not an object
        for key, store in self.local_stores:
            if key in self.address_taken:
                if len(stores) >= self.max_stores:
                    self.clipped = True
                    break
                stores.append(store)
        return stores, calls, truncated

    def walk(self, instructions: Iterable[object]) -> Tuple[List[VptrStore], List[CtorCall], bool]:
        """``(stores, calls, truncated)``: ``truncated`` when more than ``max_instructions`` were there."""
        stores: List[VptrStore] = []
        calls: List[CtorCall] = []
        for count, instr in enumerate(instructions):
            if count >= self.max_instructions:
                return self._finish(stores, calls, True)
            if count and not count % IL_POLL and self.should_cancel is not None and self.should_cancel():
                raise AnalysisCancelled("cancelled")
            op = operation(instr)
            if op == "MLIL_SET_VAR":
                dest = getattr(instr, "dest", None)
                value = self.const(getattr(instr, "src", None))
                self.define(dest, getattr(instr, "src", None), count, value)
                if value in self.targets and is_stack_variable(dest):
                    self._local_store(instr, dest, 0, value)  # var_28 = &table: its vptr is the variable itself
            elif op == "MLIL_SET_VAR_FIELD":
                dest = getattr(instr, "dest", None)
                offset = getattr(instr, "offset", None)
                if is_stack_variable(dest) and isinstance(offset, int):
                    value = self.const(getattr(instr, "src", None))
                    if value in self.targets:
                        self._local_store(instr, dest, offset, value)
                self.forget(dest, ("def", count, 0))  # a partial write: what was known no longer holds
            elif op == "MLIL_SET_VAR_SPLIT":
                for position, written in enumerate((getattr(instr, "high", None), getattr(instr, "low", None))):
                    self.forget(written, ("def", count, position))
            elif op in ("MLIL_STORE", "MLIL_STORE_STRUCT"):
                value = self.const(getattr(instr, "src", None))
                if value in self.targets:
                    base = self.address(getattr(instr, "dest", None))
                    extra = getattr(instr, "offset", 0) if op == "MLIL_STORE_STRUCT" else 0
                    if base is not None and isinstance(extra, int):
                        self._store(stores, instr, base[0], base[1] + extra, value)
            elif op in CALLS:
                callee = self.const(getattr(instr, "dest", None))
                params = list(getattr(instr, "params", None) or [])
                if callee is not None and params and len(calls) >= self.max_calls:
                    self.calls_clipped += 1
                elif callee is not None and params:
                    base = self.address(params[0])
                    if base is not None:
                        root = base[0]
                        calls.append(CtorCall(self.start, getattr(instr, "address", 0),
                                              getattr(instr, "instr_index", 0), callee, root, base[1],
                                              root if root < FIRST_ROOT else -1))
                # f(&local) and f(x, &local) take the local's address, whether or not the call is recorded (an
                # indirect call, or one past max_calls)
                for param in params:
                    if operation(param) in ("MLIL_ADDRESS_OF", "MLIL_ADDRESS_OF_FIELD"):
                        self.address_taken.add(variable_key(getattr(param, "src", None)))
                for position, output in enumerate(list(getattr(instr, "output", None) or [])):
                    self.forget(output, ("def", count, position), BASE_NEW)  # a returned pointer: a new object
            elif op in WRITERS:
                for position, output in enumerate(list(getattr(instr, "output", None) or [])):
                    self.forget(output, ("def", count, position))
        return self._finish(stores, calls, False)
