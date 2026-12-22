"""One undo step for the changes of a run (where the API allows, an exception inside reverts them)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator


class _UndoState:
    reverted = False


@contextmanager
def _undo_group(bv) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it (where the API allows)."""
    state = _UndoState()
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        try:
            with transaction():
                yield state
        except Exception:
            state.reverted = True
            raise
        return
    begin = getattr(bv, "begin_undo_actions", None)
    token = begin() if callable(begin) else None
    try:
        yield state
    except Exception:
        revert = getattr(bv, "revert_undo_actions", None)
        if callable(revert):
            revert(token)
            state.reverted = True
        else:
            _commit(bv, token)
        raise
    _commit(bv, token)


def _commit(bv, token) -> None:
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(commit):
        commit(token)
