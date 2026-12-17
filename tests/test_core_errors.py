"""core.errors: messages, offsets and the exception hierarchy."""

from __future__ import annotations

import pytest

from vtable_hunter.core.errors import AnalysisCancelled, LimitError, ParseError


def test_parse_error_keeps_message_and_offset():
    error = ParseError("bad slot", 0x1234)
    assert error.message == "bad slot" and error.offset == 0x1234
    assert str(error) == "bad slot (at 0x1234)"
    plain = ParseError("no offset")
    assert plain.offset is None and str(plain) == "no offset"


def test_limit_error_is_a_parse_error():
    error = LimitError("too many", 8)
    assert isinstance(error, ParseError) and str(error) == "too many (at 0x8)"
    with pytest.raises(ParseError):
        raise LimitError("cap")


def test_cancellation_is_not_a_parse_error():
    assert not issubclass(AnalysisCancelled, ParseError)
    with pytest.raises(AnalysisCancelled):
        raise AnalysisCancelled("cancelled")
