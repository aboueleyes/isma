from dataclasses import FrozenInstanceError

import pytest

from forcealign.types import WordTiming


def test_wordtiming_fields():
    w = WordTiming(word='hello', start=0.1, end=0.5, score=0.9)
    assert w.word == 'hello'
    assert w.start == 0.1
    assert w.end == 0.5
    assert w.score == 0.9


def test_wordtiming_is_frozen():
    w = WordTiming(word='hello', start=0.1, end=0.5, score=0.9)
    with pytest.raises(FrozenInstanceError):
        w.start = 0.2  # type: ignore[misc]
