import pytest

from forcealign import align_words
from forcealign.types import WordTiming


@pytest.mark.slow
def test_align_words_returns_one_timing_per_input(tmp_wav):
    """Forced alignment is 1:1 by construction; verify the contract.

    Audio is silence, so timings will be meaningless, but the structural
    invariants (length, monotonicity, score range) must hold.
    """
    path = tmp_wav('silence.wav', duration_s=2.0, sample_rate=16000, channels=1)
    words = ['hello', 'world', 'foo']

    out = align_words(path, words, device='cpu')

    assert len(out) == len(words)
    assert all(isinstance(t, WordTiming) for t in out)
    assert all(0.0 <= t.score <= 1.0 for t in out)
    assert all(t.end >= t.start for t in out)
    starts = [t.start for t in out]
    assert starts == sorted(starts)


@pytest.mark.slow
def test_align_words_with_intro_words_dropped_from_output(tmp_wav):
    path = tmp_wav('silence.wav', duration_s=3.0, sample_rate=16000, channels=1)
    words = ['hello', 'world']
    intro = ['intro', 'words']

    out = align_words(path, words, intro_words=intro, device='cpu')

    assert len(out) == len(words)
    assert [t.word for t in out] == words
