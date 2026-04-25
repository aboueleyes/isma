"""Forced alignment over MMS_FA: map words to per-word audio timings."""

from __future__ import annotations

from pathlib import Path

import torch
from torchaudio.pipelines import MMS_FA as _bundle

from .audio import load_mono
from .romanize import romanize
from .types import WordTiming


def align_words(
    audio_path: str | Path,
    words: list[str],
    *,
    intro_words: list[str] | None = None,
    device: str = 'cpu',
) -> list[WordTiming]:
    """Force-align `words` to `audio_path`.

    Args:
        audio_path: any format torchaudio + torchcodec can load.
        words: ordered list of words in the speaker's source-of-truth text.
            Empty / whitespace-only items get a (0, 0, 0) timing slot.
        intro_words: optional words the speaker says BEFORE `words` (e.g.,
            a video title). These get aligned to the leading audio and
            discarded from the output, preventing `words[0]` from being
            misaligned to the intro audio.
        device: 'cpu' or 'cuda'. MPS is not currently reliable for CTC.

    Returns:
        One WordTiming per entry in `words`, in the same order.
    """
    full = list(intro_words or []) + list(words)
    n_intro = len(intro_words or [])

    transcript = romanize(full)
    safe: list[str] = []
    keep: list[int] = []
    for i, w in enumerate(transcript):
        if w and not w.isspace():
            safe.append(w)
            keep.append(i)

    sample_rate = int(_bundle.sample_rate)
    waveform = load_mono(Path(audio_path), sample_rate)
    model = _bundle.get_model().to(device)
    tokenizer = _bundle.get_tokenizer()
    aligner = _bundle.get_aligner()

    with torch.inference_mode():
        emission, _ = model(waveform.to(device))

    spans = aligner(emission[0], tokenizer(safe))  # ty: ignore[invalid-argument-type]

    sec_per_frame = (waveform.size(1) / sample_rate) / emission.size(1)

    out: list[WordTiming] = [WordTiming(w, 0.0, 0.0, 0.0) for w in words]
    for k, full_idx in enumerate(keep):
        if full_idx < n_intro:
            continue
        word_idx = full_idx - n_intro
        s = spans[k]
        if not s:
            continue
        out[word_idx] = WordTiming(
            word=words[word_idx],
            start=s[0].start * sec_per_frame,
            end=s[-1].end * sec_per_frame,
            score=sum(x.score for x in s) / len(s),
        )
    return out
