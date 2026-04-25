"""Forced alignment of text to audio using MMS_FA + uroman.

Given a list of words and an audio file, returns a per-word
[start_seconds, end_seconds, score] for every word - 100% coverage by
construction (forced alignment doesn't skip; it picks a best frame range
for every input word).

Usage:
    from align import align_words
    timings = align_words('recitation.mp3', ['الحارث', 'بن', 'همام'])
    # -> [(0.42, 0.61, 0.93), (0.66, 0.74, 0.91), (0.78, 1.05, 0.95)]

CLI:
    python align.py <audio> <words.txt> [--intro 'first three words']
    # words.txt: one word per line
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torchaudio
from torchaudio.pipelines import MMS_FA as _bundle


@dataclass
class WordTiming:
    word: str
    start: float
    end: float
    score: float


def _romanize(words: list[str]) -> list[str]:
    """Latin-script romanization so MMS_FA's character vocab applies.
    uroman returns lowercase Latin for all 1100+ languages it covers."""
    from uroman import Uroman
    ur = Uroman()
    return [ur.romanize_string(w).strip().lower() for w in words]


def _load_audio(path: Path, target_sr: int) -> torch.Tensor:
    waveform, sr = torchaudio.load(str(path))
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform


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

    transcript = _romanize(full)
    safe: list[str] = []
    keep: list[int] = []
    for i, w in enumerate(transcript):
        if w and not w.isspace():
            safe.append(w)
            keep.append(i)

    waveform = _load_audio(Path(audio_path), _bundle.sample_rate)
    model = _bundle.get_model().to(device)
    tokenizer = _bundle.get_tokenizer()
    aligner = _bundle.get_aligner()

    with torch.inference_mode():
        emission, _ = model(waveform.to(device))

    spans = aligner(emission[0], tokenizer(safe))

    sec_per_frame = (waveform.size(1) / _bundle.sample_rate) / emission.size(1)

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


def _cli() -> int:
    p = argparse.ArgumentParser(description='Force-align text to audio.')
    p.add_argument('audio', help='audio file (wav/mp3/flac/...)')
    p.add_argument('words_file', help='text file: one word per line')
    p.add_argument('--intro', help='space-separated intro words to absorb '
                                   'leading audio (e.g., spoken title)')
    p.add_argument('--out', help='output JSON path (default: stdout)')
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    args = p.parse_args()

    words = [w for w in Path(args.words_file).read_text(encoding='utf-8').split('\n') if w.strip()]
    intro = args.intro.split() if args.intro else None
    timings = align_words(args.audio, words, intro_words=intro, device=args.device)

    payload = {'timings': [
        {'word': t.word, 'start': t.start, 'end': t.end, 'score': t.score}
        for t in timings
    ]}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding='utf-8')
        print(f'wrote {len(timings)} timings to {args.out}', file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(_cli())
