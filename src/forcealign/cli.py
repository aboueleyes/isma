"""Command-line entry point: align text to audio, emit JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .aligner import align_words


def main() -> int:
    p = argparse.ArgumentParser(description='Force-align text to audio.')
    p.add_argument('audio', help='audio file (wav/mp3/flac/...)')
    p.add_argument('words_file', help='text file: one word per line')
    p.add_argument(
        '--intro',
        help='space-separated intro words to absorb leading audio (e.g., spoken title)',
    )
    p.add_argument('--out', help='output JSON path (default: stdout)')
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    args = p.parse_args()

    words = [
        w
        for w in Path(args.words_file).read_text(encoding='utf-8').split('\n')
        if w.strip()
    ]
    intro = args.intro.split() if args.intro else None
    timings = align_words(args.audio, words, intro_words=intro, device=args.device)

    payload = {
        'timings': [
            {'word': t.word, 'start': t.start, 'end': t.end, 'score': t.score}
            for t in timings
        ]
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding='utf-8')
        print(f'wrote {len(timings)} timings to {args.out}', file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
