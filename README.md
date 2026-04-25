# forcealign

Forced alignment of text to audio. Given a list of words and an audio file,
returns per-word `[start, end, score]` timestamps. Works for any language
[uroman](https://pypi.org/project/uroman/) covers (1100+).

See `CLAUDE.md` for design notes.

## Install

```bash
uv sync
```

## CLI

```bash
uv run forcealign <audio> <words.txt> [--intro 'first three words']
```

`words.txt` is one word per line. Output is JSON to stdout (or `--out FILE`).

## Library

```python
from forcealign import align_words

timings = align_words('recitation.mp3', ['الحارث', 'بن', 'همام'])
# -> [WordTiming(word='الحارث', start=0.42, end=0.61, score=0.93), ...]
```

## Development

```bash
uv sync                              # install deps + dev tools
uv run pytest                        # fast tests
uv run pytest -m slow                # end-to-end (downloads MMS_FA model)
uv run ruff check . && uv run ruff format .
uv run ty check src/
uv run pre-commit install            # one-time, installs git hooks
```
