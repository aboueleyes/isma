# Modularize forcealign + add uv/ruff/ty/pytest tooling - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert the single-file `align.py` into a properly packaged `forcealign` library under `src/`, with uv + ruff + ty + pytest + pre-commit + GitHub Actions.

**Architecture:** Five focused modules under `src/forcealign/` (`types`, `romanize`, `audio`, `aligner`, `cli`), each unit-testable in isolation. Public API is re-exported through `__init__.py`. Tests are tiered: fast unit tests run on every push, slow end-to-end tests gated behind `@pytest.mark.slow` and run manually in CI.

**Tech Stack:** Python 3.11+, uv (env + lock), hatchling (build), ruff (lint + format), ty (type-check), pytest, pre-commit, GitHub Actions, torch + torchaudio + torchcodec (existing), uroman (existing).

**Spec:** `docs/superpowers/specs/2026-04-25-modularize-and-tooling-design.md`

---

## File map

| File | Created/Modified/Deleted | Responsibility |
|------|---|---|
| `.gitignore` | Created | Ignore venv, caches, build artifacts. `uv.lock` is committed. |
| `pyproject.toml` | Created | Project metadata, dependencies, scripts, tool config (ruff, ty, pytest). |
| `uv.lock` | Generated | Reproducible install lock. Committed. |
| `README.md` | Created | Minimal usage + pointer to `CLAUDE.md`. |
| `src/forcealign/__init__.py` | Created | Re-exports `align_words`, `WordTiming`. |
| `src/forcealign/types.py` | Created | `WordTiming` frozen dataclass. |
| `src/forcealign/romanize.py` | Created | `romanize(words)` via uroman, cached. |
| `src/forcealign/audio.py` | Created | `load_mono(path, target_sr)` via torchaudio. |
| `src/forcealign/aligner.py` | Created | `align_words(...)` orchestration over MMS_FA. |
| `src/forcealign/cli.py` | Created | `main()` argparse entry point. |
| `tests/conftest.py` | Created | `tmp_wav` fixture using stdlib `wave`. |
| `tests/test_romanize.py` | Created | Fast unit tests for romanize. |
| `tests/test_audio.py` | Created | Fast unit tests for load_mono. |
| `tests/test_align_e2e.py` | Created | Slow end-to-end test, `@pytest.mark.slow`. |
| `tests/test_cli.py` | Created | CLI smoke test (subprocess, no model download). |
| `.pre-commit-config.yaml` | Created | ruff, ty, pytest hooks. |
| `.github/workflows/ci.yml` | Created | Fast job (push/PR) + slow job (workflow_dispatch). |
| `align.py` | Deleted | Replaced by `src/forcealign/`. |

---

## Task 1: Initialize git and .gitignore

**Files:**
- Create: `.gitignore`

- [ ] **Step 1: Initialize git repository**

```bash
cd /Users/ibrahimabouelenein/personal/forcealign
git init
```

Expected: `Initialized empty Git repository in .../forcealign/.git/`

- [ ] **Step 2: Write .gitignore**

Create `.gitignore`:

```
.venv/
__pycache__/
*.pyc
*.pyo
.pytest_cache/
.ruff_cache/
.ty_cache/
dist/
build/
*.egg-info/
.DS_Store
```

- [ ] **Step 3: Verify git status sees the existing files**

Run: `git status --short`

Expected output includes: `?? CLAUDE.md`, `?? align.py`, `?? .gitignore`, `?? docs/`.

- [ ] **Step 4: Stage and commit current state as the baseline**

```bash
git add CLAUDE.md align.py docs/ .gitignore
git commit -m "chore: initial commit (pre-modularization baseline)"
```

Expected: a commit containing `align.py`, `CLAUDE.md`, the design + plan docs, and `.gitignore`.

---

## Task 2: Bootstrap pyproject.toml and uv environment

**Files:**
- Create: `pyproject.toml`
- Create: `src/forcealign/__init__.py` (empty placeholder)

- [ ] **Step 1: Verify uv is installed**

Run: `uv --version`

Expected: a version string. If not installed, install via the official method (`curl -LsSf https://astral.sh/uv/install.sh | sh`) or `brew install uv`.

- [ ] **Step 2: Create empty package directory so hatchling can build it**

```bash
mkdir -p src/forcealign
```

Create `src/forcealign/__init__.py` as an empty file (it will be filled in Task 9).

- [ ] **Step 3: Write pyproject.toml**

Create `pyproject.toml`:

```toml
[project]
name = 'forcealign'
version = '0.1.0'
description = 'Forced alignment of text to audio (1100+ languages via MMS_FA + uroman).'
readme = 'README.md'
requires-python = '>=3.11'
dependencies = [
    'torch',
    'torchaudio',
    'torchcodec',
    'uroman',
    'numpy',
]

[project.scripts]
forcealign = 'forcealign.cli:main'

[build-system]
requires = ['hatchling']
build-backend = 'hatchling.build'

[tool.hatch.build.targets.wheel]
packages = ['src/forcealign']

[dependency-groups]
dev = [
    'ruff>=0.6',
    'ty',
    'pytest>=8',
    'pre-commit>=3',
]

[tool.ruff]
line-length = 100
target-version = 'py311'

[tool.ruff.lint]
select = ['E', 'F', 'W', 'I', 'B', 'UP', 'SIM', 'RUF']

[tool.ruff.format]
quote-style = 'single'

[tool.ty]
# lenient defaults; ty is alpha and its rules vocabulary is unstable

[tool.pytest.ini_options]
testpaths = ['tests']
markers = ['slow: end-to-end tests that download the MMS_FA model']
addopts = "-m 'not slow'"
```

Note: README.md does not exist yet but `readme = 'README.md'` is referenced. Create a stub now to avoid `uv sync` errors.

- [ ] **Step 4: Create README.md stub**

Create `README.md`:

```markdown
# forcealign

Forced alignment of text to audio. See `CLAUDE.md` for design notes.
```

(A fuller README is written in Task 14.)

- [ ] **Step 5: Run uv sync**

Run: `uv sync`

Expected: uv creates `.venv/`, resolves dependencies, writes `uv.lock`. The console output should end without errors.

- [ ] **Step 6: Smoke-test the env**

Run: `uv run python -c "import torch, torchaudio, uroman; print('ok')"`

Expected: prints `ok`.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml uv.lock src/forcealign/__init__.py README.md
git commit -m "chore: scaffold pyproject.toml + uv environment"
```

---

## Task 3: Add WordTiming dataclass (TDD)

**Files:**
- Create: `tests/test_types.py`
- Create: `src/forcealign/types.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_types.py`:

```python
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
    with pytest.raises(Exception):
        w.start = 0.2  # type: ignore[misc]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_types.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'forcealign.types'`.

- [ ] **Step 3: Implement types.py**

Create `src/forcealign/types.py`:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class WordTiming:
    word: str
    start: float
    end: float
    score: float
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_types.py -v`

Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/forcealign/types.py tests/test_types.py
git commit -m "feat(types): add WordTiming frozen dataclass"
```

---

## Task 4: Add romanize module (TDD)

**Files:**
- Create: `tests/test_romanize.py`
- Create: `src/forcealign/romanize.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_romanize.py`:

```python
from forcealign.romanize import romanize


def test_romanize_ascii_passthrough_lowercased():
    out = romanize(['Hello', 'World'])
    assert out == ['hello', 'world']


def test_romanize_arabic_returns_latin_lowercase():
    out = romanize(['الحارث'])
    assert len(out) == 1
    assert out[0]
    assert out[0] == out[0].lower()
    assert all(c.isascii() for c in out[0])


def test_romanize_empty_and_whitespace_preserved_as_empty():
    out = romanize(['', '   '])
    assert out == ['', '']


def test_romanize_preserves_order_in_mixed_list():
    out = romanize(['hello', 'الحارث', 'world'])
    assert len(out) == 3
    assert out[0] == 'hello'
    assert out[2] == 'world'
    assert out[1] != ''
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_romanize.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'forcealign.romanize'`.

- [ ] **Step 3: Implement romanize.py**

Create `src/forcealign/romanize.py`:

```python
"""Latin-script romanization so MMS_FA's character vocab applies.

uroman returns lowercase Latin for all 1100+ languages it covers.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _uroman():
    from uroman import Uroman

    return Uroman()


def romanize(words: list[str]) -> list[str]:
    ur = _uroman()
    return [ur.romanize_string(w).strip().lower() for w in words]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_romanize.py -v`

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/forcealign/romanize.py tests/test_romanize.py
git commit -m "feat(romanize): extract uroman wrapper as public module"
```

---

## Task 5: Add audio module (TDD)

**Files:**
- Create: `tests/conftest.py`
- Create: `tests/test_audio.py`
- Create: `src/forcealign/audio.py`

- [ ] **Step 1: Write the conftest.py with tmp_wav fixture**

Create `tests/conftest.py`:

```python
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def tmp_wav(tmp_path: Path) -> Callable[..., Path]:
    """Synthesize a small WAV at `tmp_path/<name>.wav` and return its path.

    Defaults: 1 second, 16 kHz, mono, silence (zeros).
    """

    def _make(
        name: str = 'test.wav',
        *,
        duration_s: float = 1.0,
        sample_rate: int = 16000,
        channels: int = 1,
    ) -> Path:
        n = int(duration_s * sample_rate)
        samples = np.zeros((channels, n), dtype=np.int16)
        path = tmp_path / name
        with wave.open(str(path), 'wb') as w:
            w.setnchannels(channels)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            interleaved = samples.T.reshape(-1).astype('<i2').tobytes()
            w.writeframes(interleaved)
        return path

    return _make
```

- [ ] **Step 2: Write the failing test**

Create `tests/test_audio.py`:

```python
from forcealign.audio import load_mono


def test_mono_input_shape_preserved(tmp_wav):
    path = tmp_wav('mono.wav', duration_s=1.0, sample_rate=16000, channels=1)
    out = load_mono(path, target_sr=16000)
    assert out.dim() == 2
    assert out.size(0) == 1
    assert out.size(1) == 16000


def test_stereo_mixed_to_mono(tmp_wav):
    path = tmp_wav('stereo.wav', duration_s=1.0, sample_rate=16000, channels=2)
    out = load_mono(path, target_sr=16000)
    assert out.size(0) == 1
    assert out.size(1) == 16000


def test_resampling_changes_sample_count(tmp_wav):
    path = tmp_wav('hi.wav', duration_s=1.0, sample_rate=32000, channels=1)
    out = load_mono(path, target_sr=16000)
    assert out.size(0) == 1
    assert out.size(1) == 16000
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `uv run pytest tests/test_audio.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'forcealign.audio'`.

- [ ] **Step 4: Implement audio.py**

Create `src/forcealign/audio.py`:

```python
"""Audio loading: resample to target SR, mix down to mono."""

from __future__ import annotations

from pathlib import Path

import torch
import torchaudio


def load_mono(path: Path, target_sr: int) -> torch.Tensor:
    waveform, sr = torchaudio.load(str(path))
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_audio.py -v`

Expected: 3 passed.

If `torchaudio.load` fails on the stdlib-`wave`-written file (some torchaudio backends are picky), fall back to writing the WAV via `scipy.io.wavfile.write` instead - but try the stdlib path first.

- [ ] **Step 6: Commit**

```bash
git add src/forcealign/audio.py tests/conftest.py tests/test_audio.py
git commit -m "feat(audio): extract load_mono as public module"
```

---

## Task 6: Add aligner module

**Files:**
- Create: `tests/test_align_e2e.py`
- Create: `src/forcealign/aligner.py`

Note: `align_words` is hard to TDD without an actual model run. We use the existing `align.py` as a known-good reference, port its body, and validate via a slow end-to-end test that asserts structural invariants.

- [ ] **Step 1: Write the slow end-to-end test (will be skipped by default)**

Create `tests/test_align_e2e.py`:

```python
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
```

- [ ] **Step 2: Verify the slow tests are skipped by default**

Run: `uv run pytest tests/test_align_e2e.py -v`

Expected: 2 deselected (because of `addopts = "-m 'not slow'"`).

- [ ] **Step 3: Implement aligner.py**

Create `src/forcealign/aligner.py`:

```python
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

    waveform = load_mono(Path(audio_path), _bundle.sample_rate)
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
```

- [ ] **Step 4: Verify the module imports cleanly**

Run: `uv run python -c "from forcealign.aligner import align_words; print('ok')"`

Expected: prints `ok`.

- [ ] **Step 5: Commit**

```bash
git add src/forcealign/aligner.py tests/test_align_e2e.py
git commit -m "feat(aligner): extract align_words orchestrator"
```

---

## Task 7: Wire up __init__.py public API

**Files:**
- Modify: `src/forcealign/__init__.py`

- [ ] **Step 1: Add re-exports**

Replace `src/forcealign/__init__.py` contents with:

```python
from .aligner import align_words
from .types import WordTiming

__all__ = ['align_words', 'WordTiming']
```

- [ ] **Step 2: Verify import**

Run: `uv run python -c "from forcealign import align_words, WordTiming; print(align_words, WordTiming)"`

Expected: prints two qualified names without error.

- [ ] **Step 3: Commit**

```bash
git add src/forcealign/__init__.py
git commit -m "feat: expose align_words and WordTiming as public API"
```

---

## Task 8: Add CLI module + entry point

**Files:**
- Create: `tests/test_cli.py`
- Create: `src/forcealign/cli.py`

- [ ] **Step 1: Write the failing CLI test**

Create `tests/test_cli.py`:

```python
"""CLI smoke tests. Avoids loading the model by exercising --help only.

A real CLI run is implicitly covered by test_align_e2e (slow tier).
"""

import subprocess
import sys


def test_cli_help_exits_zero():
    result = subprocess.run(
        [sys.executable, '-m', 'forcealign.cli', '--help'],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert 'audio' in result.stdout
    assert 'words_file' in result.stdout


def test_cli_console_script_help_exits_zero():
    result = subprocess.run(
        ['forcealign', '--help'],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert 'audio' in result.stdout
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_cli.py -v`

Expected: FAIL (the module / console script don't exist yet).

- [ ] **Step 3: Implement cli.py**

Create `src/forcealign/cli.py`:

```python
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
```

- [ ] **Step 4: Re-sync to install the console script**

Run: `uv sync`

Expected: uv reinstalls the project so the `forcealign` console script is on the path.

- [ ] **Step 5: Run the CLI test**

Run: `uv run pytest tests/test_cli.py -v`

Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add src/forcealign/cli.py tests/test_cli.py
git commit -m "feat(cli): add forcealign console entry point"
```

---

## Task 9: Delete align.py

**Files:**
- Delete: `align.py`

- [ ] **Step 1: Verify the new package matches the old behavior at the import boundary**

Run: `uv run python -c "from forcealign import align_words, WordTiming; print('public API ok')"`

Expected: prints `public API ok`.

- [ ] **Step 2: Run all fast tests**

Run: `uv run pytest -v`

Expected: all fast tests pass (slow tests deselected).

- [ ] **Step 3: Delete align.py**

```bash
git rm align.py
```

- [ ] **Step 4: Verify nothing references the old path**

Run: `git grep -nE '^(from|import) align(\b|\s)' || echo 'no references'`

Expected: prints `no references`.

- [ ] **Step 5: Commit**

```bash
git commit -m "refactor: remove align.py (replaced by src/forcealign/)"
```

---

## Task 10: Configure ruff and fix findings

**Files:**
- (No new files; `pyproject.toml` is already configured)

- [ ] **Step 1: Run ruff check**

Run: `uv run ruff check .`

Expected: either "All checks passed!" or a list of findings. Note the count.

- [ ] **Step 2: Apply autofixes**

Run: `uv run ruff check --fix .`

Expected: most/all findings resolved automatically.

- [ ] **Step 3: Run ruff format**

Run: `uv run ruff format .`

Expected: prints which files were reformatted (or "X files left unchanged").

- [ ] **Step 4: Re-run ruff check to confirm clean state**

Run: `uv run ruff check . && uv run ruff format --check .`

Expected: both commands exit 0.

- [ ] **Step 5: Re-run tests to confirm no behavior changes**

Run: `uv run pytest -v`

Expected: same fast tests pass, none newly broken.

- [ ] **Step 6: Commit**

First check what changed:

```bash
git status --short
```

Then stage the specific files that the formatter touched (typically `src/forcealign/*.py` and `tests/*.py`). Example:

```bash
git add src/forcealign/types.py src/forcealign/romanize.py src/forcealign/audio.py src/forcealign/aligner.py src/forcealign/cli.py src/forcealign/__init__.py tests/conftest.py tests/test_types.py tests/test_romanize.py tests/test_audio.py tests/test_align_e2e.py tests/test_cli.py
git commit -m "style: apply ruff lint + format"
```

Adjust the path list to match what `git status` actually shows. Do not use `git add -A` or `git add .`.

---

## Task 11: Configure ty and fix findings

**Files:**
- (No new files; `pyproject.toml` is already configured)

- [ ] **Step 1: Run ty**

Run: `uv run ty check src/`

Expected: either no issues, or a list of findings.

- [ ] **Step 2: Triage findings**

For each finding:
- If it points to a real issue (wrong type, missing annotation that would help), fix it inline.
- If it is a ty bug or false positive (ty is alpha), suppress narrowly with a `# ty: ignore[<rule>]` comment on the offending line and note the reason.

Common expected pain points:
- `torchaudio.pipelines.MMS_FA` is dynamic; ty may not resolve `_bundle.get_model()`. Suppress on the offending line if so.
- `uroman.Uroman` may lack stubs. Suppress at the import.

- [ ] **Step 3: Re-run ty until clean**

Run: `uv run ty check src/`

Expected: exit 0.

- [ ] **Step 4: Re-run tests**

Run: `uv run pytest -v`

Expected: still green.

- [ ] **Step 5: Commit**

```bash
git add src/ pyproject.toml
git commit -m "chore: pass ty check"
```

---

## Task 12: Configure pre-commit and install hooks

**Files:**
- Create: `.pre-commit-config.yaml`

- [ ] **Step 1: Write .pre-commit-config.yaml**

Create `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: local
    hooks:
      - id: ruff-check
        name: ruff check
        entry: uv run ruff check --fix
        language: system
        types_or: [python, pyi]
        require_serial: true

      - id: ruff-format
        name: ruff format
        entry: uv run ruff format
        language: system
        types_or: [python, pyi]
        require_serial: true

      - id: ty
        name: ty check
        entry: uv run ty check src/
        language: system
        pass_filenames: false
        types: [python]

      - id: pytest-fast
        name: pytest (fast)
        entry: uv run pytest
        language: system
        pass_filenames: false
        types: [python]
```

(Hooks use `language: system` so pre-commit invokes the project's uv-managed env directly, avoiding a duplicate isolated venv.)

- [ ] **Step 2: Install the git hooks**

Run: `uv run pre-commit install`

Expected: `pre-commit installed at .git/hooks/pre-commit`.

- [ ] **Step 3: Run pre-commit against all files to verify**

Run: `uv run pre-commit run --all-files`

Expected: every hook passes (Passed). If any hook reports failures, fix them and re-run.

- [ ] **Step 4: Commit**

```bash
git add .pre-commit-config.yaml
git commit -m "chore: add pre-commit hooks (ruff, ty, pytest)"
```

The pre-commit hooks will now run on this very commit. They should all pass.

---

## Task 13: Add GitHub Actions CI workflow

**Files:**
- Create: `.github/workflows/ci.yml`

- [ ] **Step 1: Create the workflow directory**

```bash
mkdir -p .github/workflows
```

- [ ] **Step 2: Write ci.yml**

Create `.github/workflows/ci.yml`:

```yaml
name: ci

on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:

jobs:
  fast:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install uv
        uses: astral-sh/setup-uv@v3
        with:
          enable-cache: true

      - name: Set up Python
        run: uv python install 3.12

      - name: Sync dependencies
        run: uv sync

      - name: Ruff check
        run: uv run ruff check .

      - name: Ruff format check
        run: uv run ruff format --check .

      - name: ty check
        run: uv run ty check src/

      - name: Pytest (fast)
        run: uv run pytest

  slow:
    if: github.event_name == 'workflow_dispatch'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install uv
        uses: astral-sh/setup-uv@v3
        with:
          enable-cache: true

      - name: Set up Python
        run: uv python install 3.12

      - name: Sync dependencies
        run: uv sync

      - name: Pytest (slow)
        run: uv run pytest -m slow
```

- [ ] **Step 3: Commit**

```bash
git add .github/workflows/ci.yml
git commit -m "chore: add GitHub Actions CI (fast + slow workflow_dispatch)"
```

---

## Task 14: Expand README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Replace stub README with usage docs**

Replace `README.md` contents with the following (note: the literal file content is the markdown between the four-backtick fences below; copy it verbatim):

````markdown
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
````

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: expand README with install + usage + dev workflow"
```

---

## Task 15: Final end-to-end verification

- [ ] **Step 1: Clean install from scratch**

```bash
rm -rf .venv
uv sync
```

Expected: env rebuilt cleanly.

- [ ] **Step 2: Run the full fast test suite**

Run: `uv run pytest -v`

Expected: all fast tests pass, slow tests deselected.

- [ ] **Step 3: Run the slow test once to confirm the e2e path works**

Run: `uv run pytest -v -m slow`

Expected: slow tests pass. This downloads ~1 GB on first run and may take several minutes. If it fails for environmental reasons (no internet, model download error), document the failure in the PR description but do not block on it.

- [ ] **Step 4: Run the CLI against a real input (manual smoke)**

If you have an audio file and a words file handy:

```bash
echo -e "hello\nworld" > /tmp/words.txt
uv run forcealign /path/to/audio.wav /tmp/words.txt
```

Expected: prints JSON with two timings.

If no real input is available, skip this step.

- [ ] **Step 5: Run pre-commit one more time**

Run: `uv run pre-commit run --all-files`

Expected: all hooks pass.

- [ ] **Step 6: Final git log review**

Run: `git log --oneline`

Expected: a clean, linear history of commits matching the task list (init, scaffold, types, romanize, audio, aligner, public API, cli, remove align.py, ruff, ty, pre-commit, CI, README).

- [ ] **Step 7: Done**

The project is now modular, packaged, linted, type-checked, tested, and CI-wired.
