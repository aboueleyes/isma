# Modularize forcealign + add uv/ruff/ty/pytest tooling

Date: 2026-04-25
Status: Approved (pending implementation plan)

## Goal

Take the current single-file `align.py` (~150 LOC) and turn it into a properly
packaged Python project with a modern Astral-aligned toolchain. Concretely:

1. Modularize into `src/forcealign/` with five focused modules.
2. Adopt uv for environment + dependency management.
3. Add ruff (lint + format), ty (type-check), pytest (tests).
4. Add pre-commit hooks and a GitHub Actions CI workflow.
5. Initialize git (the project is currently not a repo).

This is foundational work. No new alignment functionality is added; existing
behavior is preserved.

## Why

The current state is a draft single file. Before adding any further features,
we want:

- **Boundaries**: each piece of logic (romanize, audio I/O, MMS_FA alignment,
  CLI) testable in isolation, with a clear public API.
- **Reproducibility**: a committed `uv.lock` so contributors get identical
  environments.
- **Automation**: lint / format / type-check / test enforced before commit
  and in CI, so the codebase stays consistent without manual effort.

## Non-goals

- No changes to alignment algorithm or accuracy.
- No new public functionality beyond exposing the previously underscore-prefixed
  helpers (`romanize`, `load_mono`) as supported API.
- No GPU CI (`device='cuda'` paths remain untested in CI).
- No PyPI publish setup yet (can be added later; project version stays at 0.1.0).

## Repository layout

```
forcealign/
├── .github/workflows/ci.yml
├── .gitignore
├── .pre-commit-config.yaml
├── CLAUDE.md                    (unchanged)
├── README.md                    (new, minimal)
├── pyproject.toml               (uv-managed; ruff/ty/pytest config inline)
├── uv.lock                      (committed)
├── src/
│   └── forcealign/
│       ├── __init__.py
│       ├── types.py
│       ├── romanize.py
│       ├── audio.py
│       ├── aligner.py
│       └── cli.py
├── tests/
│   ├── conftest.py
│   ├── test_romanize.py         (fast)
│   ├── test_audio.py            (fast)
│   └── test_align_e2e.py        (@pytest.mark.slow)
└── docs/superpowers/specs/2026-04-25-modularize-and-tooling-design.md
```

`align.py` is deleted. The CLI is exposed via `[project.scripts]` as
`forcealign = "forcealign.cli:main"`.

The dependency graph is acyclic:

```
cli  ->  aligner  ->  { romanize, audio, types }
__init__  ->  { aligner, types }
```

## Module responsibilities

### `forcealign/types.py`

`WordTiming` dataclass. Frozen for safety (immutable result type). No imports
beyond `dataclasses`. Importable without paying torch/uroman startup cost.

### `forcealign/romanize.py`

```python
def romanize(words: list[str]) -> list[str]: ...
```

Wraps `uroman.Uroman`. Lazily instantiates a single `Uroman()` at module level
on first call (cached, so the CLI does not pay it twice). Pure function: same
input -> same output, no side effects.

### `forcealign/audio.py`

```python
def load_mono(path: Path, target_sr: int) -> torch.Tensor: ...
```

Loads via `torchaudio.load`, resamples to `target_sr` if needed, mixes to mono
if multi-channel. Same logic as today's `_load_audio`, made public.

### `forcealign/aligner.py`

```python
def align_words(
    audio_path: str | Path,
    words: list[str],
    *,
    intro_words: list[str] | None = None,
    device: str = 'cpu',
) -> list[WordTiming]: ...
```

Orchestrates: romanize -> filter empties -> load audio -> run MMS_FA model ->
map spans back to original word indices. All MMS_FA-specific code (pipeline
import, model/tokenizer/aligner setup, frame->seconds math) lives here.

Signature is identical to the current `align_words`.

### `forcealign/cli.py`

```python
def main() -> int: ...
```

argparse + JSON output. Identical UX to the current `_cli`. Bound to the
`forcealign` console script.

### `forcealign/__init__.py`

```python
from .types import WordTiming
from .aligner import align_words
__all__ = ["align_words", "WordTiming"]
```

## Tooling configuration

All tool config lives in `pyproject.toml` (single source of truth) except
the three things that need their own files: `.pre-commit-config.yaml`,
`.github/workflows/ci.yml`, `.gitignore`.

### `pyproject.toml`

```toml
[project]
name = "forcealign"
version = "0.1.0"
description = "Forced alignment of text to audio (1100+ languages via MMS_FA + uroman)."
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "torch",
    "torchaudio",
    "torchcodec",
    "uroman",
    "numpy",
]

[project.scripts]
forcealign = "forcealign.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/forcealign"]

[dependency-groups]
dev = [
    "ruff>=0.6",
    "ty",
    "pytest>=8",
    "pre-commit>=3",
]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "W", "I", "B", "UP", "SIM", "RUF"]

[tool.ruff.format]
quote-style = "single"

[tool.ty]
# lenient defaults; ty is alpha and its rules vocabulary is unstable

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["slow: end-to-end tests that download the MMS_FA model"]
addopts = "-m 'not slow'"
```

### `.pre-commit-config.yaml`

Runs in order on staged files:

1. `ruff check --fix`
2. `ruff format`
3. `ty check`
4. `pytest -m 'not slow'`

Including pytest is debatable. We are including it per scope decision; if it
becomes annoying we can demote it to the manual stage later.

### `.github/workflows/ci.yml`

Two jobs:

- **`fast`** (every push and PR): `uv sync`, `uv run ruff check`,
  `uv run ruff format --check`, `uv run ty check`, `uv run pytest`. Pytest
  default skips slow tests.
- **`slow`** (manual `workflow_dispatch` only): same setup plus
  `uv run pytest -m slow`. Not on every push because of the MMS_FA model
  download (~1 GB).

Single Python version: 3.12. `requires-python = ">=3.11"` keeps the public
floor honest; a matrix can be added later if needed.

### `.gitignore`

`.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.ruff_cache/`, `dist/`,
`*.egg-info/`. `uv.lock` is **committed**, not ignored.

## Test strategy

### Fast tier (default, every push)

`tests/test_romanize.py`:
- ASCII passthrough.
- Arabic -> Latin returns a non-empty lowercase Latin string.
- Empty / whitespace inputs preserved as empty.
- Order preservation across a mixed list.

`tests/test_audio.py`:
- Mono input passes through unchanged shape.
- Stereo input mixed to mono (channel dim == 1).
- Resampling changes sample count proportionally.
- Uses a generated tensor written to a temp WAV via `torchaudio.save`. No
  committed binary fixture.

`tests/conftest.py`:
- `tmp_wav` fixture that synthesizes a short WAV and returns the path.

### Slow tier (`@pytest.mark.slow`, manual CI only)

`tests/test_align_e2e.py`:
- One end-to-end test. Synthesize or commit a tiny audio clip, call
  `align_words` with a known word list.
- Asserts structural invariants only: returned list length equals input
  length, timings are monotonically non-decreasing, scores in `[0, 1]`.
- Does not assert exact timestamps (those depend on model weights and would
  be brittle).

### Explicitly not tested

- The MMS_FA model itself.
- uroman correctness across 1100 languages.
- GPU code paths (`device='cuda'`).

## Migration plan

### Created

- `src/forcealign/{__init__.py, types.py, romanize.py, audio.py, aligner.py, cli.py}`
- `tests/{conftest.py, test_romanize.py, test_audio.py, test_align_e2e.py}`
- `pyproject.toml`, `uv.lock` (after first `uv sync`)
- `.gitignore`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`
- `README.md` (minimal: install, usage, pointer to CLAUDE.md for design notes)
- This design document.

### Moved (logic preserved)

| Old | New |
|---|---|
| `align.py:_romanize` | `forcealign/romanize.py:romanize` (public) |
| `align.py:_load_audio` | `forcealign/audio.py:load_mono` (public) |
| `align.py:WordTiming` | `forcealign/types.py:WordTiming` (`frozen=True`) |
| `align.py:align_words` | `forcealign/aligner.py:align_words` (signature unchanged) |
| `align.py:_cli` | `forcealign/cli.py:main` (public for entry point) |

### Deleted

- `align.py`

### User-visible changes

- CLI invocation: `python align.py <args>` becomes `uv run forcealign <args>`
  (or `forcealign <args>` when installed).
- Library import: `from align import align_words` becomes
  `from forcealign import align_words`.
- Public API gains `forcealign.romanize` and `forcealign.audio.load_mono`.

## Open risks and notes

1. **Torch wheels**: `torch` is left unpinned in `dependencies`. CPU vs CUDA
   wheel selection is left to the user / CI environment. If a CPU-only pin
   for CI is desired later, it can be added as a separate `[project.optional-dependencies]`
   entry without changing the design.
2. **ty maturity**: ty is pre-1.0. We start with lenient defaults. If ty
   produces false positives that block CI, the contingency is to swap it for
   mypy or pyright; the rest of the design is unaffected.
3. **Pre-commit + pytest**: bundling tests into pre-commit can be slow on
   every commit. If it becomes painful, demote pytest to the manual stage.

## Implementation order (high level)

The writing-plans skill will turn this into a step-by-step plan with checkpoints.
Sketch:

1. `git init` + `.gitignore`.
2. Scaffold `pyproject.toml`, run `uv sync`, verify env builds.
3. Move code into `src/forcealign/...`, delete `align.py`, smoke-test the CLI.
4. Write fast tests, get them green.
5. Write slow test, mark it, verify locally.
6. Add ruff + ty config, fix any findings.
7. Add pre-commit hooks, install them.
8. Add CI workflow.
9. Final commit.
