# isma

`isma` (اسمع, "listen!"). Forced alignment library + CLI: take known text +
audio, produce per-word timestamps. Works for any language uroman covers
(1100+).

## Why this exists

Most "audio sync" tools transcribe with whisper, then string-match the
transcription against the source text. That caps you at the transcription
accuracy AND the text-divergence between recited speech and source - typically
70-80% on classical Arabic recitation.

Forced alignment skips transcription entirely. Given the text, it asks "where
in the audio is each character?" and returns frame-level timestamps. Match
rate is 100% by construction.

## Architecture

- **MMS Forced Aligner** (`torchaudio.pipelines.MMS_FA`) - multilingual CTC
  alignment from Meta. Trained on 1100+ languages.
- **uroman** - romanizes any script to Latin so MMS_FA's character vocab
  applies. We pass romanized text through; MMS aligns characters; we group
  back to words.
- **Intro absorber** (optional) - prepend known intro text (e.g., a video
  title the speaker reads before the script) so the aligner doesn't squeeze
  the first real words into the intro audio.

## Style conventions

- Never use em dashes. Use ` - ` (space-hyphen-space).
- Never add "Co-Authored-By: Claude" to commits.
- `git add <specific files>`; never `git add -A` or `git add .`.
- No comments that re-state what the code does. Comments explain WHY,
  not WHAT.

## Tech stack

- Python (3.11+)
- PyTorch + torchaudio (`MMS_FA` bundle)
- torchcodec (audio decoding for torchaudio 2.11+)
- uroman (PyPI `uroman`)
- numpy

## Status

Draft. The core alignment logic is in `src/isma/aligner.py`, ported from a
working implementation in `~/personal/mqamt/scripts/align_forced.py` that
achieves 100% alignment on Arabic recitation of al-Hariri's maqamat (verified
across 20+ recordings, 5-15 min each, 500-1400 words per recording).
