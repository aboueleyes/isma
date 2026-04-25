# forcealign

Force-align known text to audio. You give it the words and the recording; it
returns a per-word `(start, end, score)` for every word. 100% match rate by
construction. Works for any language [uroman](https://pypi.org/project/uroman/)
covers (1100+).

```python
from forcealign import align_words

timings = align_words('recitation.mp3', ['الحارث', 'بن', 'همام'])
# -> [WordTiming(word='الحارث', start=0.42, end=0.61, score=0.93), ...]
```

## Why not just use whisper?

Whisper transcribes, then you string-match the transcription against your
source text. Two failure modes stack:

1. The transcription is wrong (worst on rare languages, dialects, classical
   or liturgical text).
2. The match between transcription and source drifts where the speaker
   substitutes, omits, or reorders words.

On classical Arabic recitation that combination caps you at ~70-80% match.

Forced alignment skips transcription entirely. It asks "where in this audio is
each character of *this exact text*?" and returns frame-level offsets for every
input word, regardless of acoustic difficulty. Match rate is 100% by
construction, because forced alignment never skips: it picks a best-effort
frame range for every word you hand it.

## How it works

```
words ──► uroman ──► Latin chars ──► MMS_FA CTC model ──► token spans
                                       ▲                        │
                                       │                        ▼
                                     audio ──────────────► frame indices
                                                                │
                                                                ▼
                                                  WordTiming(start, end, score)
```

1. **Romanize** every word with [uroman](https://pypi.org/project/uroman/).
   uroman maps any of 1100+ scripts to lowercase Latin so the model's
   character vocab applies uniformly. Arabic, Tamil, Tibetan, Coptic - all
   collapse to the same alphabet for alignment purposes.
2. **Load + resample** the audio to 16 kHz mono using torchaudio.
3. **Run the MMS Forced Aligner** (`torchaudio.pipelines.MMS_FA`, Meta's
   multilingual CTC model) over the waveform. The model emits a per-frame
   probability distribution over its character vocab.
4. **Align** the romanized character sequence against the frame emissions
   with the bundled aligner (Viterbi over the CTC lattice). Each input word
   gets a span of token indices.
5. **Convert frames to seconds** using the audio length and emission length:
   `sec_per_frame = (n_samples / sample_rate) / n_frames`.
6. **Map back** to original-script words. Empty / whitespace-only inputs get
   a `(0, 0, 0)` placeholder so the output is 1:1 with the input list.

### The intro absorber

If the speaker says something *before* your text starts (a video title, a
spoken section header, "بسم الله"), MMS will squeeze your first few words
into that intro audio and mis-time them. Pass the leading utterance as
`intro_words=[...]`; it gets prepended to the alignment and dropped from the
output, leaving the real first word free to land where it actually belongs.

```python
align_words(audio, words, intro_words=['المقامة', 'البغدادية'])
```

## Install

```bash
uv sync
```

Pulls torch, torchaudio, torchcodec, uroman, numpy. First `align_words` call
downloads the MMS_FA checkpoint (~1 GB) into the torch hub cache.

## CLI

```bash
uv run forcealign <audio> <words.txt> [--intro 'first three words'] [--out timings.json] [--device cpu|cuda]
```

`words.txt` is one word per line. Output is JSON to stdout (or `--out FILE`):

```json
{
  "timings": [
    {"word": "الحارث", "start": 0.42, "end": 0.61, "score": 0.93},
    {"word": "بن",     "start": 0.66, "end": 0.74, "score": 0.91}
  ]
}
```

## Library

```python
from forcealign import align_words, WordTiming

timings: list[WordTiming] = align_words(
    'recitation.mp3',
    ['الحارث', 'بن', 'همام'],
    intro_words=['المقامة', 'البغدادية'],   # optional
    device='cpu',                            # or 'cuda'
)

for t in timings:
    print(f'{t.word:15} {t.start:6.2f} -> {t.end:6.2f}  ({t.score:.2f})')
```

`WordTiming` is a frozen dataclass with `word`, `start`, `end`, `score`.

Empty / whitespace-only entries in `words` are preserved in the output as
`(0, 0, 0)` placeholders, so indices line up 1:1 with your input.

## Use cases

This is the right tool whenever you already know what was said and want to
know *when*. A non-exhaustive list:

- **Karaoke / synced highlighting.** Web page or app highlights the current
  word as the audio plays.
- **Subtitles from a known script.** Audiobooks, sermons, podcasts,
  interviews where a transcript exists. Particularly good for languages or
  registers where whisper struggles (rare scripts, dialects, classical or
  liturgical speech).
- **Audiobook navigation.** Tap a sentence in the ebook, seek that exact
  offset in the audiobook.
- **Edit-by-transcript.** Select text in a panel, cut/move/silence the
  underlying audio. Descript-style editing on your own stack.
- **Search within audio.** Grep the transcript, jump to the timestamp.
- **TTS / ASR dataset slicing.** Cut a long recording into per-word or
  per-sentence clips with verified text, ready for model training.
- **Pronunciation feedback.** Align a learner's read-aloud against a
  reference; per-word durations and CTC scores reveal where they drifted.
- **QC / re-record flagging.** Low alignment scores mark words where the
  reciter departed from the source - candidates for retake or text fix.

The library does one thing ("where in the audio is each word"); every use
case above is a thin wrapper around `align_words` plus whatever the consumer
needs (SRT formatting, ffmpeg cuts, DB rows, JS event handlers).

## Example pipelines

### Subtitles (.srt) from a transcript

```python
from forcealign import align_words

words = open('transcript.txt').read().split()
timings = align_words('audio.mp3', words)

def fmt(s: float) -> str:
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f'{int(h):02d}:{int(m):02d}:{s:06.3f}'.replace('.', ',')

# group N words per subtitle line
N = 8
with open('out.srt', 'w') as f:
    for i in range(0, len(timings), N):
        chunk = timings[i:i + N]
        f.write(f'{i // N + 1}\n')
        f.write(f'{fmt(chunk[0].start)} --> {fmt(chunk[-1].end)}\n')
        f.write(' '.join(t.word for t in chunk) + '\n\n')
```

### Karaoke-style web highlighting (mqamt model)

Server side, generate a `timings.json` once:

```python
import json
from forcealign import align_words

words = extract_words_from_html('page.html')   # your job
intro = extract_intro_words('page.html')       # optional
timings = align_words('recitation.mp3', words, intro_words=intro)

json.dump(
    {'timings': [{'start': t.start, 'end': t.end} for t in timings]},
    open('timings.json', 'w'),
)
```

Client side:

```js
const timings = await (await fetch('timings.json')).json();
const spans = document.querySelectorAll('span.word');
audio.ontimeupdate = () => {
  const t = audio.currentTime;
  timings.timings.forEach((slot, i) => {
    spans[i].classList.toggle('current', t >= slot.start && t < slot.end);
  });
};
```

### Dataset slicing for TTS / ASR

```python
import subprocess
from forcealign import align_words

words = open('verified.txt').read().split()
timings = align_words('long.wav', words)

with open('metadata.csv', 'w') as meta:
    for i, t in enumerate(timings):
        if t.score < 0.7 or t.end <= t.start:
            continue
        out = f'clips/{i:06d}.wav'
        subprocess.run([
            'ffmpeg', '-loglevel', 'error', '-y',
            '-ss', f'{max(0, t.start - 0.05)}',
            '-to', f'{t.end + 0.05}',
            '-i', 'long.wav', out,
        ])
        meta.write(f'{out}|{t.word}|{t.score:.3f}\n')
```

### Pronunciation comparison

```python
from forcealign import align_words

words = open('script.txt').read().split()
ref = align_words('reference.wav', words)
learner = align_words('attempt.wav', words)

for r, l in zip(ref, learner):
    if l.score < 0.6 or (l.end - l.start) > 2 * (r.end - r.start):
        print(f'flag: {l.word!r}  score={l.score:.2f}  '
              f'dur={l.end - l.start:.2f}s (ref {r.end - r.start:.2f}s)')
```

### Edit-by-transcript (cut a span)

```python
import subprocess
from forcealign import align_words

words = open('transcript.txt').read().split()
timings = align_words('podcast.wav', words)

# user selected words [i, j] in the UI
i, j = 142, 198
subprocess.run([
    'ffmpeg', '-y', '-i', 'podcast.wav',
    '-ss', f'{timings[i].start}', '-to', f'{timings[j].end}',
    'cut.wav',
])
```

## Limits and gotchas

- **Forced alignment never says "no".** Every input word gets *some* span,
  even if the audio doesn't actually contain that word. Use the per-word
  `score` to flag suspicious alignments rather than treating the timings as
  ground truth.
- **CPU is the default.** GPU works (`device='cuda'`) and is much faster on
  long recordings, but CI doesn't exercise it. MPS is intentionally
  unsupported - CTC alignment is currently unreliable on Apple Silicon.
- **First run downloads ~1 GB** for the MMS_FA checkpoint. Subsequent calls
  are cached in the torch hub directory.
- **Word boundaries are character-level under the hood.** The aligner places
  spans on romanized characters and we group them back into the input
  words. If your input has multi-word "words" (idioms, hyphenated phrases),
  treat the timing as a single span over the whole thing.
- **Empty inputs are preserved as `(0, 0, 0)`** so output indexing matches
  input indexing 1:1. Filter them out downstream if you don't want them.

## Development

```bash
uv sync                              # install deps + dev tools
uv run pytest                        # fast tests
uv run pytest -m slow                # end-to-end (downloads MMS_FA model)
uv run ruff check . && uv run ruff format .
uv run ty check src/
uv run pre-commit install            # one-time, installs git hooks
```

CI runs the fast tier on every push. The slow tier (model download) runs on
manual `workflow_dispatch` only.

See `CLAUDE.md` for design notes.
