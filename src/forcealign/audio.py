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
