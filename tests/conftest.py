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
