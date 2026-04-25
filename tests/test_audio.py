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
