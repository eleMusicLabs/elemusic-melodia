from __future__ import annotations

import numpy as np
import elemusic_melodia as melodia


def test_silence_returns_unvoiced_zeros() -> None:
    y = np.zeros(44100, dtype=np.float32)
    f0, conf = melodia.extract_predominant_f0(y, sr=44100)
    assert f0.ndim == 1 and conf.shape == f0.shape
    assert np.all(f0 == 0.0)


def test_harmonic_lead_a4_tracks_440hz() -> None:
    sr = 44100
    t = np.arange(int(sr * 1.5), dtype=np.float64) / sr
    # Rich harmonic tone at 440 Hz (A4) over quieter low-register accompaniment
    lead = 0.55 * np.sin(2 * np.pi * 440.0 * t) + 0.25 * np.sin(2 * np.pi * 880.0 * t) + 0.12 * np.sin(2 * np.pi * 1320.0 * t)
    bass = 0.08 * np.sin(2 * np.pi * 110.0 * t)
    y = (lead + bass).astype(np.float32)
    f0, conf = melodia.extract_predominant_f0(y, sr=sr, guessUnvoiced=False)
    voiced = f0[f0 > 0.0]
    assert voiced.size > int(0.75 * f0.size)
    assert abs(float(np.median(voiced)) - 440.0) < 3.0
    assert np.all(np.isfinite(conf))


def test_equal_loudness_stability() -> None:
    rng = np.random.RandomState(42)
    y = (rng.randn(44100) * 0.1).astype(np.float32)
    out = melodia.equal_loudness(y)
    assert out.shape == y.shape
    assert np.all(np.isfinite(out))
