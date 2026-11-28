# elemusic-melodia-v1: Clean-Room Predominant-Melody Pitch & Salience Extractor (Apache-2.0)

[![CI](https://github.com/eleMusicLabs/elemusic-melodia/actions/workflows/ci.yml/badge.svg)](https://github.com/eleMusicLabs/elemusic-melodia/actions/workflows/ci.yml)
[![GitHub Repo](https://img.shields.io/badge/GitHub-eleMusicLabs%2Felemusic--melodia-181717?style=flat-square)](https://github.com/eleMusicLabs/elemusic-melodia)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-elemusic--melodia--v1-f59e0b?style=flat-square)](https://huggingface.co/elemusic/elemusic-melodia-v1)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-16a34a?style=flat-square)](LICENSE)
[![Browser MIDI Studio](https://img.shields.io/badge/Free_MIDI_Studio-elemusic.studio-2563eb?style=flat-square)](https://elemusic.studio)

**`elemusic-melodia-v1`** is a standalone, **AGPL-free** Python / NumPy / SciPy implementation of the 4-stage pitch-contour predominant-melody extraction algorithm introduced by **Justin Salamon & Emilia Gomez (IEEE TASLP, 2012)** and the **ReplayGain 1.0** equal-loudness filter specification (**David Robinson, 2001**).

## Why We Built This

Music Information Retrieval (MIR), cover-song detection, and music-generation evaluation pipelines frequently need predominant-melody `f0` extraction on polyphonic mixes (vocals, saxophone, flute, strings, guitar, or synth leads over chords and drums) without linking `AGPLv3` or `GPL` C++ libraries in production services.

`elemusic-melodia-v1` is authored from scratch in pure Python (`numpy` + `scipy` `BSD-3-Clause` only, `0` learned weights, `0` copyleft dependencies) directly from the published equations:

1. **Float64 Equal-Loudness Pre-Emphasis:** 44.1 kHz 10th-order Yule-Walker IIR (`max |z| = 0.8973`) cascaded with a 2nd-order Butterworth high-pass (`max |z| = 0.9850`) in `float64` (`scipy.signal.lfilter`) so recursive poles avoid `float32` drift.
2. **Parabolic Zero-Padded STFT Peak Extraction:** Centered 2048-sample Hann window (`hop = 128` at `44.1 kHz` = `2.9025 ms`), 4096-point `rfft`, log-magnitude parabolic bin/amplitude interpolation, and `-40 dB` frame peak pruning.
3. **601-Bin Harmonic Summation Salience:** 5-cent fine log-frequency splatting multiplied in `float64` BLAS against the 20-harmonic (`alpha = 0.8^(h-1)`, cosine-squared) salience kernel from `55 Hz` (`A1`) to `1760 Hz` (`A6` at `10` cents/bin).
4. **Iterative Pitch-Contour Tracking & Voicing:** Seed-and-grow salience contour tracking (`80` cents/hop continuity, `100 ms` gap bridging, `100 ms` minimum contour duration), bimodal salience voicing with unimodal solo-melody guard, 3-pass `1200 +/- 50` cent octave-duplicate removal, and optional `guessUnvoiced=True` secondary contour fill.

## Installation & Quickstart

### Option A: Install via pip from GitHub

```bash
pip install git+https://github.com/eleMusicLabs/elemusic-melodia.git
```

```python
import elemusic_melodia as melodia

# mono float32 waveform `audio_44k` at 44,100 Hz
pitch_hz, confidence = melodia.extract_predominant_f0(
    audio_44k,
    sr=44100,
    guessUnvoiced=False,  # True to fill unvoiced frames from secondary contours
)
# pitch_hz: float32 (N_frames,) in Hz (0.0 on unvoiced frames), hop = 128 samples (~2.90 ms)
```

### Option B: Load Single-File Module from Hugging Face Hub

```python
import importlib.util
from huggingface_hub import hf_hub_download

path = hf_hub_download("elemusic/elemusic-melodia-v1", "elemusic_melodia.py")
spec = importlib.util.spec_from_file_location("elemusic_melodia", path)
melodia = importlib.util.module_from_spec(spec)
spec.loader.exec_module(melodia)

pitch_hz, confidence = melodia.extract_predominant_f0(audio_44k, sr=44100)
```

### Option C: Standalone CLI Worker (`IN.npy -> OUT.npz`)

```bash
python elemusic_melodia.py input_mono_44k.npy output_f0.npz '{"guessUnvoiced": true}'
```

## Validation & Runtime Benchmark

Evaluated across **80 stratified polyphonic music tracks** (`207.24` audio minutes at `44.1 kHz`) against reference predominant-melody contours and 20x bar-shuffled negative-control floors:

| Metric | Value |
|---|---|
| **Pearson `r` (Melody Similarity)** | **`0.9767`** |
| **Spearman `rho`** | **`0.9727`** |
| **Mean / Median Absolute Delta** | **`0.0276` / `0.0218`** |
| **Negative-Control Floor Margin Agreement** | **`98.75%` (`79 / 80`)** |
| **Median Runtime per 2-Minute Track (Apple Silicon CPU, 1 process)** | **`2.835 s` (`42.3x` real-time)** |
| **Module SHA-256** | `c2d6b84b014bdc32c95d82d6b0272375d02044a9182b152f69dcd918644eb2a0` |

## Scientific Citations & Acknowledgments

Please cite the original algorithm paper by Justin Salamon and Emilia Gomez:

```bibtex
@article{salamon2012melody,
  author  = {Salamon, Justin and G{\'o}mez, Emilia},
  title   = {Melody Extraction From Polyphonic Music Signals Using Pitch Contour Characteristics},
  journal = {IEEE Transactions on Audio, Speech, and Language Processing},
  volume  = {20},
  number  = {6},
  pages   = {1759--1770},
  year    = {2012},
  doi     = {10.1109/TASL.2012.2188515}
}
```

- Equal-loudness filter coefficients follow the public **ReplayGain 1.0** specification by **David Robinson (2001)**.
- Released under the **Apache License 2.0** by [eleMusic Labs](https://studio.elemusiclabs.com) ([elemusic.studio](https://elemusic.studio) | [GitHub](https://github.com/eleMusicLabs) | [Hugging Face Collection](https://huggingface.co/collections/elemusic/elemusic-open-music-mir-and-yue2-tools-6b0a53fa62edc30a0fe65ec8)).
