#!/usr/bin/env python3
"""Clean-room predominant-melody pitch extractor (elemusic-melodia-v1).

First-party Python/NumPy/SciPy implementation of the 4-stage pitch-contour
predominant melody extraction method described in:

  Justin Salamon and Emilia Gomez, "Melody Extraction From Polyphonic Music
  Signals Using Pitch Contour Characteristics", IEEE Transactions on Audio,
  Speech, and Language Processing, vol. 20, no. 6, pp. 1759-1770, Aug. 2012.

and the public ReplayGain 1.0 equal-loudness filter specification (David
Robinson, 2001, 44.1 kHz 10th-order Yule-Walker + 2nd-order Butterworth
high-pass IIR cascade).

Contains zero third-party model weights and zero copyleft dependencies
(stdlib, NumPy, SciPy only). Can be called in-process via
`extract_predominant_f0(y, sr=44100, **params)` or invoked as a standalone
CLI worker with the same `IN.npy OUT.npz [PARAMS_JSON]` contract as
`melodia_worker.py`.
"""
from __future__ import annotations

import json
import math
import os
import sys
from array import array
from functools import lru_cache

import numpy as np
from scipy import fft as sp_fft
from scipy import signal as sp_signal

VERSION = "elemusic-melodia-v1"
SR = 44100
FRAME = 2048
HOP = 128

# ReplayGain 1.0 specification (Robinson 2001) 44.1 kHz equal-loudness cascade:
# 10th-order Yule-Walker IIR filter followed by 2nd-order Butterworth high-pass.
# Executed strictly in float64 so recursive poles (max |z| = 0.8973, 0.9850) remain stable.
_YULE_B_44K = np.array([
    0.05418656406430, -0.02911007808948, -0.00848709379851, -0.00851165645469,
    -0.00834990904936, 0.02245293253339, -0.02596338512915, 0.01624864962975,
    -0.00240879051584, 0.00674613682247, -0.00187763777362,
], dtype=np.float64)

_YULE_A_44K = np.array([
    1.00000000000000, -3.47845948550071, 6.36317777566148, -8.54751527471874,
    9.47693607801280, -8.81498681370155, 6.85401540936998, -4.39470996079559,
    2.19611684890774, -0.75104302451432, 0.13149317958808,
], dtype=np.float64)

_BUTTER_B_44K = np.array([
    0.98500175787242, -1.97000351574484, 0.98500175787242,
], dtype=np.float64)

_BUTTER_A_44K = np.array([
    1.00000000000000, -1.96977855582618, 0.97022847566350,
], dtype=np.float64)

DEFAULT_PARAMS = {
    "voicingTolerance": 0.2,
    "guessUnvoiced": False,
    "minDuration": 100.0,               # ms (Salamon & Gomez 2012: 100 ms)
    "magnitudeThreshold": 40.0,         # dB below frame max spectral peak (gamma = 40)
    "peakFrameThreshold": 0.9,          # fraction of frame max salience (tau_+ = 0.9)
    "peakDistributionThreshold": 0.9,   # std devs below S+ salience mean (tau_sigma = 0.9)
    "pitchContinuity": 27.5625,         # cents/ms -> 80 cents per 128/44100 hop
    "timeContinuity": 100.0,            # ms max S- gap bridge (100 ms)
    "minFrequency": 55.0,               # Hz (A1)
    "maxFrequency": 1760.0,             # Hz (A6)
    "filterIterations": 3,              # iterative octave-duplicate + pitch-outlier passes
    "voiceVibrato": False,
    "binResolution": 10.0,              # cents per salience bin (600 bins over 5 octaves)
    "harmonicWeight": 0.8,              # alpha = 0.8 harmonic decay
    "numberHarmonics": 20,              # N_h = 20 harmonics
}

ALLOWED = set(DEFAULT_PARAMS)

_FINE_CENTS = 5.0
_MAX_HARMONIC_HZ = 20000.0
_SILENCE_REL_DB = 55.0
_SILENCE_ABS = 1e-9
_FFT_WORKERS = min(4, os.cpu_count() or 1)


def equal_loudness(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Apply inverse 40-phon equal-loudness pre-emphasis filter in float64."""
    x = np.asarray(y, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("equal_loudness expects a 1D mono array")
    if x.size == 0:
        return x.copy()
    if not np.all(np.isfinite(x)):
        x = np.where(np.isfinite(x), x, 0.0)
    if sr != SR:
        g = math.gcd(int(sr), SR)
        x44 = sp_signal.resample_poly(x, SR // g, int(sr) // g).astype(np.float64, copy=False)
        y44 = sp_signal.lfilter(_BUTTER_B_44K, _BUTTER_A_44K, sp_signal.lfilter(_YULE_B_44K, _YULE_A_44K, x44))
        out = sp_signal.resample_poly(y44, int(sr) // g, SR // g).astype(np.float64, copy=False)
        if out.size > x.size:
            return out[:x.size]
        if out.size < x.size:
            return np.pad(out, (0, x.size - out.size))
        return out
    return sp_signal.lfilter(_BUTTER_B_44K, _BUTTER_A_44K, sp_signal.lfilter(_YULE_B_44K, _YULE_A_44K, x))


@lru_cache(maxsize=8)
def _harmonic_kernel(
    min_freq: float,
    max_freq: float,
    bin_res: float,
    n_harmonics: int,
    harmonic_weight: float,
    max_spec_hz: float,
) -> tuple[np.ndarray, float, int, int]:
    """Precompute float64 harmonic summation matrix W of shape (Q, B).

    Maps fine log-frequency spectral peak grid q (step _FINE_CENTS) onto salience
    pitch bins b (step bin_res) using Salamon & Gomez (2012) Eqs. (7)-(8):
      g(b, h, f) = cos^2(pi/2 * delta_cents / 50) * alpha^(h - 1), |delta_cents| <= 50.
    """
    n_bins = int(round(1200.0 / bin_res * math.log2(max_freq / min_freq))) + 1
    f0_grid = min_freq * (2.0 ** (-60.0 / 1200.0))
    n_fine = int(math.ceil(1200.0 / _FINE_CENTS * math.log2(max_spec_hz / f0_grid))) + 3

    q_cents = -60.0 + np.arange(n_fine, dtype=np.float64) * _FINE_CENTS
    b_cents = np.arange(n_bins, dtype=np.float64) * bin_res

    W = np.zeros((n_fine, n_bins), dtype=np.float64)
    for h in range(1, n_harmonics + 1):
        h_shift = 1200.0 * math.log2(h)
        weight_h = float(harmonic_weight) ** (h - 1)
        diff = (q_cents[:, None] - h_shift) - b_cents[None, :]
        mask = np.abs(diff) <= 50.0
        if np.any(mask):
            cos_val = np.cos((0.5 * math.pi / 50.0) * diff[mask])
            W[mask] += weight_h * (cos_val * cos_val)
    return W, f0_grid, n_fine, n_bins


def _extract_salience_peaks(
    yf: np.ndarray,
    sr: int,
    frame_size: int,
    hop_size: int,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Stages 2 & 3: chunked Hann STFT -> parabolic log-mag peaks -> float64 salience -> frame peaks."""
    n_samples = yf.size
    n_frames = int(math.ceil(n_samples / hop_size)) + 1
    pad_left = frame_size // 2
    needed_len = (n_frames - 1) * hop_size + frame_size
    pad_right = max(0, needed_len - (n_samples + pad_left))
    padded = np.pad(yf, (pad_left, pad_right), mode="constant")

    # O(N) exact frame RMS via cumulative sum of squared float64 samples
    cs_sq = np.empty(padded.size + 1, dtype=np.float64)
    cs_sq[0] = 0.0
    np.cumsum(padded * padded, out=cs_sq[1:])
    starts_idx = np.arange(n_frames, dtype=np.int64) * hop_size
    frame_rms = np.sqrt(np.maximum(cs_sq[starts_idx + frame_size] - cs_sq[starts_idx], 0.0) / float(frame_size))

    # Cast filtered signal to float32 once for zero-padded FFT; peak refinement & salience stay float64
    padded32 = padded.astype(np.float32)
    n_fft = max(4096, 2 * frame_size)
    win64 = np.hanning(frame_size).astype(np.float64)
    win64 *= 2.0 / max(np.sum(win64), 1e-12)
    win32 = win64.astype(np.float32)

    min_freq = float(cfg["minFrequency"])
    max_freq = float(cfg["maxFrequency"])
    bin_res = float(cfg["binResolution"])
    gamma_db = float(cfg["magnitudeThreshold"])
    tau_frame = float(cfg["peakFrameThreshold"])
    n_harm = int(cfg["numberHarmonics"])
    h_weight = float(cfg["harmonicWeight"])

    max_spec_hz = min(float(_MAX_HARMONIC_HZ), 0.5 * sr - (sr / n_fft))
    W, f0_grid, n_fine, _n_bins = _harmonic_kernel(
        min_freq, max_freq, bin_res, n_harm, h_weight, max_spec_hz,
    )

    bin_hz = float(sr) / float(n_fft)
    k_min = max(1, int(math.floor(min_freq / bin_hz)) - 1)
    k_max = min(n_fft // 2 - 1, int(math.ceil(max_spec_hz / bin_hz)) + 1)

    coarse_ratio = 10.0 ** (-(gamma_db + 2.0) / 20.0)
    exact_ratio = 10.0 ** (-gamma_db / 20.0)
    inv_fine_scale = 1200.0 / (_FINE_CENTS * math.log(2.0))
    log_f0_grid = math.log(f0_grid)

    chunk_size = 4096
    all_cents: list[np.ndarray] = []
    all_sal: list[np.ndarray] = []
    all_splus: list[np.ndarray] = []
    frame_counts = np.zeros(n_frames, dtype=np.int32)

    p_stride = padded32.strides[0]
    for start in range(0, n_frames, chunk_size):
        end = min(start + chunk_size, n_frames)
        m_chunk = end - start
        frames = np.lib.stride_tricks.as_strided(
            padded32[start * hop_size:],
            shape=(m_chunk, frame_size),
            strides=(p_stride * hop_size, p_stride),
        )
        w_frames = frames * win32
        spec = sp_fft.rfft(w_frames, n=n_fft, axis=1, workers=_FFT_WORKERS)[:, :k_max + 2]
        mag = np.abs(spec)

        sub = mag[:, k_min:k_max + 1]
        left = mag[:, k_min - 1:k_max]
        right = mag[:, k_min + 1:k_max + 2]
        frame_max_mag = sub.max(axis=1)
        active_frame = frame_max_mag > _SILENCE_ABS
        thresh_coarse = frame_max_mag[:, None] * coarse_ratio
        is_pk = (sub > left) & (sub >= right) & (sub > thresh_coarse) & active_frame[:, None]

        c_idx, rel_k = np.nonzero(is_pk)
        P_chunk = np.zeros((m_chunk, n_fine), dtype=np.float64)
        if c_idx.size > 0:
            k_idx = rel_k + k_min
            a0 = np.maximum(mag[c_idx, k_idx - 1].astype(np.float64), 1e-30)
            b0 = np.maximum(mag[c_idx, k_idx].astype(np.float64), 1e-30)
            g0 = np.maximum(mag[c_idx, k_idx + 1].astype(np.float64), 1e-30)

            alpha_db = 20.0 * np.log10(a0)
            beta_db = 20.0 * np.log10(b0)
            gamma_p_db = 20.0 * np.log10(g0)
            denom = alpha_db - 2.0 * beta_db + gamma_p_db
            p_off = np.where(np.abs(denom) > 1e-12, 0.5 * (alpha_db - gamma_p_db) / denom, 0.0)
            p_off = np.clip(p_off, -0.5, 0.5)

            f_hat = (k_idx.astype(np.float64) + p_off) * bin_hz
            peak_db = beta_db - 0.25 * (alpha_db - gamma_p_db) * p_off
            a_hat = 10.0 ** (peak_db * 0.05)

            a_max_refined = np.zeros(m_chunk, dtype=np.float64)
            np.maximum.at(a_max_refined, c_idx, a_hat)
            keep = (
                (f_hat >= min_freq)
                & (f_hat <= max_spec_hz)
                & (a_hat > a_max_refined[c_idx] * exact_ratio)
            )
            if np.any(keep):
                c_k = c_idx[keep]
                f_k = f_hat[keep]
                a_k = a_hat[keep]

                q_pos = (np.log(f_k) - log_f0_grid) * inv_fine_scale
                q0 = np.floor(q_pos).astype(np.int64)
                valid_q = (q0 >= 0) & (q0 + 1 < n_fine)
                if np.any(valid_q):
                    c_k = c_k[valid_q]
                    q0 = q0[valid_q]
                    frac = q_pos[valid_q] - q0
                    a_k = a_k[valid_q]
                    flat0 = c_k * n_fine + q0
                    P_flat = np.bincount(flat0, weights=a_k * (1.0 - frac), minlength=m_chunk * n_fine)
                    P_flat += np.bincount(flat0 + 1, weights=a_k * frac, minlength=m_chunk * n_fine)
                    P_chunk = P_flat.reshape(m_chunk, n_fine)

        # Stage 3: Harmonic summation salience S_chunk = P_chunk @ W in float64
        S_chunk = P_chunk @ W
        s_mid = S_chunk[:, 1:-1]
        s_left = S_chunk[:, :-2]
        s_right = S_chunk[:, 2:]
        sal_pk = (s_mid > s_left) & (s_mid >= s_right) & (s_mid > 0.0)
        fc, bc_m1 = np.nonzero(sal_pk)
        if fc.size > 0:
            bc = bc_m1 + 1
            y_l = S_chunk[fc, bc - 1]
            y_c = S_chunk[fc, bc]
            y_r = S_chunk[fc, bc + 1]
            s_den = y_l - 2.0 * y_c + y_r
            b_off = np.where(np.abs(s_den) > 1e-15, 0.5 * (y_l - y_r) / s_den, 0.0)
            b_off = np.clip(b_off, -0.5, 0.5)
            pk_sal = y_c - 0.25 * (y_l - y_r) * b_off
            pk_cents = (bc.astype(np.float64) + b_off) * bin_res

            f_sal_max = np.zeros(m_chunk, dtype=np.float64)
            np.maximum.at(f_sal_max, fc, pk_sal)
            in_sp = pk_sal >= (tau_frame * f_sal_max[fc])

            all_cents.append(pk_cents)
            all_sal.append(pk_sal)
            all_splus.append(in_sp)
            frame_counts[start:end] = np.bincount(fc, minlength=m_chunk).astype(np.int32)

    offsets = np.zeros(n_frames + 1, dtype=np.int32)
    np.cumsum(frame_counts, out=offsets[1:])
    if not all_cents:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        return empty_f, empty_f, empty_b, offsets, frame_rms, n_frames

    return (
        np.concatenate(all_cents),
        np.concatenate(all_sal),
        np.concatenate(all_splus),
        offsets,
        frame_rms,
        n_frames,
    )


def _has_vibrato(cents: np.ndarray, frame_rate_hz: float) -> bool:
    """Detect regular 4.5-8.5 Hz pitch modulation of 25-180 cents extent."""
    if cents.size < int(0.25 * frame_rate_hz):
        return False
    win = max(3, int(round(0.2 * frame_rate_hz)) | 1)
    if cents.size <= win:
        detrended = cents - np.mean(cents)
    else:
        cs = np.cumsum(np.insert(cents, 0, 0.0))
        mid = (cs[win:] - cs[:-win]) / win
        pad_l = win // 2
        pad_r = cents.size - mid.size - pad_l
        trend = np.pad(mid, (pad_l, pad_r), mode="edge")
        detrended = cents - trend
    std_c = float(np.std(detrended))
    if not (25.0 <= std_c <= 180.0):
        return False
    zc = int(np.sum(detrended[:-1] * detrended[1:] < 0.0))
    dur_s = cents.size / frame_rate_hz
    rate_hz = 0.5 * zc / max(dur_s, 1e-6)
    return 4.5 <= rate_hz <= 8.5


def _track_contours(
    pk_cents: np.ndarray,
    pk_sal: np.ndarray,
    pk_splus: np.ndarray,
    offsets: np.ndarray,
    n_frames: int,
    max_step_cents: float,
    max_gap_frames: int,
    min_len_frames: int,
) -> list[dict]:
    """Salamon & Gomez (2012) Section II-C: seed-and-grow pitch contour tracking."""
    splus_idx = np.flatnonzero(pk_splus)
    if splus_idx.size == 0:
        return []
    order = splus_idx[np.argsort(-pk_sal[splus_idx], kind="mergesort")]
    peak_frames = np.repeat(np.arange(n_frames, dtype=np.int32), np.diff(offsets))

    cents_arr = array("d", pk_cents.tolist())
    sal_arr = array("d", pk_sal.tolist())
    splus_bytes = bytearray(pk_splus.astype(np.uint8).tobytes())
    used = bytearray(pk_cents.size)
    off_arr = array("i", offsets.tolist())
    pframe_arr = array("i", peak_frames.tolist())

    contours: list[dict] = []
    for seed_i in order.tolist():
        if used[seed_i]:
            continue
        f0_frame = pframe_arr[seed_i]
        used[seed_i] = 1

        # Grow forward
        fwd_peaks: list[int] = []
        fwd_frames: list[int] = []
        fwd_splus: list[int] = []
        prev_c = cents_arr[seed_i]
        gap = 0
        f = f0_frame + 1
        while f < n_frames:
            lo = off_arr[f]
            hi = off_arr[f + 1]
            best_idx = -1
            best_diff = max_step_cents + 1.0
            for idx in range(lo, hi):
                if not used[idx] and splus_bytes[idx]:
                    d = abs(cents_arr[idx] - prev_c)
                    if d <= max_step_cents and d < best_diff:
                        best_diff = d
                        best_idx = idx
            if best_idx >= 0:
                used[best_idx] = 1
                fwd_peaks.append(best_idx)
                fwd_frames.append(f)
                fwd_splus.append(1)
                prev_c = cents_arr[best_idx]
                gap = 0
                f += 1
                continue
            if gap >= max_gap_frames:
                break
            best_idx = -1
            best_diff = max_step_cents + 1.0
            for idx in range(lo, hi):
                if not used[idx] and not splus_bytes[idx]:
                    d = abs(cents_arr[idx] - prev_c)
                    if d <= max_step_cents and d < best_diff:
                        best_diff = d
                        best_idx = idx
            if best_idx >= 0:
                used[best_idx] = 1
                fwd_peaks.append(best_idx)
                fwd_frames.append(f)
                fwd_splus.append(0)
                prev_c = cents_arr[best_idx]
                gap += 1
                f += 1
            else:
                break

        while fwd_splus and fwd_splus[-1] == 0:
            rem = fwd_peaks.pop()
            fwd_frames.pop()
            fwd_splus.pop()
            used[rem] = 0

        # Grow backward
        bwd_peaks: list[int] = []
        bwd_frames: list[int] = []
        bwd_splus: list[int] = []
        prev_c = cents_arr[seed_i]
        gap = 0
        f = f0_frame - 1
        while f >= 0:
            lo = off_arr[f]
            hi = off_arr[f + 1]
            best_idx = -1
            best_diff = max_step_cents + 1.0
            for idx in range(lo, hi):
                if not used[idx] and splus_bytes[idx]:
                    d = abs(cents_arr[idx] - prev_c)
                    if d <= max_step_cents and d < best_diff:
                        best_diff = d
                        best_idx = idx
            if best_idx >= 0:
                used[best_idx] = 1
                bwd_peaks.append(best_idx)
                bwd_frames.append(f)
                bwd_splus.append(1)
                prev_c = cents_arr[best_idx]
                gap = 0
                f -= 1
                continue
            if gap >= max_gap_frames:
                break
            best_idx = -1
            best_diff = max_step_cents + 1.0
            for idx in range(lo, hi):
                if not used[idx] and not splus_bytes[idx]:
                    d = abs(cents_arr[idx] - prev_c)
                    if d <= max_step_cents and d < best_diff:
                        best_diff = d
                        best_idx = idx
            if best_idx >= 0:
                used[best_idx] = 1
                bwd_peaks.append(best_idx)
                bwd_frames.append(f)
                bwd_splus.append(0)
                prev_c = cents_arr[best_idx]
                gap += 1
                f -= 1
            else:
                break

        while bwd_splus and bwd_splus[-1] == 0:
            rem = bwd_peaks.pop()
            bwd_frames.pop()
            bwd_splus.pop()
            used[rem] = 0

        total_len = len(bwd_peaks) + 1 + len(fwd_peaks)
        if total_len < min_len_frames:
            continue

        bwd_peaks.reverse()
        bwd_frames.reverse()
        c_peaks = bwd_peaks + [seed_i] + fwd_peaks
        start_f = bwd_frames[0] if bwd_frames else f0_frame
        end_f = fwd_frames[-1] if fwd_frames else f0_frame
        c_cents = np.fromiter((cents_arr[p] for p in c_peaks), dtype=np.float64, count=total_len)
        c_sal = np.fromiter((sal_arr[p] for p in c_peaks), dtype=np.float64, count=total_len)
        tot_sal = float(np.sum(c_sal))
        contours.append({
            "start": int(start_f),
            "end": int(end_f),
            "len": int(total_len),
            "cents": c_cents,
            "sal": c_sal,
            "tot_sal": tot_sal,
            "mean_sal": tot_sal / total_len,
            "std_cents": float(np.std(c_cents)),
        })
    return contours


def _compute_pitch_mean_trajectory(
    contours: list[dict],
    n_frames: int,
    smooth_frames: int,
) -> np.ndarray | None:
    """5-second smoothed mean-salience-weighted pitch trajectory P_mean[m] (Section II-D.3 Eq. 15)."""
    if not contours:
        return None
    w_sum = np.zeros(n_frames, dtype=np.float64)
    wp_sum = np.zeros(n_frames, dtype=np.float64)
    for c in contours:
        s, e = c["start"], c["end"] + 1
        w = c["mean_sal"]
        w_sum[s:e] += w
        wp_sum[s:e] += w * c["cents"]

    voiced = w_sum > 0.0
    if not np.any(voiced):
        return None
    idx = np.flatnonzero(voiced)
    raw = np.interp(np.arange(n_frames, dtype=np.float64), idx.astype(np.float64), wp_sum[idx] / w_sum[idx])
    win = max(3, min(int(smooth_frames) | 1, (n_frames // 2) * 2 + 1))
    if n_frames <= win:
        return np.full(n_frames, float(np.mean(raw)), dtype=np.float64)
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    padded = np.pad(raw, (pad_l, pad_r), mode="edge")
    cs = np.cumsum(np.insert(padded, 0, 0.0))
    return (cs[win:] - cs[:-win]) / float(win)


def _filter_octave_and_outliers(
    contours: list[dict],
    n_frames: int,
    smooth_frames: int,
    iterations: int,
) -> tuple[list[dict], list[dict], np.ndarray | None]:
    """Iterative octave-duplicate and pitch-outlier removal (Salamon & Gomez Section II-D.3).

    Returns `(kept_voiced, demoted_outliers, p_mean)`. Overlapping octave duplicates are
    permanently discarded; solo pitch outliers are demoted out of primary voiced contours
    (and remain eligible only for `guessUnvoiced=True` when no primary contour is active).
    """
    active = list(contours)
    demoted_outliers: list[dict] = []
    p_mean = _compute_pitch_mean_trajectory(active, n_frames, smooth_frames)
    if p_mean is None or iterations <= 0:
        return active, demoted_outliers, p_mean

    for _ in range(iterations):
        if len(active) > 1:
            active.sort(key=lambda c: (c["start"], -c["tot_sal"]))
            dropped = bytearray(len(active))
            for i, ca in enumerate(active):
                if dropped[i]:
                    continue
                sa, ea = ca["start"], ca["end"]
                for j in range(i + 1, len(active)):
                    if dropped[j]:
                        continue
                    cb = active[j]
                    sb, eb = cb["start"], cb["end"]
                    if sb > ea:
                        break
                    ov_s = max(sa, sb)
                    ov_e = min(ea, eb)
                    if ov_e < ov_s:
                        continue
                    pa = ca["cents"][ov_s - sa: ov_e - sa + 1]
                    pb = cb["cents"][ov_s - sb: ov_e - sb + 1]
                    mean_diff = float(np.mean(np.abs(pa - pb)))
                    if abs(mean_diff - 1200.0) <= 50.0:
                        pm = p_mean[ov_s: ov_e + 1]
                        dist_a = float(np.mean(np.abs(pa - pm)))
                        dist_b = float(np.mean(np.abs(pb - pm)))
                        if dist_a <= dist_b:
                            dropped[j] = 1
                        else:
                            dropped[i] = 1
                            break
            active = [c for k, c in enumerate(active) if not dropped[k]]

        p_mean = _compute_pitch_mean_trajectory(active, n_frames, smooth_frames)
        if p_mean is None:
            break

        kept: list[dict] = []
        newly_demoted: list[dict] = []
        for c in active:
            pm = p_mean[c["start"]: c["end"] + 1]
            if float(np.mean(np.abs(c["cents"] - pm))) <= 1200.0:
                kept.append(c)
            else:
                newly_demoted.append(c)
        if not kept:
            break
        demoted_outliers.extend(newly_demoted)
        active = kept
        p_mean = _compute_pitch_mean_trajectory(active, n_frames, smooth_frames)

    return active, demoted_outliers, p_mean


def extract_predominant_f0(
    y: np.ndarray,
    sr: int = SR,
    *,
    frameSize: int = FRAME,
    hopSize: int = HOP,
    **params,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract predominant melody f0 (Hz) and confidence on frame grid `i * hopSize / sr`.

    Unvoiced frames return `0.0` Hz. Voiced primary contours have positive confidence in
    `(0, 1]`; secondary contours selected when `guessUnvoiced=True` carry negative
    confidence in `[-1, 0)`.
    """
    unknown = set(params) - ALLOWED
    if unknown:
        raise ValueError(f"Unknown MELODIA parameters: {sorted(unknown)}; allowed: {sorted(ALLOWED)}")
    cfg = dict(DEFAULT_PARAMS)
    cfg.update(params)

    x = np.asarray(y, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("extract_predominant_f0 expects a 1D mono array")
    if x.size == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    n_out_frames = int(math.ceil(x.size / hopSize)) + 1

    if sr != SR:
        g = math.gcd(int(sr), SR)
        x44 = sp_signal.resample_poly(x, SR // g, int(sr) // g).astype(np.float64, copy=False)
        eff_sr, eff_frame, eff_hop = SR, FRAME, HOP
    else:
        x44 = x
        eff_sr, eff_frame, eff_hop = SR, int(frameSize), int(hopSize)

    # Stage 1: Equal-loudness pre-emphasis filter (float64)
    yf = equal_loudness(x44, sr=eff_sr)
    peak_amp = float(np.max(np.abs(yf))) if yf.size else 0.0
    if peak_amp < _SILENCE_ABS:
        z = np.zeros(n_out_frames, dtype=np.float32)
        return z, z.copy()

    # Stages 2 & 3: Sinusoidal peak extraction + float64 harmonic summation salience
    pk_cents, pk_sal, pk_splus, offsets, frame_rms, n_frames = _extract_salience_peaks(
        yf, eff_sr, eff_frame, eff_hop, cfg,
    )
    if pk_cents.size == 0:
        z = np.zeros(n_out_frames, dtype=np.float32)
        return z, z.copy()

    max_rms = float(np.max(frame_rms)) if frame_rms.size else 0.0
    rms_floor = max(_SILENCE_ABS, max_rms * (10.0 ** (-_SILENCE_REL_DB / 20.0)))
    silent_frame = frame_rms < rms_floor
    if np.any(silent_frame):
        peak_frames_mask = np.repeat(silent_frame, np.diff(offsets))
        pk_splus = pk_splus & (~peak_frames_mask)

    sp_vals = pk_sal[pk_splus]
    if sp_vals.size > 0:
        mu_sp = float(np.mean(sp_vals))
        sd_sp = float(np.std(sp_vals))
        tau_dist = float(cfg["peakDistributionThreshold"])
        pk_splus = pk_splus & (pk_sal >= (mu_sp - tau_dist * sd_sp))

    # Stage 4: Contour tracking, characterization, iterative octave/outlier filtering, selection
    hop_ms = 1000.0 * eff_hop / eff_sr
    max_step_cents = float(cfg["pitchContinuity"]) * hop_ms
    max_gap_frames = max(0, int(round(float(cfg["timeContinuity"]) / hop_ms)))
    min_len_frames = max(1, int(round(float(cfg["minDuration"]) / hop_ms)))

    contours = _track_contours(
        pk_cents, pk_sal, pk_splus, offsets, n_frames,
        max_step_cents=max_step_cents,
        max_gap_frames=max_gap_frames,
        min_len_frames=min_len_frames,
    )
    if not contours:
        z = np.zeros(n_out_frames, dtype=np.float32)
        return z, z.copy()

    mean_sals = np.array([c["mean_sal"] for c in contours], dtype=np.float64)
    mu_cm = float(np.mean(mean_sals))
    # Guard unimodal solo-melody case where all notes share equal amplitude (sd_cm -> 0)
    sd_cm = max(float(np.std(mean_sals)), 0.25 * mu_cm)
    voicing_tol = float(cfg["voicingTolerance"])
    use_vibrato = bool(cfg["voiceVibrato"])
    frame_rate_hz = eff_sr / float(eff_hop)

    voiced_pool: list[dict] = []
    unvoiced_pool: list[dict] = []
    for c in contours:
        tol = voicing_tol
        if c["std_cents"] > 40.0 or (use_vibrato and _has_vibrato(c["cents"], frame_rate_hz)):
            tol = voicing_tol + 0.2
        if c["mean_sal"] >= (mu_cm - tol * sd_cm):
            voiced_pool.append(c)
        else:
            unvoiced_pool.append(c)

    smooth_frames = int(round(5.0 * frame_rate_hz))
    n_iter = int(cfg["filterIterations"])
    voiced_clean, demoted_outliers, _p_mean = _filter_octave_and_outliers(
        voiced_pool, n_frames, smooth_frames, n_iter,
    )

    min_freq = float(cfg["minFrequency"])
    global_max_sal = max(float(np.max(pk_sal)), 1e-12)

    pitch_44 = np.zeros(n_frames, dtype=np.float64)
    conf_44 = np.zeros(n_frames, dtype=np.float64)
    best_tot = np.full(n_frames, -1.0, dtype=np.float64)

    for c in voiced_clean:
        s, e = c["start"], c["end"] + 1
        tot = c["tot_sal"]
        win_mask = (tot > best_tot[s:e]) & (~silent_frame[s:e])
        if np.any(win_mask):
            idx = np.flatnonzero(win_mask)
            best_tot[s + idx] = tot
            pitch_44[s + idx] = min_freq * (2.0 ** (c["cents"][idx] / 1200.0))
            conf_44[s + idx] = np.clip(c["sal"][idx] / global_max_sal, 1e-6, 1.0)

    if bool(cfg["guessUnvoiced"]):
        # Secondary non-voiced contours (overlapping octave duplicates already discarded)
        sec_pool = unvoiced_pool + demoted_outliers
        if sec_pool:
            sec_best = np.full(n_frames, -1.0, dtype=np.float64)
            for c in sec_pool:
                s, e = c["start"], c["end"] + 1
                tot = c["tot_sal"]
                unfilled = (pitch_44[s:e] <= 0.0) & (~silent_frame[s:e]) & (tot > sec_best[s:e])
                if np.any(unfilled):
                    idx = np.flatnonzero(unfilled)
                    sec_best[s + idx] = tot
                    pitch_44[s + idx] = min_freq * (2.0 ** (c["cents"][idx] / 1200.0))
                    conf_44[s + idx] = -np.clip(c["sal"][idx] / global_max_sal, 1e-6, 1.0)

    if sr != SR or eff_hop != hopSize:
        t_dst = np.arange(n_out_frames, dtype=np.float64) * (hopSize / float(sr))
        nearest = np.clip(np.round(t_dst / (eff_hop / float(eff_sr))).astype(np.int64), 0, n_frames - 1)
        return pitch_44[nearest].astype(np.float32), conf_44[nearest].astype(np.float32)

    return pitch_44.astype(np.float32), conf_44.astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) not in (2, 3) or not args[1].endswith(".npz"):
        raise SystemExit("usage: elemusic_melodia.py IN.npy OUT.npz [PARAMS_JSON]")
    extra = json.loads(args[2]) if len(args) == 3 else {}
    if not isinstance(extra, dict) or set(extra) - ALLOWED:
        raise SystemExit(f"parameters must be a JSON object with keys from {sorted(ALLOWED)}")
    y = np.load(args[0]).astype(np.float32)
    if y.ndim != 1 or y.size == 0:
        raise SystemExit("expects a non-empty mono float32 array")
    pitch, confidence = extract_predominant_f0(y, sr=SR, frameSize=FRAME, hopSize=HOP, **extra)
    np.savez(args[1], pitch=pitch, confidence=confidence, sr=SR, hop=HOP, frame=FRAME)
    print(json.dumps({
        "elemusic_melodia": VERSION,
        "frames": int(pitch.size),
        "params": extra,
        "voiced": int((pitch > 0).sum()),
        "sr": SR,
        "hop": HOP,
        "frame": FRAME,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
