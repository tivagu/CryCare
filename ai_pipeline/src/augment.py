"""On-the-fly training-only audio and Log-Mel augmentations (SPEC section 3.6)."""

from __future__ import annotations

from typing import Optional, Sequence

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from ai_pipeline.src.audio_io import normalize_window, pad_or_trim_zero


def mix_real_noise(
    y: np.ndarray,
    noise_pool: Sequence[np.ndarray],
    label: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Real-noise mixing:
    - Cry (label=1), p=0.65: mix random train noise/music/speech/ESC-50 window at SNR [0.0, 20.0] dB.
    - Non-Cry (label=0), p=0.30: optionally mix two train non-cry/noise clips at SNR [0.0, 18.0] dB.
    """
    if not noise_pool:
        return y

    p = 0.65 if label == 1 else 0.30
    if rng.random() >= p:
        return y

    noise = noise_pool[int(rng.integers(0, len(noise_pool)))]
    if len(noise) != len(y):
        noise = pad_or_trim_zero(noise, len(y))

    y_rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64)) + 1e-9))
    n_rms = float(np.sqrt(np.mean(np.square(noise, dtype=np.float64)) + 1e-9))
    if n_rms < 1e-6 or y_rms < 1e-6:
        return y

    snr_db = float(rng.uniform(0.0, 20.0 if label == 1 else 18.0))
    target_n_rms = y_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise * (target_n_rms / n_rms)
    mixed = y + scaled_noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed * (0.95 / peak)
    return mixed.astype(np.float32)


def apply_gain_and_floor(
    y: np.ndarray,
    rng: np.random.Generator,
    p: float = 0.50,
) -> np.ndarray:
    """Random gain [-18 dB, 0 dB] plus subtle sensor/room noise floor before window normalization."""
    if rng.random() >= p:
        return y
    gain_db = float(rng.uniform(-18.0, 0.0))
    gain = 10.0 ** (gain_db / 20.0)
    floor_std = float(rng.uniform(1e-4, 2e-3))
    noise_floor = rng.normal(0.0, floor_std, size=len(y)).astype(np.float32)
    return (y * gain + noise_floor).astype(np.float32)


def apply_mic_room_eq(
    y: np.ndarray,
    rng: np.random.Generator,
    sr: int = 16000,
    p: float = 0.40,
) -> np.ndarray:
    """Random biquad/SOS bandpass or tilt EQ (150-6500 Hz) simulating INMP441 & room acoustics."""
    if rng.random() >= p:
        return y
    nyq = 0.5 * sr
    low_hz = float(rng.uniform(150.0, 450.0))
    high_hz = float(rng.uniform(3500.0, 6500.0))
    mode = int(rng.integers(0, 3))
    try:
        if mode == 0:
            sos = butter(2, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
            out = sosfilt(sos, y)
        elif mode == 1:
            sos = butter(2, low_hz / nyq, btype="highpass", output="sos")
            out = sosfilt(sos, y)
        else:
            sos = butter(2, high_hz / nyq, btype="lowpass", output="sos")
            out = sosfilt(sos, y)
        # Blend lightly with dry signal to mimic +/-6 dB shelf/tilt
        alpha = float(rng.uniform(0.35, 0.85))
        return ((1.0 - alpha) * y + alpha * out).astype(np.float32)
    except Exception:
        return y


def apply_zero_pad_time_shift(
    y: np.ndarray,
    rng: np.random.Generator,
    max_shift_samples: int = 4000,
    p: float = 0.50,
) -> np.ndarray:
    """Shift by [-4000, +4000] samples (+/-0.25s) with zero-padding (NO np.roll)."""
    if rng.random() >= p:
        return y
    shift = int(rng.integers(-max_shift_samples, max_shift_samples + 1))
    if shift == 0:
        return y
    out = np.zeros_like(y, dtype=np.float32)
    if shift > 0:
        out[shift:] = y[:-shift]
    else:
        s = -shift
        out[:-s] = y[s:]
    return out


def apply_light_pitch_shift(
    y: np.ndarray,
    rng: np.random.Generator,
    sr: int = 16000,
    max_semitones: float = 1.5,
    p: float = 0.25,
) -> np.ndarray:
    """Light pitch shift (+/-1.5 semitones), preserving exact length."""
    if rng.random() >= p:
        return y
    steps = float(rng.uniform(-max_semitones, max_semitones))
    if abs(steps) < 0.05:
        return y
    shifted = librosa.effects.pitch_shift(y.astype(np.float32), sr=sr, n_steps=steps)
    return pad_or_trim_zero(shifted.astype(np.float32), len(y))


def augment_waveform_train(
    y: np.ndarray,
    label: int,
    rng: np.random.Generator,
    noise_pool: Optional[Sequence[np.ndarray]] = None,
    sr: int = 16000,
) -> np.ndarray:
    """Apply full waveform-level training augmentation chain and re-normalize cleanly."""
    out = np.asarray(y, dtype=np.float32)
    if noise_pool:
        out = mix_real_noise(out, noise_pool=noise_pool, label=label, rng=rng)
    out = apply_gain_and_floor(out, rng=rng, p=0.50)
    out = apply_mic_room_eq(out, rng=rng, sr=sr, p=0.40)
    out = apply_zero_pad_time_shift(out, rng=rng, max_shift_samples=4000, p=0.50)
    out = apply_light_pitch_shift(out, rng=rng, sr=sr, max_semitones=1.5, p=0.25)
    y_norm, _, _ = normalize_window(out, window_samples=len(y))
    return y_norm


def apply_spec_augment(
    mel_spec: np.ndarray,
    rng: np.random.Generator,
    p: float = 0.60,
    max_freq_masks: int = 2,
    max_freq_width: int = 6,
    max_time_masks: int = 2,
    max_time_width: int = 20,
    fill_value: float = 0.0,
) -> np.ndarray:
    """
    SpecAugment on post-Z-score (40, 201) or (40, 201, 1) Log-Mel tensor:
    up to 2 frequency masks (F <= 6) and 2 time masks (T <= 20) filled with 0.0.
    """
    if rng.random() >= p:
        return mel_spec

    out = mel_spec.copy()
    n_mels, n_frames = out.shape[0], out.shape[1]

    n_f = int(rng.integers(1, max_freq_masks + 1))
    for _ in range(n_f):
        f = int(rng.integers(1, min(max_freq_width, n_mels) + 1))
        f0 = int(rng.integers(0, max(1, n_mels - f + 1)))
        out[f0 : f0 + f, ...] = fill_value

    n_t = int(rng.integers(1, max_time_masks + 1))
    for _ in range(n_t):
        t = int(rng.integers(1, min(max_time_width, n_frames) + 1))
        t0 = int(rng.integers(0, max(1, n_frames - t + 1)))
        out[:, t0 : t0 + t, ...] = fill_value

    return out
