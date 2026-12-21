"""Safe audio I/O, windowing, DC removal, and normalization utilities for CryCare."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf
import yaml

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".3gp", ".aac", ".opus", ".webm"}
FFMPEG_PREFERRED_EXTS = {".m4a", ".3gp", ".mp3", ".aac", ".opus", ".webm", ".ogg"}

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load pipeline YAML configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_md5(file_path: str | Path, chunk_size: int = 65536) -> str:
    """Compute MD5 hex digest using chunked 64 KB reads."""
    hasher = hashlib.md5()
    with Path(file_path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _decode_with_ffmpeg(
    file_path: Path,
    target_sr: int,
    ffmpeg_bin: str = "D:/MSYS2/ucrt64/bin/ffmpeg.exe",
) -> Tuple[np.ndarray, int]:
    """Decode audio file to mono float32 PCM at target_sr using ffmpeg."""
    cmd = [
        str(ffmpeg_bin),
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(file_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed for {file_path}: {err}")
    if not proc.stdout:
        return np.zeros(0, dtype=np.float32), target_sr
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return audio, target_sr


def load_audio_mono_16k(
    file_path: str | Path,
    target_sr: int = 16000,
    ffmpeg_bin: str = "D:/MSYS2/ucrt64/bin/ffmpeg.exe",
) -> Tuple[np.ndarray, int]:
    """Decode audio file to 1D float32 mono at target_sr (16000 Hz)."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in FFMPEG_PREFERRED_EXTS and Path(ffmpeg_bin).exists():
        audio, sr = _decode_with_ffmpeg(path, target_sr=target_sr, ffmpeg_bin=ffmpeg_bin)
    else:
        try:
            data, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = np.mean(data, axis=1, dtype=np.float32)
            else:
                data = np.asarray(data, dtype=np.float32)
            if orig_sr != target_sr and data.size > 0:
                audio = librosa.resample(data, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
            else:
                audio = data
            sr = target_sr
        except Exception:
            if Path(ffmpeg_bin).exists():
                audio, sr = _decode_with_ffmpeg(path, target_sr=target_sr, ffmpeg_bin=ffmpeg_bin)
            else:
                data, _ = librosa.load(str(path), sr=target_sr, mono=True)
                audio = np.asarray(data, dtype=np.float32)
                sr = target_sr

    if audio.size > 0 and not np.all(np.isfinite(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    return audio, sr


def compute_dbfs(y_dc: np.ndarray) -> float:
    """Compute RMS energy in dBFS after DC removal."""
    if y_dc.size == 0:
        return -120.0
    rms_sq = float(np.mean(np.square(y_dc, dtype=np.float64)))
    return float(10.0 * np.log10(rms_sq + 1e-8))


def compute_clip_ratio(y_win: np.ndarray) -> float:
    """Compute fraction of samples clipped at |x| >= 0.99."""
    if y_win.size == 0:
        return 0.0
    return float(np.mean(np.abs(y_win) >= 0.99))


def pad_or_trim_zero(y: np.ndarray, target_len: int) -> np.ndarray:
    """Zero-pad at end (NO wrap padding) or trim to exact target_len."""
    if len(y) == target_len:
        return np.asarray(y, dtype=np.float32)
    if len(y) > target_len:
        return np.asarray(y[:target_len], dtype=np.float32)
    out = np.zeros(target_len, dtype=np.float32)
    if len(y) > 0:
        out[: len(y)] = y
    return out


def normalize_window(
    y_win: np.ndarray,
    window_samples: int = 32000,
    target_peak: float = 0.95,
) -> Tuple[np.ndarray, float, float]:
    """
    Zero-pad if needed (never wrap), measure clip_ratio, subtract DC mean
    BEFORE peak normalization, compute dBFS, and peak-normalize to 0.95.
    """
    y_padded = pad_or_trim_zero(y_win, window_samples)
    clip_ratio = compute_clip_ratio(y_padded)
    dc_mean = float(np.mean(y_padded, dtype=np.float64))
    y_dc = (y_padded - dc_mean).astype(np.float32)
    dbfs = compute_dbfs(y_dc)

    max_abs = float(np.max(np.abs(y_dc)))
    if max_abs > 1e-6:
        y_norm = (y_dc * (target_peak / max_abs)).astype(np.float32)
    else:
        y_norm = np.zeros(window_samples, dtype=np.float32)

    return y_norm, dbfs, clip_ratio


def slice_windows(
    y: np.ndarray,
    window_samples: int = 32000,
    hop_samples: int = 16000,
    min_tail_samples: int | None = None,
) -> List[np.ndarray]:
    """
    Slice 1D audio into fixed-size windows using hop_samples stride.
    Short clips or trailing tails are zero-padded at the end (no mode='wrap').
    """
    if y.size == 0:
        return []
    if min_tail_samples is None:
        min_tail_samples = window_samples // 4

    if len(y) <= window_samples:
        return [pad_or_trim_zero(y, window_samples)]

    windows: List[np.ndarray] = []
    n = len(y)
    start = 0
    while start < n:
        rem = n - start
        if start > 0 and rem < min_tail_samples:
            break
        chunk = y[start : start + window_samples]
        windows.append(pad_or_trim_zero(chunk, window_samples))
        if start + window_samples >= n:
            break
        start += hop_samples
    return windows


def save_wav_16k_pcm16(path: str | Path, y: np.ndarray, sr: int = 16000) -> None:
    """Save 1D float32 array in [-1, 1] as 16-bit PCM WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(y, -1.0, 1.0)
    sf.write(str(out_path), clipped, sr, subtype="PCM_16")
