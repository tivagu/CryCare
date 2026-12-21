"""Exact 40x201 Log-Mel feature extractor matching firmware acoustic_dsp.c (SPEC section 4.1)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal.windows import hann
from tqdm import tqdm

from ai_pipeline.src.audio_io import load_config, pad_or_trim_zero

DEFAULT_TARGET_SR = 16000
DEFAULT_WINDOW_SAMPLES = 32000
DEFAULT_HOP_SAMPLES = 16000
DEFAULT_N_FFT = 512
DEFAULT_HOP_LENGTH = 160
DEFAULT_N_MELS = 40
DEFAULT_FMIN_HZ = 50.0
DEFAULT_FMAX_HZ = 7600.0
DEFAULT_N_FRAMES = 201


def hz_to_mel_htk(hz: np.ndarray | float) -> np.ndarray | float:
    """HTK Mel scale matching acoustic_dsp.c HzToMel()."""
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz_htk(mel: np.ndarray | float) -> np.ndarray | float:
    """Inverse HTK Mel scale matching acoustic_dsp.c MelToHz()."""
    return 700.0 * (np.power(10.0, np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_hann_window(n_fft: int = DEFAULT_N_FFT, sym: bool = True) -> np.ndarray:
    """Symmetric Hann window matching esp-dsp dsps_wind_hann_f32."""
    return hann(n_fft, sym=sym).astype(np.float32)


def build_mel_filterbank(
    n_mels: int = DEFAULT_N_MELS,
    n_fft: int = DEFAULT_N_FFT,
    sr: int = DEFAULT_TARGET_SR,
    fmin_hz: float = DEFAULT_FMIN_HZ,
    fmax_hz: float = DEFAULT_FMAX_HZ,
) -> np.ndarray:
    """
    Build (n_mels, n_fft // 2 + 1) triangular Mel filterbank using HTK scale and
    Slaney area normalization (2.0 / (f_right - f_left)), matching acoustic_dsp.c.
    """
    mel_min = float(hz_to_mel_htk(fmin_hz))
    mel_max = float(hz_to_mel_htk(fmax_hz))
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_points = mel_to_hz_htk(mel_points)

    n_bins = n_fft // 2 + 1
    df = float(sr) / float(n_fft)  # 31.25 Hz at 16000 / 512
    f_k = np.arange(n_bins, dtype=np.float64) * df

    mel_fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for i in range(n_mels):
        f_left = float(hz_points[i])
        f_center = float(hz_points[i + 1])
        f_right = float(hz_points[i + 2])
        enorm = 2.0 / (f_right - f_left)

        w = np.zeros(n_bins, dtype=np.float64)
        left_mask = (f_k >= f_left) & (f_k <= f_center)
        right_mask = (f_k > f_center) & (f_k <= f_right)
        if f_center > f_left:
            w[left_mask] = (f_k[left_mask] - f_left) / (f_center - f_left)
        if f_right > f_center:
            w[right_mask] = (f_right - f_k[right_mask]) / (f_right - f_center)
        mel_fb[i] = (w * enorm).astype(np.float32)

    return mel_fb


class LogMelExtractor:
    """Reusable, bit-aligned 40x201 Log-Mel extractor matching acoustic_dsp.c."""

    def __init__(
        self,
        sr: int = DEFAULT_TARGET_SR,
        window_samples: int = DEFAULT_WINDOW_SAMPLES,
        n_fft: int = DEFAULT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
        n_mels: int = DEFAULT_N_MELS,
        fmin_hz: float = DEFAULT_FMIN_HZ,
        fmax_hz: float = DEFAULT_FMAX_HZ,
        hann_symmetric: bool = True,
    ) -> None:
        self.sr = int(sr)
        self.window_samples = int(window_samples)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.fmin_hz = float(fmin_hz)
        self.fmax_hz = float(fmax_hz)
        self.hann_symmetric = bool(hann_symmetric)
        self.n_frames = 1 + self.window_samples // self.hop_length

        self.hann_win = build_hann_window(self.n_fft, sym=self.hann_symmetric)
        self.mel_fb = build_mel_filterbank(
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            sr=self.sr,
            fmin_hz=self.fmin_hz,
            fmax_hz=self.fmax_hz,
        )
        self.mel_fb_T = np.ascontiguousarray(self.mel_fb.T, dtype=np.float32)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any] | None = None) -> "LogMelExtractor":
        if cfg is None:
            cfg = load_config()
        a = cfg["audio"]
        return cls(
            sr=int(a["target_sr"]),
            window_samples=int(a["window_samples"]),
            n_fft=int(a["n_fft"]),
            hop_length=int(a["hop_length"]),
            n_mels=int(a["n_mels"]),
            fmin_hz=float(a["fmin_hz"]),
            fmax_hz=float(a["fmax_hz"]),
            hann_symmetric=bool(a.get("hann_symmetric", True)),
        )

    def preprocess_window(self, pcm: np.ndarray) -> np.ndarray:
        """DC removal -> peak normalize to 0.95 (matching acoustic_dsp_compute_log_mel)."""
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        if len(arr) != self.window_samples:
            arr = pad_or_trim_zero(arr, self.window_samples)

        mean = float(np.mean(arr, dtype=np.float64))
        centered = arr - np.float32(mean)
        max_abs = float(np.max(np.abs(centered)))
        if max_abs > 1e-6:
            scale = np.float32(0.95 / max_abs)
            return (centered * scale).astype(np.float32)
        return np.zeros(self.window_samples, dtype=np.float32)

    def extract_single(
        self,
        pcm: np.ndarray,
        mel_mean: Optional[float] = None,
        mel_std: Optional[float] = None,
        add_channel: bool = False,
    ) -> np.ndarray:
        """Compute (40, 201) or (40, 201, 1) float32 Log-Mel for one 32000-sample window."""
        y = self.preprocess_window(pcm)
        pad = self.n_fft // 2
        y_padded = np.pad(y, (pad, pad), mode="constant", constant_values=0.0)
        frames = np.lib.stride_tricks.sliding_window_view(y_padded, self.n_fft)[:: self.hop_length]
        windowed = frames * self.hann_win[None, :]
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=-1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel_power = np.matmul(power, self.mel_fb_T).T  # (n_mels, n_frames)
        log_mel = (10.0 * np.log10(np.maximum(mel_power, np.float32(1e-6)))).astype(np.float32)

        if mel_mean is not None and mel_std is not None:
            log_mel = ((log_mel - np.float32(mel_mean)) / np.float32(mel_std)).astype(np.float32)

        if add_channel:
            return log_mel[..., np.newaxis]
        return log_mel

    def extract_batch(
        self,
        waveforms: np.ndarray,
        mel_mean: Optional[float] = None,
        mel_std: Optional[float] = None,
        add_channel: bool = False,
        chunk_size: int = 512,
    ) -> np.ndarray:
        """
        Vectorized batch Log-Mel extraction on (N, window_samples) array (int16 or float32).
        Matches extract_single() to < 1e-5 float32 precision.
        """
        n = len(waveforms)
        out_shape = (
            (n, self.n_mels, self.n_frames, 1)
            if add_channel
            else (n, self.n_mels, self.n_frames)
        )
        out = np.empty(out_shape, dtype=np.float32)
        pad = self.n_fft // 2

        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            batch = np.asarray(waveforms[start:end], dtype=np.float32)
            if batch.shape[1] != self.window_samples:
                fixed = np.zeros((end - start, self.window_samples), dtype=np.float32)
                take = min(batch.shape[1], self.window_samples)
                fixed[:, :take] = batch[:, :take]
                batch = fixed

            means = np.mean(batch, axis=1, dtype=np.float64, keepdims=True).astype(np.float32)
            centered = batch - means
            max_abs = np.max(np.abs(centered), axis=1, keepdims=True)
            scales = np.where(max_abs > 1e-6, 0.95 / np.maximum(max_abs, 1e-6), 0.0).astype(np.float32)
            normed = centered * scales

            padded = np.pad(normed, ((0, 0), (pad, pad)), mode="constant", constant_values=0.0)
            frames = np.lib.stride_tricks.sliding_window_view(padded, self.n_fft, axis=1)[
                :, :: self.hop_length, :
            ]  # (B, 201, 512)
            windowed = frames * self.hann_win[None, None, :]
            spec = np.fft.rfft(windowed, n=self.n_fft, axis=-1)
            power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
            mel_power = np.matmul(power, self.mel_fb_T).transpose(0, 2, 1)  # (B, 40, 201)
            log_mel = (10.0 * np.log10(np.maximum(mel_power, np.float32(1e-6)))).astype(np.float32)

            if mel_mean is not None and mel_std is not None:
                log_mel = ((log_mel - np.float32(mel_mean)) / np.float32(mel_std)).astype(np.float32)

            if add_channel:
                out[start:end] = log_mel[..., np.newaxis]
            else:
                out[start:end] = log_mel

        return out


def normalize_zscore(
    log_mel: np.ndarray,
    mel_mean: float,
    mel_std: float,
) -> np.ndarray:
    """Apply Z-score standardization using Train-derived mel_mean and mel_std."""
    return ((log_mel - np.float32(mel_mean)) / np.float32(mel_std)).astype(np.float32)


def quantize_input_int8(
    x_norm: np.ndarray,
    input_scale: float,
    input_zero_point: int,
) -> np.ndarray:
    """Quantize Z-scored float32 Log-Mel to INT8 matching cnn3_quantize_input()."""
    q = np.rint(x_norm / np.float32(input_scale)).astype(np.int32) + int(input_zero_point)
    return np.clip(q, -128, 127).astype(np.int8)


def dequantize_output_int8(
    y_q: np.ndarray | int,
    output_scale: float,
    output_zero_point: int,
) -> np.ndarray | float:
    """Dequantize INT8 output tensor matching cnn3_dequantize_output()."""
    return (np.asarray(y_q, dtype=np.float32) - np.float32(output_zero_point)) * np.float32(output_scale)


def _read_wav_int16(path: str, window_samples: int = DEFAULT_WINDOW_SAMPLES) -> np.ndarray:
    data, _ = sf.read(path, dtype="int16", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]
    if len(data) == window_samples:
        return np.asarray(data, dtype=np.int16)
    out = np.zeros(window_samples, dtype=np.int16)
    take = min(len(data), window_samples)
    if take > 0:
        out[:take] = data[:take]
    return out


def resolve_cache_file(
    cfg: Dict[str, Any],
    filename: str,
) -> Path:
    """
    Resolve a cache file path preferring work_dir/cache when readable/writable,
    and falling back to output_dir/cache when work_dir is sandbox-restricted.
    """
    work_file = Path(cfg["paths"]["work_dir"]) / "cache" / filename
    out_file = Path(cfg["paths"]["output_dir"]) / "cache" / filename

    for candidate in (work_file, out_file):
        if candidate.exists():
            try:
                with candidate.open("rb") as f:
                    f.read(16)
                return candidate
            except (PermissionError, OSError):
                continue

    # Neither exists or is readable yet: prefer work_file if parent is writable, else out_file
    for candidate in (work_file, out_file):
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            probe = candidate.parent / ".write_probe"
            probe.write_bytes(b"1")
            probe.unlink(missing_ok=True)
            return candidate
        except (PermissionError, OSError):
            continue

    return out_file


def load_or_cache_waveforms_int16(
    manifest_df: pd.DataFrame,
    cache_path: Optional[str | Path] = None,
    window_samples: int = DEFAULT_WINDOW_SAMPLES,
    workers: int = 8,
    fallback_cache_path: Optional[str | Path] = None,
) -> np.ndarray:
    """
    Load windowed WAVs into a contiguous int16 array (or memmap cache if cache_path is readable/writable).
    Probes cache_path and optional fallback_cache_path with open(..., 'rb') to handle sandboxed D: cleanly.
    """
    expected_n = len(manifest_df)
    expected_head = list(manifest_df["window_id"].head(5)) if expected_n else []

    candidates = [Path(p) for p in (cache_path, fallback_cache_path) if p is not None]
    for cache_file in candidates:
        meta_file = cache_file.with_suffix(".meta.json")
        if cache_file.exists() and meta_file.exists():
            try:
                with cache_file.open("rb") as f:
                    f.read(16)
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if (
                    meta.get("n") == expected_n
                    and meta.get("window_samples") == window_samples
                    and meta.get("head") == expected_head
                ):
                    return np.load(cache_file, mmap_mode="r")
            except (PermissionError, OSError, Exception):
                pass

    for cache_file in candidates:
        meta_file = cache_file.with_suffix(".meta.json")
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            arr = np.lib.format.open_memmap(
                cache_file,
                mode="w+",
                dtype=np.int16,
                shape=(expected_n, window_samples),
            )
            paths = manifest_df["wav_path"].astype(str).tolist()
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for idx, wav in enumerate(
                    tqdm(
                        ex.map(lambda p: _read_wav_int16(p, window_samples=window_samples), paths),
                        total=expected_n,
                        desc=f"Cache {cache_file.stem}",
                        unit="wav",
                    )
                ):
                    arr[idx] = wav
            arr.flush()
            del arr

            meta_file.write_text(
                json.dumps(
                    {
                        "n": expected_n,
                        "window_samples": window_samples,
                        "head": expected_head,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return np.load(cache_file, mmap_mode="r")
        except (PermissionError, OSError):
            pass

    # Fallback: load directly into contiguous RAM array
    arr_ram = np.empty((expected_n, window_samples), dtype=np.int16)
    paths = manifest_df["wav_path"].astype(str).tolist()
    label = Path(cache_path).stem if cache_path is not None else "waveforms"
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, wav in enumerate(
            tqdm(
                ex.map(lambda p: _read_wav_int16(p, window_samples=window_samples), paths),
                total=expected_n,
                desc=f"Load {label}",
                unit="wav",
            )
        ):
            arr_ram[idx] = wav
    return arr_ram


def compute_and_save_train_dsp_config(
    train_waveforms: np.ndarray,
    extractor: LogMelExtractor,
    output_json_path: str | Path,
    chunk_size: int = 512,
) -> Dict[str, Any]:
    """
    Compute global scalar mel_mean and mel_std strictly across Train split windows
    and persist esp32_dsp_config.json.
    """
    n = len(train_waveforms)
    total_count = 0
    total_sum = 0.0
    total_sq_sum = 0.0

    for start in tqdm(range(0, n, chunk_size), desc="Train Log-Mel stats", unit="batch"):
        end = min(n, start + chunk_size)
        batch_mel = extractor.extract_batch(train_waveforms[start:end], chunk_size=chunk_size)
        b64 = batch_mel.astype(np.float64)
        total_count += b64.size
        total_sum += float(np.sum(b64))
        total_sq_sum += float(np.sum(b64 * b64))

    mel_mean = total_sum / float(total_count)
    mel_var = max(1e-12, (total_sq_sum / float(total_count)) - (mel_mean * mel_mean))
    mel_std = float(np.sqrt(mel_var))

    dsp_cfg = {
        "target_sr": extractor.sr,
        "window_samples": extractor.window_samples,
        "hop_samples": DEFAULT_HOP_SAMPLES,
        "n_fft": extractor.n_fft,
        "hop_length": extractor.hop_length,
        "n_mels": extractor.n_mels,
        "n_frames": extractor.n_frames,
        "fmin_hz": extractor.fmin_hz,
        "fmax_hz": extractor.fmax_hz,
        "hann_symmetric": extractor.hann_symmetric,
        "mel_scale": "htk",
        "mel_norm": "slaney_area",
        "log_formula": "10*log10(max(mel_power, 1e-6))",
        "mel_mean": float(mel_mean),
        "mel_std": float(mel_std),
        "train_windows_count": int(n),
    }

    out_path = Path(output_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dsp_cfg, indent=2), encoding="utf-8")
    return dsp_cfg


def load_dsp_config(path: str | Path | None = None) -> Dict[str, Any]:
    if path is None:
        cfg = load_config()
        path = Path(cfg["paths"]["output_dir"]) / "esp32_dsp_config.json"
    return json.loads(Path(path).read_text(encoding="utf-8"))
