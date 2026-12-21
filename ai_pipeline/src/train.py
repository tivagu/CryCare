"""Training pipeline for CryCare-DSCNN-v2 + baselines + automatic INT8/QAT export (SPEC section 4.3)."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parents[2] / "ai_output" / ".keras"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

# Required TF 2.15 + TFMOT 0.8.0 LazyLoader initialization
_ = tf.keras.Model
_ = tf.compat.v1.keras.Model
_ = tf.compat.v2.keras.Model

from tqdm import tqdm

from ai_pipeline.src.audio_io import load_config, normalize_window
from ai_pipeline.src.augment import (
    apply_gain_and_floor,
    apply_light_pitch_shift,
    apply_mic_room_eq,
    apply_spec_augment,
    apply_zero_pad_time_shift,
    augment_waveform_train,
    mix_real_noise,
)
from ai_pipeline.src.evaluate import (
    calibrate_threshold,
    compute_binary_metrics,
    evaluate_golden_stress,
)
from ai_pipeline.src.export_esp32 import export_and_verify_esp32
from ai_pipeline.src.feature_extractor import (
    LogMelExtractor,
    compute_and_save_train_dsp_config,
    load_or_cache_waveforms_int16,
    resolve_cache_file,
)
from ai_pipeline.src.model import (
    LightweightTemporalPooledBaseline,
    NaiveMajorityBaseline,
    build_crycare_dscnn_v2,
    build_pooled_mel_features,
)


AMBIENT_ESC50_CATEGORIES = {
    "wind",
    "rain",
    "sea_waves",
    "thunderstorm",
    "vacuum_cleaner",
    "washing_machine",
    "engine",
    "airplane",
    "train",
    "helicopter",
    "water_drops",
    "crackling_fire",
    "pouring_water",
    "footsteps",
    "keyboard_typing",
    "clock_tick",
    "breathing",
    "snoring",
    "brushing_teeth",
}

TONAL_ESC50_CATEGORIES = {
    "laughing",
    "siren",
    "car_horn",
    "door_wood_creaks",
    "cat",
    "hen",
    "rooster",
    "crow",
    "chirping_birds",
    "clock_alarm",
    "church_bells",
    "crying_baby",
}

WEAK_ESC50_FOCUS_CATEGORIES = {
    "crow",
    "door_wood_creaks",
    "esc50_door_wood_creaks",
    "hen",
    "rooster",
    "car_horn",
    "cat",
    "siren",
}


def build_train_noise_pool(
    train_df: pd.DataFrame,
    train_waveforms_int16: np.ndarray,
    seed: int = 42,
    max_total: int = 2500,
) -> List[np.ndarray]:
    """
    Construct broadband ambient noise pool strictly from Train background_noise +
    crycare_datasets_room_noise (ambient) + ambient ESC-50 categories (excluding
    singing/music/female_speech/tonal alarms/creaks so Cry windows are never
    corrupted into learning singing/music/creaks = Cry).
    """
    rng = np.random.default_rng(seed)
    pool_indices: List[int] = []

    bg_idx = train_df[(train_df["label"] == 0) & (train_df["source"] == "background_noise")].index.to_numpy()
    pool_indices.extend(bg_idx.tolist())

    room_idx = train_df[
        (train_df["label"] == 0)
        & (train_df["source"] == "crycare_datasets_room_noise")
        & (~train_df["category"].isin({"esc50_door_wood_creaks", "esc50_clock_alarm"}))
    ].index.to_numpy()
    if len(room_idx) > 0:
        take_room = min(max(0, (max_total - len(pool_indices)) // 2), len(room_idx))
        if take_room > 0:
            pool_indices.extend(rng.choice(room_idx, size=take_room, replace=False).tolist())

    esc_amb = train_df[
        (train_df["label"] == 0)
        & (train_df["source"] == "esc50")
        & (train_df["category"].isin(AMBIENT_ESC50_CATEGORIES))
    ].index.to_numpy()
    if len(esc_amb) > 0 and len(pool_indices) < max_total:
        take = min(max_total - len(pool_indices), len(esc_amb))
        pool_indices.extend(rng.choice(esc_amb, size=take, replace=False).tolist())

    pool: List[np.ndarray] = []
    for idx in pool_indices:
        y = train_waveforms_int16[idx].astype(np.float32) / np.float32(32768.0)
        pool.append(y)
    return pool


def build_hard_negative_overlay_pools(
    train_df: pd.DataFrame,
    train_waveforms_int16: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Collect Train-only Speech Commands clips (1s active segments) and Train-only
    vocal/music/tonal hard negatives for synthesizing continuous 2s non-cry windows.
    """
    sc_idx = train_df[(train_df["label"] == 0) & (train_df["source"] == "speech_commands")].index.to_numpy()
    sc_pool = [train_waveforms_int16[i].astype(np.float32) / np.float32(32768.0) for i in sc_idx]

    hn_mask = (train_df["label"] == 0) & (
        (train_df["source"].isin({"hard_negatives", "crycare_datasets_hard_neg"}))
        | ((train_df["source"] == "esc50") & (train_df["category"].isin(TONAL_ESC50_CATEGORIES)))
        | (
            (train_df["source"] == "crycare_datasets_room_noise")
            & (train_df["category"].isin({"esc50_door_wood_creaks", "esc50_clock_alarm"}))
        )
    )
    hn_idx = train_df[hn_mask].index.to_numpy()
    hn_pool = [train_waveforms_int16[i].astype(np.float32) / np.float32(32768.0) for i in hn_idx]
    return sc_pool, hn_pool


def prepare_mel_banks(
    train_df: pd.DataFrame,
    train_waveforms_int16: np.ndarray,
    extractor: LogMelExtractor,
    mel_mean: float,
    mel_std: float,
    cache_dir: Path,
    seed: int = 42,
    workers: int = 12,
    n_aug_banks: int = 2,
) -> List[np.ndarray]:
    """
    Precompute clean + n_aug_banks waveform-augmented (40, 201) float16 Z-scored Log-Mel banks
    on disk (memmap) so CPU TF 2.15 epochs run in ~15s while preserving full augment.py diversity
    and per-epoch on-the-fly SpecAugment.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    n = len(train_df)
    shape = (n, extractor.n_mels, extractor.n_frames)
    banks: List[np.ndarray] = []

    clean_path = cache_dir / "train_mel_clean_f16.npy"
    clean_meta = clean_path.with_suffix(".meta.json")
    if clean_path.exists() and clean_meta.exists():
        try:
            meta = json.loads(clean_meta.read_text(encoding="utf-8"))
            if meta.get("n") == n and abs(meta.get("mel_mean", 0.0) - mel_mean) < 1e-4:
                banks.append(np.load(clean_path, mmap_mode="r"))
        except Exception:
            pass

    if not banks:
        arr = np.lib.format.open_memmap(clean_path, mode="w+", dtype=np.float16, shape=shape)
        for start in tqdm(range(0, n, 512), desc="Extract clean train Mel", unit="batch"):
            end = min(n, start + 512)
            xm = extractor.extract_batch(
                train_waveforms_int16[start:end],
                mel_mean=mel_mean,
                mel_std=mel_std,
                add_channel=False,
                chunk_size=512,
            )
            arr[start:end] = xm.astype(np.float16)
        arr.flush()
        del arr
        clean_meta.write_text(
            json.dumps({"n": n, "mel_mean": mel_mean, "mel_std": mel_std}), encoding="utf-8"
        )
        banks.append(np.load(clean_path, mmap_mode="r"))

    noise_pool = build_train_noise_pool(train_df, train_waveforms_int16, seed=seed)
    sc_pool, hn_overlay_pool = build_hard_negative_overlay_pools(train_df, train_waveforms_int16)
    labels = train_df["label"].to_numpy(dtype=np.int32)
    sources = train_df["source"].astype(str).tolist()
    dbfs_vals = train_df["dbfs"].to_numpy(dtype=np.float32)
    bank_version = "v3_crycare_v2"

    for b_idx in range(1, n_aug_banks + 1):
        aug_path = cache_dir / f"train_mel_aug{b_idx}_f16.npy"
        aug_meta = aug_path.with_suffix(".meta.json")
        if aug_path.exists() and aug_meta.exists():
            try:
                meta = json.loads(aug_meta.read_text(encoding="utf-8"))
                if (
                    meta.get("n") == n
                    and meta.get("version") == bank_version
                    and abs(meta.get("mel_mean", 0.0) - mel_mean) < 1e-4
                ):
                    banks.append(np.load(aug_path, mmap_mode="r"))
                    continue
            except Exception:
                pass

        arr = np.lib.format.open_memmap(aug_path, mode="w+", dtype=np.float16, shape=shape)
        rng = np.random.default_rng(seed + b_idx * 1009)
        chunk_sz = 256

        def _aug_one(args: Tuple[int, int]) -> np.ndarray:
            idx, item_seed = args
            local_rng = np.random.default_rng(item_seed)
            y = train_waveforms_int16[idx].astype(np.float32) / np.float32(32768.0)
            lbl = int(labels[idx])

            if lbl == 1:
                # Mix room/ambient background noise into Cry (covering far-field -46 dBFS cries too)
                use_pool = noise_pool if dbfs_vals[idx] >= -46.0 else None
                if use_pool and local_rng.random() < 0.65:
                    noise = use_pool[int(local_rng.integers(0, len(use_pool)))]
                    y_rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64)) + 1e-9))
                    n_rms = float(np.sqrt(np.mean(np.square(noise, dtype=np.float64)) + 1e-9))
                    if n_rms > 1e-6 and y_rms > 1e-6:
                        snr_db = float(local_rng.uniform(6.0, 24.0))
                        y = (y + noise * ((y_rms / (10.0 ** (snr_db / 20.0))) / n_rms)).astype(np.float32)
                out = apply_gain_and_floor(y, rng=local_rng, p=0.60)
                out = apply_mic_room_eq(out, rng=local_rng, sr=extractor.sr, p=0.50)
                out = apply_zero_pad_time_shift(out, rng=local_rng, max_shift_samples=4000, p=0.50)
                out = apply_light_pitch_shift(out, rng=local_rng, sr=extractor.sr, max_semitones=1.5, p=0.25)
                y_norm, _, _ = normalize_window(out, window_samples=len(y))
                return y_norm

            # Non-Cry (lbl == 0): eliminate 1s-silence shortcut by synthesizing continuous 2s speech & music/vocal mixtures
            out = y.copy()
            if sources[idx] == "speech_commands" and sc_pool and local_rng.random() < 0.70:
                w2 = sc_pool[int(local_rng.integers(0, len(sc_pool)))]
                # Splice first 1s of y and first 1s of w2 into a continuous 2s speech stream
                spliced = np.empty_like(out)
                spliced[:16000] = out[:16000]
                spliced[16000:] = w2[:16000]
                out = spliced

            if hn_overlay_pool and local_rng.random() < 0.45:
                ov = hn_overlay_pool[int(local_rng.integers(0, len(hn_overlay_pool)))]
                y_rms = float(np.sqrt(np.mean(np.square(out, dtype=np.float64)) + 1e-9))
                o_rms = float(np.sqrt(np.mean(np.square(ov, dtype=np.float64)) + 1e-9))
                if o_rms > 1e-6 and y_rms > 1e-6:
                    snr_db = float(local_rng.uniform(-3.0, 12.0))
                    out = (out + ov * ((y_rms / (10.0 ** (snr_db / 20.0))) / o_rms)).astype(np.float32)

            return augment_waveform_train(
                y=out,
                label=0,
                rng=local_rng,
                noise_pool=noise_pool,
                sr=extractor.sr,
            )

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for start in tqdm(
                range(0, n, chunk_sz),
                desc=f"Build train aug{b_idx} Mel",
                unit="batch",
            ):
                end = min(n, start + chunk_sz)
                seeds = rng.integers(0, 2**31 - 1, size=end - start, dtype=np.int64)
                tasks = [(i, int(s)) for i, s in zip(range(start, end), seeds)]
                wavs_aug = np.stack(list(ex.map(_aug_one, tasks)), axis=0)
                xm = extractor.extract_batch(
                    wavs_aug,
                    mel_mean=mel_mean,
                    mel_std=mel_std,
                    add_channel=False,
                    chunk_size=chunk_sz,
                )
                arr[start:end] = xm.astype(np.float16)

        arr.flush()
        del arr
        aug_meta.write_text(
            json.dumps(
                {"n": n, "version": bank_version, "mel_mean": mel_mean, "mel_std": mel_std},
            ),
            encoding="utf-8",
        )
        banks.append(np.load(aug_path, mmap_mode="r"))

    return banks


class CachedAugmentedMelSequence(tf.keras.utils.Sequence):
    """
    Fast CPU training Sequence sampling from precomputed clean + waveform-augmented
    Log-Mel banks and applying fresh per-epoch SpecAugment + hard-negative oversampling.
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        mel_banks: Sequence[np.ndarray],
        batch_size: int = 64,
        seed: int = 42,
        oversample_hard_neg: bool = True,
    ) -> None:
        self.train_df = train_df.reset_index(drop=True)
        self.mel_banks = mel_banks
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)
        self.labels = self.train_df["label"].to_numpy(dtype=np.float32)

        base_indices = np.arange(len(self.train_df), dtype=np.int64)
        if oversample_hard_neg:
            hn_idx = self.train_df[self.train_df["source"] == "hard_negatives"].index.to_numpy()
            cc_hn_idx = self.train_df[self.train_df["source"] == "crycare_datasets_hard_neg"].index.to_numpy()
            cc_rn_idx = self.train_df[self.train_df["source"] == "crycare_datasets_room_noise"].index.to_numpy()
            bg_idx = self.train_df[self.train_df["source"] == "background_noise"].index.to_numpy()
            esc_idx = self.train_df[self.train_df["source"] == "esc50"].index.to_numpy()
            tonal_esc_idx = self.train_df[
                (self.train_df["source"] == "esc50")
                & (self.train_df["category"].isin(TONAL_ESC50_CATEGORIES))
            ].index.to_numpy()
            weak_focus_idx = self.train_df[
                (self.train_df["label"] == 0)
                & (self.train_df["category"].isin(WEAK_ESC50_FOCUS_CATEGORIES))
            ].index.to_numpy()
            sample01_idx = self.train_df[self.train_df["source"] == "01_audio_cry_sample"].index.to_numpy()
            donate_idx = self.train_df[self.train_df["source"] == "02_donateacry_corpus"].index.to_numpy()
            babycry03_idx = self.train_df[self.train_df["source"] == "03_Baby Cry Dataset"].index.to_numpy()
            audio05_idx = self.train_df[self.train_df["source"] == "05_audio"].index.to_numpy()
            sc_idx = self.train_df[self.train_df["source"] == "speech_commands"].index.to_numpy()

            extras = [base_indices]
            if len(sample01_idx) > 0:
                extras.extend([sample01_idx] * 8)
            if len(donate_idx) > 0:
                extras.extend([donate_idx] * 2)
            if len(babycry03_idx) > 0:
                extras.extend([babycry03_idx] * 4)
            if len(audio05_idx) > 0:
                extras.extend([audio05_idx] * 2)
            if len(hn_idx) > 0:
                extras.extend([hn_idx] * 16)
            if len(cc_hn_idx) > 0:
                extras.extend([cc_hn_idx] * 2)
            if len(cc_rn_idx) > 0:
                extras.extend([cc_rn_idx] * 2)
            if len(bg_idx) > 0:
                extras.extend([bg_idx] * 4)
            if len(esc_idx) > 0:
                extras.extend([esc_idx] * 2)
            if len(tonal_esc_idx) > 0:
                extras.extend([tonal_esc_idx] * 6)
            if len(weak_focus_idx) > 0:
                extras.extend([weak_focus_idx] * 8)
            if len(sc_idx) > 0:
                extras.append(sc_idx[: len(sc_idx) // 2])
            self.epoch_indices = np.concatenate(extras)
        else:
            self.epoch_indices = base_indices

        self.rng.shuffle(self.epoch_indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.epoch_indices) / float(self.batch_size)))

    def on_epoch_end(self) -> None:
        self.rng.shuffle(self.epoch_indices)

    def __getitem__(self, batch_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        start = batch_idx * self.batch_size
        end = min(len(self.epoch_indices), start + self.batch_size)
        b_idx = self.epoch_indices[start:end]
        n = len(b_idx)

        # Sample mostly from augmented banks (80%) and clean bank (20%)
        n_banks = len(self.mel_banks)
        if n_banks > 1:
            probs = [0.20] + [0.80 / (n_banks - 1)] * (n_banks - 1)
            bank_choices = self.rng.choice(n_banks, size=n, p=probs)
        else:
            bank_choices = np.zeros(n, dtype=np.int64)

        x_mel = np.empty((n, self.mel_banks[0].shape[1], self.mel_banks[0].shape[2], 1), dtype=np.float32)
        for i in range(n):
            mel = self.mel_banks[int(bank_choices[i])][b_idx[i]].astype(np.float32)
            mel = apply_spec_augment(
                mel,
                rng=self.rng,
                p=0.60,
                max_freq_masks=2,
                max_freq_width=6,
                max_time_masks=2,
                max_time_width=20,
                fill_value=0.0,
            )
            x_mel[i, ..., 0] = mel

        y_batch = self.labels[b_idx]
        return x_mel, y_batch

    def close(self) -> None:
        pass


def build_pitch_shifted_bank(
    train_waveforms_int16: np.ndarray,
    cache_path: Optional[Path] = None,
    fraction: float = 0.25,
    sr: int = 16000,
    seed: int = 42,
    workers: int = 8,
) -> Dict[int, np.ndarray]:
    """
    Precompute light pitch-shifted (+/-1.5 semitones) float32 waveforms once before training
    so CPU epochs run fast while retaining full pitch-shift augmentation coverage.
    """
    n = len(train_waveforms_int16)
    k = max(1, int(round(n * fraction)))
    rng = np.random.default_rng(seed + 777)
    chosen_idx = np.sort(rng.choice(n, size=k, replace=False))

    if cache_path is not None and cache_path.exists():
        try:
            data = np.load(cache_path)
            if len(data["indices"]) == k and np.array_equal(data["indices"], chosen_idx):
                wavs_f32 = data["wavs"].astype(np.float32) / np.float32(32768.0)
                return {int(i): wavs_f32[j] for j, i in enumerate(chosen_idx)}
        except Exception:
            pass

    def _shift_one(args: Tuple[int, int]) -> np.ndarray:
        idx, s = args
        local_rng = np.random.default_rng(s)
        y = train_waveforms_int16[idx].astype(np.float32) / np.float32(32768.0)
        return apply_light_pitch_shift(y, rng=local_rng, sr=sr, max_semitones=1.5, p=1.0)

    seeds = rng.integers(0, 2**31 - 1, size=k, dtype=np.int64)
    tasks = [(int(idx), int(s)) for idx, s in zip(chosen_idx, seeds)]
    shifted = np.empty((k, train_waveforms_int16.shape[1]), dtype=np.int16)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for j, y_sh in enumerate(tqdm(ex.map(_shift_one, tasks), total=k, desc="Pitch bank", unit="wav")):
            shifted[j] = np.clip(np.round(y_sh * 32768.0), -32768, 32767).astype(np.int16)

    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, indices=chosen_idx, wavs=shifted)
        except PermissionError:
            pass

    wavs_f32 = shifted.astype(np.float32) / np.float32(32768.0)
    return {int(i): wavs_f32[j] for j, i in enumerate(chosen_idx)}


class CryCareTrainSequence(tf.keras.utils.Sequence):
    """
    Thread-parallel on-the-fly waveform + SpecAugment batch generator for Train split.
    Applies real-noise mixing, gain, mic/room EQ, zero-pad shift, pitch shift,
    vectorized 40x201 Log-Mel, and SpecAugment.
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        train_waveforms_int16: np.ndarray,
        extractor: LogMelExtractor,
        mel_mean: float,
        mel_std: float,
        batch_size: int = 64,
        seed: int = 42,
        aug_workers: int = 8,
        oversample_hard_neg: bool = True,
        pitch_bank: Optional[Dict[int, np.ndarray]] = None,
    ) -> None:
        self.train_df = train_df.reset_index(drop=True)
        self.waveforms = train_waveforms_int16
        self.extractor = extractor
        self.mel_mean = float(mel_mean)
        self.mel_std = float(mel_std)
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)
        self.labels = self.train_df["label"].to_numpy(dtype=np.float32)
        self.noise_pool = build_train_noise_pool(self.train_df, self.waveforms, seed=seed)
        self.pitch_bank = pitch_bank
        self.executor = ThreadPoolExecutor(max_workers=aug_workers)

        base_indices = np.arange(len(self.train_df), dtype=np.int64)
        if oversample_hard_neg:
            # Oversample rare train hard negatives, tonal ESC-50 weak slices, and far-field Cry samples
            hn_idx = self.train_df[self.train_df["source"] == "hard_negatives"].index.to_numpy()
            cc_hn_idx = self.train_df[self.train_df["source"] == "crycare_datasets_hard_neg"].index.to_numpy()
            cc_rn_idx = self.train_df[self.train_df["source"] == "crycare_datasets_room_noise"].index.to_numpy()
            bg_idx = self.train_df[self.train_df["source"] == "background_noise"].index.to_numpy()
            esc_idx = self.train_df[self.train_df["source"] == "esc50"].index.to_numpy()
            tonal_esc_idx = self.train_df[
                (self.train_df["source"] == "esc50")
                & (self.train_df["category"].isin(TONAL_ESC50_CATEGORIES))
            ].index.to_numpy()
            weak_focus_idx = self.train_df[
                (self.train_df["label"] == 0)
                & (self.train_df["category"].isin(WEAK_ESC50_FOCUS_CATEGORIES))
            ].index.to_numpy()
            sample01_idx = self.train_df[self.train_df["source"] == "01_audio_cry_sample"].index.to_numpy()
            donate_idx = self.train_df[self.train_df["source"] == "02_donateacry_corpus"].index.to_numpy()
            babycry03_idx = self.train_df[self.train_df["source"] == "03_Baby Cry Dataset"].index.to_numpy()
            audio05_idx = self.train_df[self.train_df["source"] == "05_audio"].index.to_numpy()
            extras = [base_indices]
            if len(sample01_idx) > 0:
                extras.extend([sample01_idx] * 6)
            if len(donate_idx) > 0:
                extras.extend([donate_idx] * 2)
            if len(babycry03_idx) > 0:
                extras.extend([babycry03_idx] * 4)
            if len(audio05_idx) > 0:
                extras.extend([audio05_idx] * 2)
            if len(hn_idx) > 0:
                extras.extend([hn_idx] * 10)
            if len(cc_hn_idx) > 0:
                extras.extend([cc_hn_idx] * 2)
            if len(cc_rn_idx) > 0:
                extras.extend([cc_rn_idx] * 2)
            if len(bg_idx) > 0:
                extras.extend([bg_idx] * 3)
            if len(esc_idx) > 0:
                extras.append(esc_idx[: len(esc_idx) // 2])
            if len(tonal_esc_idx) > 0:
                extras.extend([tonal_esc_idx] * 4)
            if len(weak_focus_idx) > 0:
                extras.extend([weak_focus_idx] * 6)
            self.epoch_indices = np.concatenate(extras)
        else:
            self.epoch_indices = base_indices

        self.rng.shuffle(self.epoch_indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.epoch_indices) / float(self.batch_size)))

    def on_epoch_end(self) -> None:
        self.rng.shuffle(self.epoch_indices)

    def _aug_one(self, args: Tuple[int, int]) -> np.ndarray:
        idx, item_seed = args
        local_rng = np.random.default_rng(item_seed)
        if self.pitch_bank is not None and idx in self.pitch_bank and local_rng.random() < 0.85:
            out = self.pitch_bank[idx].copy()
        else:
            out = self.waveforms[idx].astype(np.float32) / np.float32(32768.0)

        lbl = int(self.labels[idx])
        if self.noise_pool:
            out = mix_real_noise(out, noise_pool=self.noise_pool, label=lbl, rng=local_rng)
        out = apply_gain_and_floor(out, rng=local_rng, p=0.50)
        out = apply_mic_room_eq(out, rng=local_rng, sr=self.extractor.sr, p=0.40)
        out = apply_zero_pad_time_shift(out, rng=local_rng, max_shift_samples=4000, p=0.50)
        if self.pitch_bank is None:
            out = apply_light_pitch_shift(out, rng=local_rng, sr=self.extractor.sr, max_semitones=1.5, p=0.25)
        y_norm, _, _ = normalize_window(out, window_samples=len(out))
        return y_norm

    def __getitem__(self, batch_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        start = batch_idx * self.batch_size
        end = min(len(self.epoch_indices), start + self.batch_size)
        b_idx = self.epoch_indices[start:end]
        n = len(b_idx)

        seeds = self.rng.integers(0, 2**31 - 1, size=n, dtype=np.int64)
        tasks = [(int(idx), int(s)) for idx, s in zip(b_idx, seeds)]
        aug_wavs = np.stack(list(self.executor.map(self._aug_one, tasks)), axis=0)

        x_mel = self.extractor.extract_batch(
            aug_wavs,
            mel_mean=self.mel_mean,
            mel_std=self.mel_std,
            add_channel=True,
            chunk_size=n,
        )

        for i in range(n):
            spec_rng = np.random.default_rng(int(seeds[i]) ^ 0x9E3779B9)
            x_mel[i] = apply_spec_augment(
                x_mel[i],
                rng=spec_rng,
                p=0.60,
                max_freq_masks=2,
                max_freq_width=6,
                max_time_masks=2,
                max_time_width=20,
                fill_value=0.0,
            )

        y_batch = self.labels[b_idx]
        return x_mel, y_batch

    def close(self) -> None:
        self.executor.shutdown(wait=False)


def evaluate_baselines(
    manifests: Dict[str, pd.DataFrame],
    waveforms: Dict[str, np.ndarray],
    extractor: LogMelExtractor,
    mel_mean: float,
    mel_std: float,
    output_dir: Path,
    train_clean_mel: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Train and evaluate NaiveMajority and LightweightTemporalPooled baselines on identical splits."""
    print("[train] Fitting and evaluating baselines on identical splits...")
    y_train = manifests["train"]["label"].to_numpy(dtype=np.int32)
    y_valid = manifests["valid"]["label"].to_numpy(dtype=np.int32)
    y_test = manifests["test"]["label"].to_numpy(dtype=np.int32)
    y_hn = manifests["hard_neg_test"]["label"].to_numpy(dtype=np.int32)

    # Extract pooled features for train in chunks to stay memory-efficient
    n_train = len(waveforms["train"])
    train_pooled_parts = []
    for start in range(0, n_train, 512):
        end = min(n_train, start + 512)
        if train_clean_mel is not None:
            xm = train_clean_mel[start:end].astype(np.float32)
        else:
            xm = extractor.extract_batch(
                waveforms["train"][start:end], mel_mean=mel_mean, mel_std=mel_std, add_channel=False, chunk_size=512
            )
        train_pooled_parts.append(build_pooled_mel_features(xm))
    X_train_pooled = np.concatenate(train_pooled_parts, axis=0)

    X_val_mel = extractor.extract_batch(waveforms["valid"], mel_mean=mel_mean, mel_std=mel_std, add_channel=False)
    X_test_mel = extractor.extract_batch(waveforms["test"], mel_mean=mel_mean, mel_std=mel_std, add_channel=False)
    X_hn_mel = extractor.extract_batch(waveforms["hard_neg_test"], mel_mean=mel_mean, mel_std=mel_std, add_channel=False)
    X_gold_mel = extractor.extract_batch(waveforms["golden_stress"], mel_mean=mel_mean, mel_std=mel_std, add_channel=False)

    # 1. Naive Majority Baseline
    naive = NaiveMajorityBaseline().fit(y_train)
    p_naive_test = naive.predict_proba(len(y_test))
    naive_metrics = {
        "valid": compute_binary_metrics(y_valid, naive.predict_proba(len(y_valid)), threshold=0.5),
        "test": compute_binary_metrics(y_test, p_naive_test, threshold=0.5),
    }

    # 2. Lightweight Temporal-Pooled Logistic Regression Baseline
    lr_base = LightweightTemporalPooledBaseline(c=1.0, max_iter=1000, random_state=42)
    X_tr_scaled = lr_base.scaler.fit_transform(X_train_pooled)
    lr_base.clf.fit(X_tr_scaled, y_train)

    p_lr_valid = lr_base.predict_proba(X_val_mel)
    p_lr_test = lr_base.predict_proba(X_test_mel)
    p_lr_hn = lr_base.predict_proba(X_hn_mel)
    p_lr_gold = lr_base.predict_proba(X_gold_mel)

    lr_calib = calibrate_threshold(manifests["valid"], p_lr_valid)
    lr_t = float(lr_calib["selected_threshold"])
    lr_golden = evaluate_golden_stress(
        manifests["golden_stress"], p_lr_gold, waveforms["golden_stress"], threshold=lr_t, required_consec_hits=3
    )

    lr_metrics = {
        "calibrated_threshold": lr_t,
        "valid": compute_binary_metrics(y_valid, p_lr_valid, lr_t),
        "test": compute_binary_metrics(y_test, p_lr_test, lr_t),
        "hard_neg_test": {
            "n": int(len(y_hn)),
            "fp": int(np.sum(p_lr_hn >= lr_t)),
            "fpr": round(float(np.mean(p_lr_hn >= lr_t)), 6),
        },
        "golden_stress_3win": {k: v for k, v in lr_golden.items() if k != "per_file"},
    }

    report = {
        "naive_majority": naive_metrics,
        "lightweight_temporal_pooled_logreg": lr_metrics,
    }
    (output_dir / "baseline_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[train] Baseline Pooled-LogReg (t={lr_t:.2f}): Test Recall={lr_metrics['test']['recall']:.4f}, "
        f"PR-AUC={lr_metrics['test']['pr_auc']:.4f}, HN-FPR={lr_metrics['hard_neg_test']['fpr']:.4f}, "
        f"Golden model-only alerts={lr_metrics['golden_stress_3win']['model_only_3win_alerts']}"
    )
    return report


def save_training_history_plot(history: Dict[str, List[float]], plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.get("loss", []), label="Train Loss")
    axes[0].plot(history.get("val_loss", []), label="Val Loss")
    axes[0].set_title("Focal Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.get("pr_auc", []), label="Train PR-AUC")
    axes[1].plot(history.get("val_pr_auc", []), label="Val PR-AUC")
    axes[1].plot(history.get("val_recall", []), label="Val Recall")
    axes[1].set_title("Validation PR-AUC & Recall")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(plots_dir / "dscnn_training_history.png", dpi=150)
    plt.close(fig)


def run_training(
    config_path: Optional[str] = None,
    epochs: int = 28,
    batch_size: int = 64,
    aug_workers: int = 8,
    skip_export: bool = False,
) -> Dict[str, Any]:
    t_start = time.time()
    cfg = load_config(config_path)
    seed = int(cfg["prep"]["random_seed"])
    tf.keras.utils.set_random_seed(seed)

    output_dir = Path(cfg["paths"]["output_dir"])
    manifest_dir = output_dir / "manifests"
    out_cache_dir = output_dir / "cache"
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    extractor = LogMelExtractor.from_config(cfg)

    manifests = {
        sp: pd.read_csv(manifest_dir / f"{sp}.csv")
        for sp in ("train", "valid", "test", "hard_neg_test", "golden_stress")
    }
    waveforms = {
        sp: load_or_cache_waveforms_int16(
            manifests[sp],
            resolve_cache_file(cfg, f"{sp}_wav_int16.npy"),
            workers=aug_workers,
            fallback_cache_path=out_cache_dir / f"{sp}_wav_int16.npy",
        )
        for sp in ("train", "valid", "test", "hard_neg_test", "golden_stress")
    }

    dsp_json_path = output_dir / "esp32_dsp_config.json"
    if dsp_json_path.exists():
        dsp_cfg = json.loads(dsp_json_path.read_text(encoding="utf-8"))
        if int(dsp_cfg.get("train_windows_count", -1)) != len(manifests["train"]):
            dsp_cfg = compute_and_save_train_dsp_config(waveforms["train"], extractor, dsp_json_path)
    else:
        dsp_cfg = compute_and_save_train_dsp_config(waveforms["train"], extractor, dsp_json_path)

    mel_mean = float(dsp_cfg["mel_mean"])
    mel_std = float(dsp_cfg["mel_std"])
    print(f"[train] Train Z-score stats: mel_mean={mel_mean:.6f}, mel_std={mel_std:.6f}")

    # Precompute clean + 3 waveform-augmented Log-Mel banks for fast CPU training
    mel_banks = prepare_mel_banks(
        train_df=manifests["train"],
        train_waveforms_int16=waveforms["train"],
        extractor=extractor,
        mel_mean=mel_mean,
        mel_std=mel_std,
        cache_dir=out_cache_dir,
        seed=seed,
        workers=aug_workers,
        n_aug_banks=3,
    )

    # Evaluate baselines on identical splits
    baseline_report = evaluate_baselines(
        manifests=manifests,
        waveforms=waveforms,
        extractor=extractor,
        mel_mean=mel_mean,
        mel_std=mel_std,
        output_dir=output_dir,
        train_clean_mel=mel_banks[0],
    )

    # Precompute Validation Log-Mel tensor for fast callback validation
    x_valid_mel = extractor.extract_batch(
        waveforms["valid"], mel_mean=mel_mean, mel_std=mel_std, add_channel=True, chunk_size=256
    )
    y_valid = manifests["valid"]["label"].to_numpy(dtype=np.float32)

    def seq_builder() -> CachedAugmentedMelSequence:
        return CachedAugmentedMelSequence(
            train_df=manifests["train"],
            mel_banks=mel_banks,
            batch_size=batch_size,
            seed=seed,
            oversample_hard_neg=True,
        )

    train_seq = seq_builder()
    model = build_crycare_dscnn_v2(input_shape=(extractor.n_mels, extractor.n_frames, 1), l2_weight=1e-4)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.BinaryFocalCrossentropy(
            apply_class_balancing=True,
            alpha=0.25,
            gamma=2.0,
            label_smoothing=0.03,
        ),
        metrics=[
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
            tf.keras.metrics.AUC(curve="ROC", name="roc_auc"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.Precision(name="precision"),
        ],
    )

    best_ckpt = ckpt_dir / "crycare_dscnn_v2_best.keras"
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_pr_auc",
            mode="max",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_pr_auc",
            mode="max",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_ckpt),
            monitor="val_pr_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print(f"[train] Starting CryCare-DSCNN-v2 training (params={model.count_params()}, epochs={epochs})...")
    hist_obj = model.fit(
        train_seq,
        validation_data=(x_valid_mel, y_valid),
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    train_seq.close()

    history = {k: [float(v) for v in vals] for k, vals in hist_obj.history.items()}
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_training_history_plot(history, output_dir / "plots")

    if best_ckpt.exists():
        model = tf.keras.models.load_model(best_ckpt)

    print(f"[train] Training finished in {time.time() - t_start:.1f}s")

    if skip_export:
        return {"history": history, "baselines": baseline_report}

    report = export_and_verify_esp32(
        keras_model=model,
        cfg=cfg,
        dsp_cfg=dsp_cfg,
        manifests=manifests,
        waveforms=waveforms,
        extractor=extractor,
        train_seq_builder=seq_builder,
        baseline_report=baseline_report,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CryCare-DSCNN-v2 and export Full-INT8 ESP32 artifacts.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--aug-workers", type=int, default=8)
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args()

    report = run_training(
        config_path=args.config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        aug_workers=args.aug_workers,
        skip_export=args.skip_export,
    )
    if "int8_metrics" in report:
        print("=== FINAL INT8 SUMMARY ===")
        print(
            json.dumps(
                {
                    "tflite_size_bytes": report["tflite_size_bytes"],
                    "required_tflm_ops": report["required_tflm_ops"],
                    "calibrated_threshold": report["calibrated_threshold"],
                    "qat_triggered": report["qat_triggered"],
                    "int8_test": report["int8_metrics"]["test"],
                    "int8_hard_neg": report["int8_metrics"]["hard_neg_test"],
                    "int8_golden_3win": {
                        k: v for k, v in report["int8_metrics"]["golden_stress_3win"].items() if k != "per_file"
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
