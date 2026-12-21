"""Leakage-free dataset preparation, MD5 deduplication, window caching, and StratifiedGroupSplit."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from ai_pipeline.src.audio_io import (
    compute_md5,
    load_audio_mono_16k,
    load_config,
    normalize_window,
    save_wav_16k_pcm16,
    slice_windows,
)
from ai_pipeline.tools.audit_datasets import AudioRecord, scan_external_datasets, scan_raw_datasets

SAFE_WIN_RE = re.compile(r"[^A-Za-z0-9_.-]+")

MANIFEST_COLUMNS = [
    "window_id",
    "wav_path",
    "label",
    "parent_id",
    "source",
    "category",
    "duration_s",
    "dbfs",
]

HARD_NEG_SOURCES = {
    "esc50",
    "musan_music",
    "musan_speech",
    "hard_negatives",
    "crycare_datasets_hard_neg",
    "crycare_datasets_room_noise",
}

TRACKED_ESC50_WEAK_CATEGORIES = {
    "crow",
    "door_wood_creaks",
    "hen",
    "rooster",
    "car_horn",
    "cat",
    "siren",
}

PROTECTED_CRY_SOURCES = {
    "01_audio_cry_sample",
    "04_Infants Cry Sound",
    "crycare_datasets_cry",
}

PROTECTED_NONCRY_SOURCES = {
    "hard_negatives",
    "background_noise",
    "esc50",
    "crycare_datasets_hard_neg",
    "crycare_datasets_room_noise",
}

SOURCE_PRIORITY = {
    "05_audio": 100,
    "02_donateacry_corpus": 95,
    "04_Infants Cry Sound": 90,
    "03_Baby Cry Dataset": 85,
    "01_audio_cry_sample": 80,
    "crycare_datasets_cry": 78,
    "Butembo-baby-cry-dataset": 75,
    "positive": 50,
    "noise_high_db": 100,
    "esc50": 95,
    "musan_music": 95,
    "musan_speech": 95,
    "hard_negatives": 95,
    "crycare_datasets_hard_neg": 92,
    "crycare_datasets_room_noise": 90,
    "background_noise": 90,
    "speech_commands": 85,
}


def _safe_name(s: str) -> str:
    return SAFE_WIN_RE.sub("_", s).strip("_")[:120]


def _deduplicate_by_md5(records: List[AudioRecord], workers: int = 8) -> Tuple[List[AudioRecord], Dict[str, int]]:
    """Hash all candidate files, drop cross-class MD5 collisions, and keep highest-priority canonical record."""
    if not records:
        return [], {"input": 0, "kept": 0, "dropped_dup": 0, "dropped_cross_class": 0}

    def _hash_one(r: AudioRecord) -> AudioRecord:
        r.md5 = compute_md5(r.path)
        return r

    with ThreadPoolExecutor(max_workers=workers) as ex:
        hashed = list(tqdm(ex.map(_hash_one, records), total=len(records), desc="MD5 dedup", unit="file"))

    by_md5: Dict[str, List[AudioRecord]] = defaultdict(list)
    for r in hashed:
        by_md5[r.md5 or r.path].append(r)

    kept: List[AudioRecord] = []
    dropped_dup = 0
    dropped_cross_class = 0
    for _, grp in sorted(by_md5.items(), key=lambda kv: kv[0]):
        labels = {r.label for r in grp}
        if len(labels) > 1:
            dropped_cross_class += len(grp)
            continue
        grp_sorted = sorted(
            grp,
            key=lambda r: (
                -int(r.has_verified_parent_id),
                int(r.is_preaug),
                -SOURCE_PRIORITY.get(r.source, 0),
                r.rel_path,
            ),
        )
        kept.append(grp_sorted[0])
        dropped_dup += len(grp_sorted) - 1

    stats = {
        "input": len(records),
        "kept": len(kept),
        "dropped_dup": dropped_dup,
        "dropped_cross_class": dropped_cross_class,
    }
    return kept, stats


def _assign_splits(
    records: List[AudioRecord],
    seed: int,
    restrict_unmapped_positive_to_train: bool,
) -> Dict[str, List[AudioRecord]]:
    """
    Assign records into train / valid / test / golden_stress with ZERO parent_id leakage.
    - golden_stress: noise_high_db (strictly held out)
    - unmapped positives (EnesBabyCries/xunfei) -> train only if restrict_unmapped_positive_to_train
    - pre-augmented Butembo files -> ONLY kept if their parent_id landed in train
    - verified parent_id groups -> 70/15/15 StratifiedGroupKFold (20 folds: 14 train, 3 valid, 3 test)
    """
    golden: List[AudioRecord] = []
    unmapped_train: List[AudioRecord] = []
    preaug_records: List[AudioRecord] = []
    split_pool: List[AudioRecord] = []

    for r in records:
        if r.split_override == "golden_stress":
            # Keep golden_stress aligned with the canonical tiktok_1..11 benchmark;
            # any extra noise_high_db files remain strictly excluded from train/valid/test.
            if re.match(r"^golden::tiktok_\d+$", r.parent_id):
                golden.append(r)
        elif restrict_unmapped_positive_to_train and r.label == 1 and not r.has_verified_parent_id:
            unmapped_train.append(r)
        elif r.is_preaug:
            preaug_records.append(r)
        else:
            split_pool.append(r)

    # Group split_pool by parent_id; make sure any parent_id that only exists in preaug goes to train
    pool_parent_ids = {r.parent_id for r in split_pool}

    # Build group-level strata for StratifiedGroupKFold
    # Stratify tracked ESC-50 weak categories explicitly so each gets Train/Valid/Test coverage.
    # Merge strata with fewer than 20 unique parent_ids into label-only stratum to avoid tiny-fold skew
    def _raw_stratum_for(rec: AudioRecord) -> str:
        if rec.source == "esc50" and rec.category in TRACKED_ESC50_WEAK_CATEGORIES:
            return f"{rec.label}::esc50::{rec.category}"
        return f"{rec.label}::{rec.source}"

    stratum_parents: Dict[str, set] = defaultdict(set)
    for r in split_pool:
        stratum_parents[_raw_stratum_for(r)].add(r.parent_id)

    X_dummy = np.zeros(len(split_pool), dtype=np.int8)
    y_strata: List[str] = []
    groups: List[str] = []
    for r in split_pool:
        raw_stratum = _raw_stratum_for(r)
        if len(stratum_parents[raw_stratum]) >= 20:
            y_strata.append(raw_stratum)
        else:
            y_strata.append(f"{r.label}::small_pool")
        groups.append(r.parent_id)

    parent_to_split: Dict[str, str] = {}
    if split_pool:
        sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
        for fold_idx, (_, val_idx) in enumerate(sgkf.split(X_dummy, y_strata, groups)):
            if fold_idx < 14:
                split_name = "train"
            elif fold_idx < 17:
                split_name = "valid"
            else:
                split_name = "test"
            for i in val_idx:
                parent_to_split[groups[i]] = split_name

    # Assign unmapped_train parents strictly to train (check no collision with valid/test)
    for r in unmapped_train:
        if r.parent_id in parent_to_split and parent_to_split[r.parent_id] != "train":
            continue
        parent_to_split[r.parent_id] = "train"

    splits: Dict[str, List[AudioRecord]] = {
        "train": [],
        "valid": [],
        "test": [],
        "golden_stress": golden,
    }

    for r in split_pool:
        sp = parent_to_split[r.parent_id]
        splits[sp].append(r)

    for r in unmapped_train:
        if parent_to_split.get(r.parent_id) == "train":
            splits["train"].append(r)

    # Route pre-augmented records ONLY if parent_id is in train (or orphan preaug)
    for r in preaug_records:
        if r.parent_id not in pool_parent_ids:
            parent_to_split[r.parent_id] = "train"
            splits["train"].append(r)
        elif parent_to_split.get(r.parent_id) == "train":
            splits["train"].append(r)
        # else: drop preaug sibling whose base recording is in valid or test!

    return splits


def _presample_source_records(
    recs: List[AudioRecord],
    split_name: str,
    max_windows_per_source: Dict[str, int],
    max_windows_per_parent: int,
    seed: int,
) -> List[AudioRecord]:
    """
    For huge sources (like 105,829 Speech Commands files), deterministically subsample
    files across categories/parents before decoding so prep completes quickly while
    keeping full stratified diversity and enough headroom for energy filtering.
    """
    if split_name == "golden_stress":
        return recs

    ratio_map = {"train": 0.70, "valid": 0.15, "test": 0.15}
    ratio = ratio_map[split_name]
    rng = np.random.default_rng(seed + hash(split_name) % 10000)

    by_source: Dict[str, List[AudioRecord]] = defaultdict(list)
    for r in recs:
        by_source[r.source].append(r)

    selected: List[AudioRecord] = []
    for src, src_recs in sorted(by_source.items()):
        cap = max_windows_per_source.get(src)
        if cap is None:
            selected.extend(src_recs)
            continue
        split_cap = max(1, int(round(cap * ratio)))
        # Keep 1.35x headroom for energy/clip filtering; for multi-window sources (MUSAN),
        # up to max_windows_per_parent windows come from each file.
        file_budget = int(np.ceil(split_cap * 1.35))
        if len(src_recs) <= file_budget:
            selected.extend(src_recs)
            continue

        # Stratified file subsampling by category
        by_cat: Dict[str, List[AudioRecord]] = defaultdict(list)
        for r in src_recs:
            by_cat[r.category].append(r)
        cats = sorted(by_cat.keys())
        per_cat = max(1, file_budget // max(1, len(cats)))
        chosen: List[AudioRecord] = []
        leftover: List[AudioRecord] = []
        for c in cats:
            grp = sorted(by_cat[c], key=lambda x: x.rel_path)
            idx = rng.permutation(len(grp))
            take = min(per_cat, len(grp))
            chosen.extend(grp[i] for i in idx[:take])
            leftover.extend(grp[i] for i in idx[take:])
        if len(chosen) < file_budget and leftover:
            need = min(file_budget - len(chosen), len(leftover))
            idx = rng.permutation(len(leftover))
            chosen.extend(leftover[i] for i in idx[:need])
        selected.extend(chosen[:file_budget])
    return selected


def _extract_windows_for_record(
    args: Tuple[AudioRecord, str, Path, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rec, split_name, windows_root, cfg = args
    audio_cfg = cfg["audio"]
    prep_cfg = cfg["prep"]
    target_sr = int(audio_cfg["target_sr"])
    window_samples = int(audio_cfg["window_samples"])
    hop_samples = int(audio_cfg["hop_samples"])
    ffmpeg_bin = cfg["paths"]["ffmpeg_bin"]
    max_per_parent = int(prep_cfg["max_windows_per_parent"])
    min_dbfs = float(prep_cfg["min_dbfs_cry"] if rec.label == 1 else prep_cfg["min_dbfs_noncry"])
    max_clip = float(prep_cfg["max_clip_ratio"])

    try:
        y, _ = load_audio_mono_16k(rec.path, target_sr=target_sr, ffmpeg_bin=ffmpeg_bin)
    except Exception:
        return []

    if y.size == 0:
        return []

    raw_windows = slice_windows(y, window_samples=window_samples, hop_samples=hop_samples)
    if not raw_windows:
        return []

    normed_windows = [normalize_window(win, window_samples=window_samples) for win in raw_windows]
    is_multi_cry = (rec.label == 1) and (len(normed_windows) > 1) and (split_name != "golden_stress")
    max_cry_dbfs = max(d for _, d, _ in normed_windows) if is_multi_cry else -120.0

    out_rows: List[Dict[str, Any]] = []
    stem_safe = _safe_name(Path(rec.path).stem)[:32]
    parent_safe = _safe_name(rec.parent_id)[:32]
    src_safe = _safe_name(rec.source)[:24]

    for idx, (y_norm, dbfs, clip_ratio) in enumerate(normed_windows):
        if split_name != "golden_stress":
            if dbfs < min_dbfs or clip_ratio > max_clip:
                continue
            if is_multi_cry:
                # Reject quiet inter-cry pause/tail windows >= 15 dB below the recording's active cry peak
                if dbfs < (max_cry_dbfs - 15.0):
                    continue
                # Require at least 15% active 32ms frames (> -35 dBFS after peak normalization)
                n_frames_duty = len(y_norm) // 512
                if n_frames_duty > 0:
                    frames = y_norm[: n_frames_duty * 512].reshape(n_frames_duty, 512)
                    centered = frames - np.mean(frames, axis=1, keepdims=True)
                    rms = np.sqrt(np.mean(centered * centered, axis=1))
                    frame_dbfs = 20.0 * np.log10(np.maximum(rms, 1.0 / 32768.0))
                    duty_pct = int(np.sum(frame_dbfs > -35.0) * 100 // n_frames_duty)
                    if duty_pct < 15:
                        continue

        win_id = f"{src_safe}__{parent_safe}__{stem_safe}__w{idx:04d}"
        # Keep filenames unique even if two files share stem
        if rec.md5:
            win_id = f"{win_id}_{rec.md5[:6]}"
        wav_out = windows_root / split_name / src_safe / f"{win_id}.wav"
        save_wav_16k_pcm16(wav_out, y_norm, sr=target_sr)
        win_md5 = compute_md5(wav_out)

        out_rows.append(
            {
                "window_id": win_id,
                "wav_path": str(wav_out),
                "label": int(rec.label),
                "parent_id": rec.parent_id,
                "source": rec.source,
                "category": rec.category,
                "duration_s": round(window_samples / float(target_sr), 3),
                "dbfs": round(dbfs, 3),
                "_win_md5": win_md5,
            }
        )
        if split_name != "golden_stress" and len(out_rows) >= max_per_parent:
            break

    return out_rows


def _apply_window_caps(
    df: pd.DataFrame,
    split_name: str,
    max_windows_per_parent: int,
    max_windows_per_source: Dict[str, int],
    target_train_cap: int,
    seed: int,
) -> pd.DataFrame:
    """Apply per-parent, per-source, and train total caps deterministically."""
    if df.empty or split_name == "golden_stress":
        return df

    rng = np.random.default_rng(seed + (1 if split_name == "train" else 2 if split_name == "valid" else 3))

    # 1. Per-parent cap
    df = (
        df.sample(frac=1.0, random_state=seed)
        .groupby("parent_id", sort=False)
        .head(max_windows_per_parent)
        .reset_index(drop=True)
    )

    # 2. Per-source cap (scaled by split ratio)
    ratio = {"train": 0.70, "valid": 0.15, "test": 0.15}[split_name]
    parts: List[pd.DataFrame] = []
    for src, grp in df.groupby("source", sort=True):
        cap = max_windows_per_source.get(src)
        if cap is not None:
            split_cap = max(1, int(round(cap * ratio)))
            if len(grp) > split_cap:
                grp = grp.sample(n=split_cap, random_state=seed)
        parts.append(grp)
    df = pd.concat(parts, ignore_index=True)

    # 3. Overall train cap (keeps D: cache compact and CPU TF 2.15 training fast while balancing Cry/Non-Cry)
    if split_name == "train" and len(df) > target_train_cap:
        cry_df = df[df["label"] == 1]
        non_df = df[df["label"] == 0]
        half_cap = target_train_cap // 2
        if len(cry_df) > half_cap and len(non_df) > half_cap:
            cry_target = half_cap
            non_target = target_train_cap - cry_target
        elif len(cry_df) <= half_cap:
            cry_target = len(cry_df)
            non_target = target_train_cap - cry_target
        else:
            non_target = len(non_df)
            cry_target = target_train_cap - non_target

        def _strat_subsample(
            sub: pd.DataFrame,
            target_n: int,
            protected_sources: set[str],
        ) -> pd.DataFrame:
            if len(sub) <= target_n:
                return sub
            # Protect minority/weak-slice & hard-negative sources from proportional truncation;
            # apply proportional subsampling to high-volume sources (e.g. 05_audio, speech_commands, Butembo).
            prot_df = sub[sub["source"].isin(protected_sources)]
            large_df = sub[~sub["source"].isin(protected_sources)]

            if len(prot_df) < target_n and not large_df.empty:
                rem_target = target_n - len(prot_df)
                frac = rem_target / float(len(large_df))
                sampled_parts = [prot_df] if not prot_df.empty else []
                for _, sgrp in large_df.groupby("source", sort=True):
                    take = max(1, int(round(len(sgrp) * frac)))
                    take = min(take, len(sgrp))
                    sampled_parts.append(sgrp.sample(n=take, random_state=seed))
                out = pd.concat(sampled_parts, ignore_index=True)
                if len(out) > target_n:
                    # Trim excess only from large_df rows so protected sources stay untouched
                    keep_prot = out[out["source"].isin(protected_sources)]
                    trim_pool = out[~out["source"].isin(protected_sources)]
                    need_large = max(0, target_n - len(keep_prot))
                    if len(trim_pool) > need_large:
                        trim_pool = trim_pool.sample(n=need_large, random_state=seed)
                    out = pd.concat([keep_prot, trim_pool], ignore_index=True)
                return out

            frac = target_n / float(len(sub))
            sampled_parts = []
            for _, sgrp in sub.groupby("source", sort=True):
                take = max(1, int(round(len(sgrp) * frac)))
                take = min(take, len(sgrp))
                sampled_parts.append(sgrp.sample(n=take, random_state=seed))
            out = pd.concat(sampled_parts, ignore_index=True)
            if len(out) > target_n:
                out = out.sample(n=target_n, random_state=seed)
            return out

        df = pd.concat(
            [
                _strat_subsample(cry_df, cry_target, PROTECTED_CRY_SOURCES),
                _strat_subsample(non_df, non_target, PROTECTED_NONCRY_SOURCES),
            ],
            ignore_index=True,
        )

    return df.sample(frac=1.0, random_state=int(rng.integers(0, 100000))).reset_index(drop=True)


def _deduplicate_windows_across_splits(
    raw_dfs: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, int]]:
    """
    Eliminate post-slice cross-split window MD5 collisions (e.g. positive/xunfei_*
    in train colliding with crycare_datasets_cry/hfbaidu_* in valid/test).
    When ANY window of a parent_id in valid or test matches a window MD5 in train
    (or golden_stress), purge the ENTIRE parent_id from valid/test so zero
    identical or sibling windows from that recording leak across splits.
    """
    stats = {
        "valid_colliding_parents_purged": 0,
        "valid_colliding_rows_purged": 0,
        "test_colliding_parents_purged": 0,
        "test_colliding_rows_purged": 0,
        "within_split_window_dups_dropped": 0,
    }

    def _dedup_within(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        if df.empty or "_win_md5" not in df.columns:
            return df, 0
        before = len(df)
        prio = df["source"].map(lambda s: SOURCE_PRIORITY.get(str(s), 0))
        work = df.assign(_prio=prio).sort_values(
            by=["_prio", "window_id"], ascending=[False, True], kind="mergesort"
        )
        work = work.drop_duplicates(subset=["_win_md5"], keep="first").drop(columns=["_prio"])
        return work.reset_index(drop=True), before - len(work)

    cleaned: Dict[str, pd.DataFrame] = {}
    train_df, d_tr = _dedup_within(raw_dfs["train"])
    golden_df = raw_dfs["golden_stress"].copy()
    stats["within_split_window_dups_dropped"] += d_tr

    train_md5s = set(train_df["_win_md5"]) if not train_df.empty else set()
    golden_md5s = set(golden_df["_win_md5"]) if not golden_df.empty else set()
    blocked_for_valid = train_md5s | golden_md5s

    valid_df = raw_dfs["valid"].copy()
    if not valid_df.empty and "_win_md5" in valid_df.columns:
        colliding_va_parents = set(
            valid_df.loc[valid_df["_win_md5"].isin(blocked_for_valid), "parent_id"].astype(str)
        )
        if colliding_va_parents:
            mask_keep = ~valid_df["parent_id"].astype(str).isin(colliding_va_parents)
            stats["valid_colliding_parents_purged"] = len(colliding_va_parents)
            stats["valid_colliding_rows_purged"] = int((~mask_keep).sum())
            valid_df = valid_df[mask_keep].reset_index(drop=True)
    valid_df, d_va = _dedup_within(valid_df)
    stats["within_split_window_dups_dropped"] += d_va

    valid_md5s = set(valid_df["_win_md5"]) if not valid_df.empty else set()
    blocked_for_test = blocked_for_valid | valid_md5s

    test_df = raw_dfs["test"].copy()
    if not test_df.empty and "_win_md5" in test_df.columns:
        colliding_te_parents = set(
            test_df.loc[test_df["_win_md5"].isin(blocked_for_test), "parent_id"].astype(str)
        )
        if colliding_te_parents:
            mask_keep = ~test_df["parent_id"].astype(str).isin(colliding_te_parents)
            stats["test_colliding_parents_purged"] = len(colliding_te_parents)
            stats["test_colliding_rows_purged"] = int((~mask_keep).sum())
            test_df = test_df[mask_keep].reset_index(drop=True)
    test_df, d_te = _dedup_within(test_df)
    stats["within_split_window_dups_dropped"] += d_te

    for name, df in [("train", train_df), ("valid", valid_df), ("test", test_df), ("golden_stress", golden_df)]:
        cleaned[name] = df[MANIFEST_COLUMNS].copy() if not df.empty else pd.DataFrame(columns=MANIFEST_COLUMNS)

    return cleaned, stats


def verify_split_integrity(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    hard_neg_df: pd.DataFrame,
    golden_df: pd.DataFrame,
    workers: int = 8,
) -> Dict[str, Any]:
    """Assert zero parent_id leakage, zero window-WAV MD5 leakage, and zero forbidden files across splits."""
    tr_p = set(train_df["parent_id"]) if not train_df.empty else set()
    va_p = set(valid_df["parent_id"]) if not valid_df.empty else set()
    te_p = set(test_df["parent_id"]) if not test_df.empty else set()
    go_p = set(golden_df["parent_id"]) if not golden_df.empty else set()

    assert tr_p & va_p == set(), f"Train/Valid parent_id overlap: {len(tr_p & va_p)}"
    assert tr_p & te_p == set(), f"Train/Test parent_id overlap: {len(tr_p & te_p)}"
    assert va_p & te_p == set(), f"Valid/Test parent_id overlap: {len(va_p & te_p)}"

    for name, df in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
        if not df.empty:
            assert "noise_high_db" not in set(df["source"]), f"golden noise_high_db leaked into {name}!"
            assert not any(str(p).startswith("pos_cryceleb::") for p in df["parent_id"]), (
                f"positive/cryceleb leaked into {name}!"
            )
            but_labels = set(df[df["source"] == "Butembo-baby-cry-dataset"]["label"])
            assert but_labels <= {0}, f"Butembo-baby-cry-dataset (autres/*) must be Non-Cry (0) in {name}, found {but_labels}"

    for name, df in [("valid", valid_df), ("test", test_df)]:
        if not df.empty:
            assert not any(
                str(p).startswith(("enes::", "xunfei::")) for p in df["parent_id"]
            ), f"unmapped positive leaked into {name}!"

    assert (tr_p | va_p | te_p) & go_p == set(), "Golden parent_ids leaked into train/valid/test!"

    if not hard_neg_df.empty:
        hn_p = set(hard_neg_df["parent_id"])
        assert hn_p & tr_p == set(), "hard_neg_test overlaps with train!"
        assert hn_p & va_p == set(), "hard_neg_test overlaps with valid!"

    # Hard post-slice invariant: ZERO identical window WAV MD5 across splits
    def _hash_split(df: pd.DataFrame) -> set[str]:
        if df.empty:
            return set()
        paths = df["wav_path"].astype(str).tolist()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return set(ex.map(compute_md5, paths))

    tr_m = _hash_split(train_df)
    va_m = _hash_split(valid_df)
    te_m = _hash_split(test_df)
    go_m = _hash_split(golden_df)

    assert tr_m & va_m == set(), f"Train/Valid window WAV MD5 overlap: {len(tr_m & va_m)}"
    assert tr_m & te_m == set(), f"Train/Test window WAV MD5 overlap: {len(tr_m & te_m)}"
    assert va_m & te_m == set(), f"Valid/Test window WAV MD5 overlap: {len(va_m & te_m)}"
    assert (tr_m | va_m | te_m) & go_m == set(), "Golden Stress window WAV MD5 leaked into train/valid/test!"

    return {
        "train_windows": int(len(train_df)),
        "valid_windows": int(len(valid_df)),
        "test_windows": int(len(test_df)),
        "hard_neg_test_windows": int(len(hard_neg_df)),
        "golden_stress_windows": int(len(golden_df)),
        "train_parents": len(tr_p),
        "valid_parents": len(va_p),
        "test_parents": len(te_p),
        "golden_parents": len(go_p),
        "window_md5_cross_split_overlaps": 0,
        "train_label_counts": train_df["label"].value_counts().to_dict() if not train_df.empty else {},
        "valid_label_counts": valid_df["label"].value_counts().to_dict() if not valid_df.empty else {},
        "test_label_counts": test_df["label"].value_counts().to_dict() if not test_df.empty else {},
        "train_sources": train_df["source"].value_counts().to_dict() if not train_df.empty else {},
        "valid_sources": valid_df["source"].value_counts().to_dict() if not valid_df.empty else {},
        "test_sources": test_df["source"].value_counts().to_dict() if not test_df.empty else {},
    }


def run_data_prep(config_path: str | Path | None = None, workers: int = 8) -> Dict[str, Any]:
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["data_raw_dir"])
    ext_dir = Path(cfg["paths"]["data_external_dir"])
    work_dir = Path(cfg["paths"]["work_dir"])
    output_dir = Path(cfg["paths"]["output_dir"])
    prep_cfg = cfg["prep"]

    windows_root = work_dir / "windows"
    work_manifests = work_dir / "manifests"
    out_manifests = output_dir / "manifests"
    work_manifests.mkdir(parents=True, exist_ok=True)
    out_manifests.mkdir(parents=True, exist_ok=True)

    raw_scan = scan_raw_datasets(raw_dir)
    ext_scan = scan_external_datasets(ext_dir)
    all_records = raw_scan["records"] + ext_scan["records"]
    # Ensure Butembo-baby-cry-dataset (autres/ music & non-cry audio) is always Non-Cry (0)
    for rec in all_records:
        if rec.source == "Butembo-baby-cry-dataset":
            rec.label = 0

    has_05_audio = any(r.source == "05_audio" for r in all_records)
    exclude_pos_cc = bool(prep_cfg.get("exclude_positive_cryceleb", True))
    if exclude_pos_cc and has_05_audio:
        all_records = [r for r in all_records if not r.is_positive_cryceleb]

    deduped_records, dedup_stats = _deduplicate_by_md5(all_records, workers=workers)
    print(f"[data_prep] MD5 dedup stats: {dedup_stats}")

    splits = _assign_splits(
        deduped_records,
        seed=int(prep_cfg["random_seed"]),
        restrict_unmapped_positive_to_train=bool(prep_cfg.get("restrict_unmapped_positive_to_train", True)),
    )

    raw_cols = MANIFEST_COLUMNS + ["_win_md5"]
    raw_dfs: Dict[str, pd.DataFrame] = {}
    for split_name in ("train", "valid", "test", "golden_stress"):
        sampled_recs = _presample_source_records(
            splits[split_name],
            split_name=split_name,
            max_windows_per_source=prep_cfg.get("max_windows_per_source", {}),
            max_windows_per_parent=int(prep_cfg["max_windows_per_parent"]),
            seed=int(prep_cfg["random_seed"]),
        )
        print(f"[data_prep] Extracting windows for {split_name}: {len(sampled_recs)} files")
        tasks = [(rec, split_name, windows_root, cfg) for rec in sampled_recs]
        rows: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for chunk_rows in tqdm(
                ex.map(_extract_windows_for_record, tasks),
                total=len(tasks),
                desc=f"Windowing {split_name}",
                unit="file",
            ):
                rows.extend(chunk_rows)

        raw_dfs[split_name] = pd.DataFrame(rows, columns=raw_cols)

    clean_dfs, win_dedup_stats = _deduplicate_windows_across_splits(raw_dfs)
    print(f"[data_prep] Post-slice window MD5 dedup stats: {win_dedup_stats}")

    split_dfs: Dict[str, pd.DataFrame] = {}
    for split_name in ("train", "valid", "test", "golden_stress"):
        df = _apply_window_caps(
            clean_dfs[split_name],
            split_name=split_name,
            max_windows_per_parent=int(prep_cfg["max_windows_per_parent"]),
            max_windows_per_source=prep_cfg.get("max_windows_per_source", {}),
            target_train_cap=int(prep_cfg["target_train_windows_cap"]),
            seed=int(prep_cfg["random_seed"]),
        )
        split_dfs[split_name] = df

    train_df = split_dfs["train"]
    valid_df = split_dfs["valid"]
    test_df = split_dfs["test"]
    golden_df = split_dfs["golden_stress"]
    hard_neg_df = test_df[test_df["source"].isin(HARD_NEG_SOURCES)].reset_index(drop=True)

    summary = verify_split_integrity(
        train_df, valid_df, test_df, hard_neg_df, golden_df, workers=workers
    )
    summary["dedup_stats"] = dedup_stats
    summary["window_dedup_stats"] = win_dedup_stats

    manifests = {
        "train.csv": train_df,
        "valid.csv": valid_df,
        "test.csv": test_df,
        "hard_neg_test.csv": hard_neg_df,
        "golden_stress.csv": golden_df,
    }
    for fname, df in manifests.items():
        df.to_csv(work_manifests / fname, index=False)
        df.to_csv(out_manifests / fname, index=False)

    summary_path = work_manifests / "prep_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_manifests / "prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leakage-free windowed manifests for CryCare.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker threads")
    args = parser.parse_args()

    summary = run_data_prep(config_path=args.config, workers=args.workers)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
