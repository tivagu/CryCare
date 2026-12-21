"""Leakage-free split, raw data immutability, and audio I/O behavioral tests."""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Set

import numpy as np
import pandas as pd
import pytest

from ai_pipeline.src.audio_io import (
    compute_md5,
    load_config,
    normalize_window,
    pad_or_trim_zero,
    slice_windows,
)
from ai_pipeline.src.data_prep import MANIFEST_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_RAW_DIR = Path("D:/CryCare_Data/data/raw").resolve()

BUTEMBO_PREAUG_STEM_RE = re.compile(
    r"_(?:pitch_shifted|time_stretched|volume_changed|with_noise|vol|wit|pit|tim)(?:$|_)",
    flags=re.IGNORECASE,
)
UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    flags=re.IGNORECASE,
)


@pytest.fixture(scope="module")
def cfg() -> Dict:
    return load_config()


@pytest.fixture(scope="module")
def manifests(cfg: Dict) -> Dict[str, pd.DataFrame]:
    out_dir = Path(cfg["paths"]["output_dir"]) / "manifests"
    work_dir = Path(cfg["paths"]["work_dir"]) / "manifests"
    manifest_dir = out_dir if out_dir.exists() else work_dir

    names = ["train.csv", "valid.csv", "test.csv", "hard_neg_test.csv", "golden_stress.csv"]
    loaded: Dict[str, pd.DataFrame] = {}
    for name in names:
        p = manifest_dir / name
        assert p.exists(), f"Missing manifest CSV: {p}"
        loaded[name.replace(".csv", "")] = pd.read_csv(p)
    return loaded


def test_manifests_exist_nonempty_and_no_nans(cfg: Dict, manifests: Dict[str, pd.DataFrame]) -> None:
    out_dir = Path(cfg["paths"]["output_dir"]) / "manifests"
    work_dir = Path(cfg["paths"]["work_dir"]) / "manifests"
    for base_dir in (out_dir, work_dir):
        assert base_dir.exists(), f"Manifest directory missing: {base_dir}"
        for fname in ("train.csv", "valid.csv", "test.csv", "hard_neg_test.csv", "golden_stress.csv"):
            assert (base_dir / fname).exists(), f"Missing {fname} in {base_dir}"

    for split_name, df in manifests.items():
        assert not df.empty, f"Manifest {split_name} is empty"
        assert list(df.columns) == MANIFEST_COLUMNS, (
            f"Manifest {split_name} columns mismatch: {list(df.columns)}"
        )
        null_counts = df.isna().sum()
        assert int(null_counts.sum()) == 0, (
            f"Manifest {split_name} contains NaNs/nulls: {null_counts.to_dict()}"
        )
        assert set(df["label"].unique()).issubset({0, 1}), (
            f"Invalid labels in {split_name}: {df['label'].unique()}"
        )
        assert (df["duration_s"] == 2.0).all(), f"Unexpected duration_s in {split_name}"


def test_zero_parent_id_overlap_across_splits(manifests: Dict[str, pd.DataFrame]) -> None:
    tr_p = set(manifests["train"]["parent_id"])
    va_p = set(manifests["valid"]["parent_id"])
    te_p = set(manifests["test"]["parent_id"])
    hn_p = set(manifests["hard_neg_test"]["parent_id"])
    go_p = set(manifests["golden_stress"]["parent_id"])

    assert tr_p & va_p == set(), f"train/valid parent_id overlap: {len(tr_p & va_p)}"
    assert tr_p & te_p == set(), f"train/test parent_id overlap: {len(tr_p & te_p)}"
    assert va_p & te_p == set(), f"valid/test parent_id overlap: {len(va_p & te_p)}"

    assert (tr_p | va_p | te_p) & go_p == set(), "golden_stress parent_id leaked into train/valid/test"

    # hard_neg_test is a subset of test and must be strictly disjoint from train, valid, golden_stress
    assert hn_p.issubset(te_p), "hard_neg_test contains parent_ids not in test"
    assert hn_p & tr_p == set(), "hard_neg_test overlaps with train"
    assert hn_p & va_p == set(), "hard_neg_test overlaps with valid"
    assert hn_p & go_p == set(), "hard_neg_test overlaps with golden_stress"


def test_crycare_datasets_cross_source_parent_leakage(manifests: Dict[str, pd.DataFrame]) -> None:
    cross_source_prefixes = ("01_sample::", "03_babycry::", "donateacry::", "esc50::")
    for prefix in cross_source_prefixes:
        tr_ids = {p for p in manifests["train"]["parent_id"].astype(str) if p.startswith(prefix)}
        va_ids = {p for p in manifests["valid"]["parent_id"].astype(str) if p.startswith(prefix)}
        te_ids = {p for p in manifests["test"]["parent_id"].astype(str) if p.startswith(prefix)}
        assert tr_ids & va_ids == set(), f"Cross-source {prefix} overlap train/valid: {tr_ids & va_ids}"
        assert tr_ids & te_ids == set(), f"Cross-source {prefix} overlap train/test: {tr_ids & te_ids}"
        assert va_ids & te_ids == set(), f"Cross-source {prefix} overlap valid/test: {va_ids & te_ids}"

    combined = pd.concat(
        [manifests["train"], manifests["valid"], manifests["test"]],
        ignore_index=True,
    )
    crycare_sources = {
        "crycare_datasets_cry",
        "crycare_datasets_hard_neg",
        "crycare_datasets_room_noise",
    }
    present_sources = set(combined["source"].astype(str).unique()) & crycare_sources
    if not present_sources:
        pytest.skip("crycare_datasets sources not yet present in manifests (awaiting M3 data_prep regeneration)")

    assert present_sources == crycare_sources, (
        f"Incomplete crycare_datasets integration in manifests: missing={crycare_sources - present_sources}"
    )

    cry_rows = combined[combined["source"] == "crycare_datasets_cry"]
    assert set(cry_rows["label"].unique()) == {1}, "crycare_datasets_cry must strictly have label=1"

    for neg_src in ("crycare_datasets_hard_neg", "crycare_datasets_room_noise"):
        neg_rows = combined[combined["source"] == neg_src]
        assert set(neg_rows["label"].unique()) == {0}, f"{neg_src} must strictly have label=0"


def _extract_uuids_from_df(df: pd.DataFrame) -> Set[str]:
    uuids: Set[str] = set()
    for col in ("parent_id", "wav_path", "window_id", "source_file"):
        if col in df.columns:
            for val in df[col].astype(str):
                for m in UUID_RE.findall(val):
                    uuids.add(m.lower())
    return uuids


def test_zero_uuid_overlap_across_splits(manifests: Dict[str, pd.DataFrame]) -> None:
    tr_u = _extract_uuids_from_df(manifests["train"])
    va_u = _extract_uuids_from_df(manifests["valid"])
    te_u = _extract_uuids_from_df(manifests["test"])
    hn_u = _extract_uuids_from_df(manifests["hard_neg_test"])
    go_u = _extract_uuids_from_df(manifests["golden_stress"])

    assert tr_u & va_u == set(), f"UUID overlap train/valid ({len(tr_u & va_u)}): {sorted(tr_u & va_u)[:5]}"
    assert tr_u & te_u == set(), f"UUID overlap train/test ({len(tr_u & te_u)}): {sorted(tr_u & te_u)[:5]}"
    assert va_u & te_u == set(), f"UUID overlap valid/test ({len(va_u & te_u)}): {sorted(va_u & te_u)[:5]}"
    assert hn_u & tr_u == set(), f"UUID overlap hard_neg_test/train: {sorted(hn_u & tr_u)[:5]}"
    assert hn_u & va_u == set(), f"UUID overlap hard_neg_test/valid: {sorted(hn_u & va_u)[:5]}"
    assert (tr_u | va_u | te_u | hn_u) & go_u == set(), "UUID overlap with golden_stress"


def test_zero_window_wav_md5_overlap_across_splits(manifests: Dict[str, pd.DataFrame]) -> None:
    split_md5s: Dict[str, Dict[str, str]] = {}
    all_paths = sorted(
        {
            str(p)
            for split_name in ("train", "valid", "test", "hard_neg_test", "golden_stress")
            for p in manifests[split_name]["wav_path"].astype(str)
        }
    )
    missing = [p for p in all_paths if not Path(p).exists()]
    assert not missing, f"Missing window WAV files on disk ({len(missing)}): {missing[:5]}"

    with ThreadPoolExecutor(max_workers=8) as ex:
        path_to_md5 = dict(zip(all_paths, ex.map(compute_md5, all_paths)))

    for split_name in ("train", "valid", "test", "hard_neg_test", "golden_stress"):
        md5_map: Dict[str, str] = {}
        for p in manifests[split_name]["wav_path"].astype(str):
            md5_map[path_to_md5[p]] = p
        split_md5s[split_name] = md5_map

    tr_m = set(split_md5s["train"])
    va_m = set(split_md5s["valid"])
    te_m = set(split_md5s["test"])
    hn_m = set(split_md5s["hard_neg_test"])
    go_m = set(split_md5s["golden_stress"])

    assert tr_m & va_m == set(), f"Window WAV MD5 overlap train/valid: {len(tr_m & va_m)}"
    assert tr_m & te_m == set(), f"Window WAV MD5 overlap train/test: {len(tr_m & te_m)}"
    assert va_m & te_m == set(), f"Window WAV MD5 overlap valid/test: {len(va_m & te_m)}"
    assert hn_m.issubset(te_m), "hard_neg_test window WAVs must be a subset of test"
    assert hn_m & tr_m == set(), f"Window WAV MD5 overlap hard_neg_test/train: {len(hn_m & tr_m)}"
    assert hn_m & va_m == set(), f"Window WAV MD5 overlap hard_neg_test/valid: {len(hn_m & va_m)}"
    assert (tr_m | va_m | te_m | hn_m) & go_m == set(), "Window WAV MD5 overlap with golden_stress"


def test_forbidden_sources_and_preaug_isolation(manifests: Dict[str, pd.DataFrame]) -> None:
    # 1. Zero positive/cryceleb_* in ANY split
    for split_name, df in manifests.items():
        pos_cc_mask = df["parent_id"].astype(str).str.startswith("pos_cryceleb::") | (
            (df["source"] == "positive")
            & df["window_id"].astype(str).str.contains("cryceleb_", case=False, regex=False)
        )
        assert not pos_cc_mask.any(), f"positive/cryceleb_* leaked into {split_name}"

        # ESC-50 crying_baby must never appear
        esc_cry = (df["source"] == "esc50") & (df["category"].astype(str) == "crying_baby")
        assert not esc_cry.any(), f"esc50 crying_baby leaked into {split_name}"

    # 2. Zero EnesBabyCries / xunfei / unmapped positive and zero Butembo pre-aug in valid/test
    for split_name in ("valid", "test", "hard_neg_test"):
        df = manifests[split_name]
        unmapped_mask = df["parent_id"].astype(str).str.startswith(("enes::", "xunfei::", "positive::")) | (
            df["source"] == "positive"
        )
        assert not unmapped_mask.any(), f"Unmapped positive leaked into {split_name}"

        butembo_df = df[df["source"] == "Butembo-baby-cry-dataset"]
        for wid in butembo_df["window_id"].astype(str):
            parts = wid.split("__")
            stem_part = parts[2] if len(parts) >= 3 else wid
            assert not BUTEMBO_PREAUG_STEM_RE.search(stem_part), (
                f"Butembo pre-augmented file leaked into {split_name}: {wid}"
            )


def test_golden_stress_isolated_noise_high_db(manifests: Dict[str, pd.DataFrame]) -> None:
    for split_name in ("train", "valid", "test", "hard_neg_test"):
        df = manifests[split_name]
        assert "noise_high_db" not in set(df["source"]), f"noise_high_db leaked into {split_name}"
        assert not df["parent_id"].astype(str).str.startswith("golden::").any(), (
            f"golden:: parent_id leaked into {split_name}"
        )
        assert not df["window_id"].astype(str).str.contains("tiktok_", case=False, regex=False).any(), (
            f"tiktok_ clip leaked into {split_name}"
        )

    golden_df = manifests["golden_stress"]
    assert set(golden_df["source"].unique()) == {"noise_high_db"}
    assert set(golden_df["label"].unique()) == {0}

    expected_parents = {f"golden::tiktok_{i}" for i in range(1, 12)}
    actual_parents = set(golden_df["parent_id"].unique())
    assert expected_parents == actual_parents, (
        f"Expected all 11 tiktok_1..11 in golden_stress, missing={expected_parents - actual_parents}"
    )


def test_raw_data_referenced_not_copied_into_repo(cfg: Dict) -> None:
    configured_raw = Path(cfg["paths"]["data_raw_dir"]).resolve()
    assert configured_raw == EXPECTED_RAW_DIR, (
        f"data_raw_dir mismatch: {configured_raw} != {EXPECTED_RAW_DIR}"
    )
    assert configured_raw.exists(), f"External raw data root missing: {configured_raw}"

    # Verify external raw datasets were NOT copied into E:\AI_Model\CryCare
    forbidden_dirs = [
        REPO_ROOT / "data",
        REPO_ROOT / "Preprocessing",
        REPO_ROOT / "ai_pipeline" / "data",
        REPO_ROOT / "model" / "_CNN3Model.keras",
    ]
    for p in forbidden_dirs:
        assert not p.exists(), f"Forbidden/legacy path exists in repo: {p}"

    # Ensure no raw audio files (.wav, .mp3, .m4a, .3gp, .ogg, .flac) live in project directories
    audio_exts = {".wav", ".mp3", ".m4a", ".3gp", ".ogg", ".flac"}
    skip_dirs = {".git", "managed_components", "build", "build_host", "__pycache__", ".pytest_cache"}
    copied_audio = []
    for root_str, dirnames, filenames in os.walk(REPO_ROOT):
        dirnames[:] = [
            d for d in dirnames
            if d not in skip_dirs and not d.startswith(".venv")
        ]
        for fname in filenames:
            p = Path(root_str) / fname
            if p.suffix.lower() in audio_exts:
                copied_audio.append(p)
    assert not copied_audio, f"Raw/copied audio files found inside repo: {copied_audio[:5]}"

    # Ensure heavy caches stay on D:\ rather than E:\
    work_dir = Path(cfg["paths"]["work_dir"])
    ext_dir = Path(cfg["paths"]["data_external_dir"])
    assert work_dir.drive.upper() != "E:", f"work_dir should not reside on E:, got {work_dir}"
    assert ext_dir.drive.upper() != "E:", f"data_external_dir should not reside on E:, got {ext_dir}"


def test_audio_io_dc_removal_before_peak_norm_and_zero_pad() -> None:
    # 1. DC removal must occur BEFORE peak normalization
    t = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
    ac = 0.10 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    dc_offset = 0.80
    y_biased = (ac + dc_offset).astype(np.float32)

    y_norm, dbfs, clip_ratio = normalize_window(y_biased, window_samples=32000, target_peak=0.95)
    assert y_norm.shape == (32000,)
    assert y_norm.dtype == np.float32
    assert abs(float(np.mean(y_norm))) < 1e-4, "DC mean was not removed before normalization"
    assert float(np.max(np.abs(y_norm))) == pytest.approx(0.95, abs=1e-4), (
        "AC signal was not peak-normalized to 0.95 after DC removal"
    )
    assert clip_ratio == 0.0
    # RMS of 0.10 * sin is ~0.0707 -> ~ -23.01 dBFS (DC removed before dBFS)
    assert -24.0 < dbfs < -22.0, f"Unexpected dBFS (DC may have polluted RMS): {dbfs}"

    # 2. Short clip (< 32000 samples) must be strictly zero-padded (NO mode='wrap')
    short = np.linspace(0.1, 0.6, 16000, dtype=np.float32)
    padded = pad_or_trim_zero(short, 32000)
    assert padded.shape == (32000,)
    assert np.allclose(padded[:16000], short)
    assert np.all(padded[16000:] == 0.0), "pad_or_trim_zero did not zero-pad the tail!"

    sliced = slice_windows(short, window_samples=32000, hop_samples=16000)
    assert len(sliced) == 1
    assert sliced[0].shape == (32000,)
    assert np.all(sliced[0][16000:] == 0.0), "slice_windows wrapped instead of zero-padding!"

    # Verify normalized short clip has flat constant tail (zero-padded prior to DC removal), NOT wrapped signal
    norm_short, _, _ = normalize_window(short, window_samples=32000, target_peak=0.95)
    tail_std = float(np.std(norm_short[16000:]))
    assert tail_std < 1e-6, f"Short clip tail is non-constant (wrap padding suspected): std={tail_std}"
