"""End-to-end INT8 TFLite contract, header sync, and Golden Stress verification tests."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parents[2] / "ai_output" / ".keras"))

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from ai_pipeline.src.audio_io import load_config
from ai_pipeline.src.evaluate import evaluate_golden_stress, predict_tflite_int8
from ai_pipeline.src.feature_extractor import (
    LogMelExtractor,
    load_dsp_config,
    load_or_cache_waveforms_int16,
    resolve_cache_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_TFLITE = REPO_ROOT / "model" / "crycare_dscnn_int8.tflite"
MODEL_REPORT = REPO_ROOT / "model" / "model_eval_report.json"
OUT_HEADER = REPO_ROOT / "ai_output" / "cnn3_model_data.h"
MODEL_HEADER = REPO_ROOT / "model" / "cnn3_model_data.h"
FW_HEADER = REPO_ROOT / "firmware" / "s3_listener" / "main" / "include" / "cnn3_model_data.h"
AI_INFERENCE_CPP = REPO_ROOT / "firmware" / "s3_listener" / "main" / "src" / "ai_inference.cpp"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_model_header_byte_identical_and_synced() -> None:
    for p in (OUT_HEADER, MODEL_HEADER, FW_HEADER, MODEL_TFLITE, MODEL_REPORT):
        assert p.exists(), f"Missing artifact: {p}"

    h_out = _sha256(OUT_HEADER)
    assert _sha256(MODEL_HEADER) == h_out, "model/cnn3_model_data.h is out of sync with ai_output/"
    assert _sha256(FW_HEADER) == h_out, "firmware cnn3_model_data.h is out of sync with ai_output/"

    # Verify embedded hex byte count matches .tflite size
    header_text = FW_HEADER.read_text(encoding="utf-8")
    assert "#ifdef CRYCARE_DEFINE_MODEL_DATA" in header_text
    tflite_size = MODEL_TFLITE.stat().st_size
    assert tflite_size < 80 * 1024, f"INT8 TFLite exceeds 80 KB budget: {tflite_size} B"
    assert f"{tflite_size} bytes" in header_text


def test_tflite_full_int8_ops_and_firmware_resolver_match() -> None:
    tflite_bytes = MODEL_TFLITE.read_bytes()
    interp = tf.lite.Interpreter(
        model_content=tflite_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )
    interp.allocate_tensors()

    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    assert list(in_det["shape"]) == [1, 40, 201, 1]
    assert in_det["dtype"] == np.int8
    assert list(out_det["shape"]) == [1, 1]
    assert out_det["dtype"] == np.int8

    ops = sorted({str(op["op_name"]) for op in interp._get_ops_details()} - {"DELEGATE"})
    expected_ops = ["CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "LOGISTIC", "MEAN"]
    assert ops == expected_ops, f"Unexpected TFLM ops: {ops}"

    # Verify ai_inference.cpp registers all 5 ops and defines CRYCARE_DEFINE_MODEL_DATA
    cpp = AI_INFERENCE_CPP.read_text(encoding="utf-8")
    assert "#define CRYCARE_DEFINE_MODEL_DATA" in cpp
    for method in (
        "AddConv2D",
        "AddDepthwiseConv2D",
        "AddMean",
        "AddFullyConnected",
        "AddLogistic",
    ):
        assert method in cpp, f"Missing TFLM op registration {method} in ai_inference.cpp"

    # Verify quantization scale/zp in cnn3_model_data.h match .tflite
    header_text = FW_HEADER.read_text(encoding="utf-8")
    m_in_scale = re.search(r"#define\s+CNN3_INPUT_SCALE\s+\(([0-9.eE+-]+)f\)", header_text)
    m_in_zp = re.search(r"#define\s+CNN3_INPUT_ZERO_POINT\s+\(([+-]?[0-9]+)\)", header_text)
    m_out_scale = re.search(r"#define\s+CNN3_OUTPUT_SCALE\s+\(([0-9.eE+-]+)f\)", header_text)
    m_out_zp = re.search(r"#define\s+CNN3_OUTPUT_ZERO_POINT\s+\(([+-]?[0-9]+)\)", header_text)
    assert all([m_in_scale, m_in_zp, m_out_scale, m_out_zp])
    assert float(m_in_scale.group(1)) == pytest.approx(float(in_det["quantization"][0]), rel=1e-6)
    assert int(m_in_zp.group(1)) == int(in_det["quantization"][1])
    assert float(m_out_scale.group(1)) == pytest.approx(float(out_det["quantization"][0]), rel=1e-6)
    assert int(m_out_zp.group(1)) == int(out_det["quantization"][1])


def test_acceptance_metrics_and_live_golden_stress_zero_alerts() -> None:
    report = json.loads(MODEL_REPORT.read_text(encoding="utf-8"))
    int8_test = report["int8_metrics"]["test"]
    int8_hn = report["int8_metrics"]["hard_neg_test"]
    delta = report["float32_vs_int8_delta"]

    assert int8_test["recall"] >= 0.90, f"INT8 Recall < 90%: {int8_test['recall']}"
    assert int8_hn["fpr"] <= 0.02, f"Hard-Neg FPR > 2%: {int8_hn['fpr']}"
    assert delta["test_recall_drop"] <= 0.015, f"INT8 recall drop > 1.5%: {delta['test_recall_drop']}"
    assert delta["test_hn_fpr_increase"] <= 0.015, f"INT8 HN FPR increase > 1.5%: {delta['test_hn_fpr_increase']}"

    # Live INT8 inference across all 11 TikTok noise_high_db files (1,712 windows)
    cfg = load_config()
    dsp_cfg = load_dsp_config()
    extractor = LogMelExtractor.from_config(cfg)
    golden_df = pd.read_csv(Path(cfg["paths"]["output_dir"]) / "manifests" / "golden_stress.csv")
    golden_wavs = load_or_cache_waveforms_int16(
        golden_df,
        resolve_cache_file(cfg, "golden_stress_wav_int16.npy"),
        fallback_cache_path=Path(cfg["paths"]["output_dir"]) / "cache" / "golden_stress_wav_int16.npy",
    )
    probs, _ = predict_tflite_int8(
        MODEL_TFLITE,
        golden_wavs,
        extractor,
        mel_mean=float(dsp_cfg["mel_mean"]),
        mel_std=float(dsp_cfg["mel_std"]),
        chunk_size=256,
    )
    threshold = float(report["calibrated_threshold"])
    stress_3win = evaluate_golden_stress(
        golden_df=golden_df,
        y_prob=probs,
        golden_waveforms_int16=golden_wavs,
        threshold=threshold,
        required_consec_hits=3,
    )
    assert stress_3win["total_files"] == 11
    assert stress_3win["total_windows"] == 1712
    assert stress_3win["firmware_3win_alerts"] == 0, (
        f"Unexpected Golden Stress 3-win alerts: {stress_3win['firmware_3win_alerts']}"
    )
    assert stress_3win["model_only_3win_alerts"] == 0, (
        f"Unexpected model-only 3-win alerts: {stress_3win['model_only_3win_alerts']}"
    )


def test_per_slice_acceptance_thresholds() -> None:
    report = json.loads(MODEL_REPORT.read_text(encoding="utf-8"))
    assert "per_slice_acceptance" in report, "model_eval_report.json missing per_slice_acceptance block"
    psa = report["per_slice_acceptance"]
    assert isinstance(psa, dict) and len(psa) > 0, "per_slice_acceptance must be a non-empty dict"

    for bool_key in ("passed", "all_passed"):
        if bool_key in psa:
            assert psa[bool_key] is True, f"per_slice_acceptance.{bool_key} is not True: {psa}"

    for gate_key in ("01_audio_cry_sample_recall", "crow_fpr", "door_wood_creaks_fpr"):
        if gate_key in psa and isinstance(psa[gate_key], dict) and "passed" in psa[gate_key]:
            assert psa[gate_key]["passed"] is True, f"Gate failed for {gate_key}: {psa[gate_key]}"

    test_slices = report["int8_metrics"]["test_slices"]
    by_source = test_slices["by_source"]
    by_cat = test_slices["by_category_noncry"]

    assert "01_audio_cry_sample" in by_source, "Missing 01_audio_cry_sample in int8_metrics.test_slices.by_source"
    sample_recall = float(by_source["01_audio_cry_sample"]["recall"])
    assert sample_recall > 0.62, f"01_audio_cry_sample INT8 Recall {sample_recall:.4f} did not improve over 0.62"

    assert "crow" in by_cat, "Missing crow in int8_metrics.test_slices.by_category_noncry"
    crow_fpr = float(by_cat["crow"]["fpr"])
    assert crow_fpr < 0.40, f"crow INT8 FPR {crow_fpr:.4f} did not improve below 0.40"

    assert "door_wood_creaks" in by_cat, "Missing door_wood_creaks in int8_metrics.test_slices.by_category_noncry"
    creaks_fpr = float(by_cat["door_wood_creaks"]["fpr"])
    assert creaks_fpr < 0.60, f"door_wood_creaks INT8 FPR {creaks_fpr:.4f} did not improve below 0.60"


def test_tracked_esc50_categories_present_with_esc50_source() -> None:
    report = json.loads(MODEL_REPORT.read_text(encoding="utf-8"))
    by_cat = report["int8_metrics"]["test_slices"]["by_category_noncry"]

    tracked_esc50 = ("crow", "door_wood_creaks", "hen", "rooster", "car_horn", "cat", "siren")
    for cat in tracked_esc50:
        assert cat in by_cat, f"Missing tracked ESC-50 category '{cat}' in int8_metrics.test_slices.by_category_noncry"
        entry = by_cat[cat]
        assert entry.get("source") == "esc50", (
            f"Tracked ESC-50 category '{cat}' polluted/overwritten by non-esc50 source: {entry}"
        )
