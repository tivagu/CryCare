"""Full-INT8 TFLite export, automatic QAT fallback, TFLM op inspection, and C header sync (SPEC section 4.4)."""

from __future__ import annotations

import argparse
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parents[2] / "ai_output" / ".keras"))

import numpy as np
import pandas as pd
import tensorflow as tf

# Required TF 2.15 + TFMOT 0.8.0 LazyLoader initialization
_ = tf.keras.Model
_ = tf.compat.v1.keras.Model
_ = tf.compat.v2.keras.Model

import tensorflow_model_optimization as tfmot

from ai_pipeline.src.audio_io import load_config
from ai_pipeline.src.evaluate import (
    HARD_NEG_VALID_SOURCES,
    calibrate_threshold,
    compute_binary_metrics,
    predict_keras_batched,
    predict_tflite_int8,
    run_full_suite_evaluation,
    save_eval_plots,
)
from ai_pipeline.src.feature_extractor import (
    LogMelExtractor,
    load_dsp_config,
    load_or_cache_waveforms_int16,
    resolve_cache_file,
)


def build_stratified_representative_indices(
    train_df: pd.DataFrame,
    n_samples: int = 800,
    seed: int = 42,
) -> np.ndarray:
    """
    Build ~500-1000 stratified representative indices from Train split
    covering Cry sources and Non-Cry / Hard-Negative sources.
    """
    rng = np.random.default_rng(seed)
    chosen: List[int] = []

    # Group by (label, source) to ensure hard_negatives, esc50, and all cry datasets are represented
    groups = list(train_df.groupby(["label", "source"], sort=True))
    per_group_min = max(15, n_samples // max(1, len(groups) * 2))

    remaining_indices: List[int] = []
    for (_, _), grp in groups:
        idx = grp.index.to_numpy()
        perm = rng.permutation(idx)
        take = min(per_group_min, len(perm))
        chosen.extend(perm[:take].tolist())
        remaining_indices.extend(perm[take:].tolist())

    if len(chosen) < n_samples and remaining_indices:
        need = min(n_samples - len(chosen), len(remaining_indices))
        extra = rng.choice(remaining_indices, size=need, replace=False)
        chosen.extend(extra.tolist())

    chosen_arr = np.array(chosen[:n_samples], dtype=np.int64)
    rng.shuffle(chosen_arr)
    return chosen_arr


def convert_to_full_int8_tflite(
    model: tf.keras.Model,
    rep_x_mel: np.ndarray,
) -> bytes:
    """Convert Keras model (Float32 or QAT) to Full-INT8 TFLite flatbuffer."""
    def representative_dataset() -> Any:
        for i in range(len(rep_x_mel)):
            yield [rep_x_mel[i : i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def inspect_tflite_ops_and_quant(tflite_bytes: bytes) -> Dict[str, Any]:
    """
    Inspect built-in TFLM operator names (without XNNPACK DELEGATE wrapper)
    and exact INT8 input/output quantization parameters.
    """
    interp = tf.lite.Interpreter(
        model_content=tflite_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )
    interp.allocate_tensors()

    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    ops_raw = sorted({str(op["op_name"]) for op in interp._get_ops_details()})
    ops = [op for op in ops_raw if op != "DELEGATE"]

    return {
        "tflite_size_bytes": int(len(tflite_bytes)),
        "tflite_size_kb": round(len(tflite_bytes) / 1024.0, 2),
        "required_tflm_ops": ops,
        "input_shape": [int(v) for v in in_det["shape"]],
        "input_dtype": np.dtype(in_det["dtype"]).name,
        "input_scale": float(in_det["quantization"][0]),
        "input_zero_point": int(in_det["quantization"][1]),
        "output_shape": [int(v) for v in out_det["shape"]],
        "output_dtype": np.dtype(out_det["dtype"]).name,
        "output_scale": float(out_det["quantization"][0]),
        "output_zero_point": int(out_det["quantization"][1]),
    }


def render_cnn3_header(
    tflite_bytes: bytes,
    dsp_cfg: Dict[str, Any],
    quant_info: Dict[str, Any],
    threshold: float,
) -> str:
    """
    Generate C/C++ header cnn3_model_data.h with CRYCARE_DEFINE_MODEL_DATA
    single-definition guard (SPEC section 4.4).
    """
    hex_lines: List[str] = []
    for i in range(0, len(tflite_bytes), 12):
        chunk = tflite_bytes[i : i + 12]
        hex_str = ", ".join(f"0x{b:02x}" for b in chunk)
        hex_lines.append(f"    {hex_str},")
    if hex_lines:
        hex_lines[-1] = hex_lines[-1].rstrip(",")
    array_body = "\n".join(hex_lines)

    mel_mean = float(dsp_cfg["mel_mean"])
    mel_std = float(dsp_cfg["mel_std"])
    in_scale = float(quant_info["input_scale"])
    in_zp = int(quant_info["input_zero_point"])
    out_scale = float(quant_info["output_scale"])
    out_zp = int(quant_info["output_zero_point"])
    size_bytes = len(tflite_bytes)
    size_kb = size_bytes / 1024.0

    header = f"""#ifndef CRY_CARE_CNN3_MODEL_DATA_H
#define CRY_CARE_CNN3_MODEL_DATA_H

#include <stdint.h>
#ifndef __cplusplus
#include <stdalign.h>
#endif

// ============================================================================
// 1. AUDIO PREPROCESSING CONTRACT (ESP32-S3 DSP CONFIG)
// ============================================================================
#define ESP32_TARGET_SR         {int(dsp_cfg["target_sr"])}
#define ESP32_WINDOW_SAMPLES    {int(dsp_cfg["window_samples"])}
#define ESP32_HOP_SAMPLES       {int(dsp_cfg["hop_samples"])}
#define ESP32_N_FFT             {int(dsp_cfg["n_fft"])}
#define ESP32_HOP_LENGTH        {int(dsp_cfg["hop_length"])}
#define ESP32_N_MELS            {int(dsp_cfg["n_mels"])}
#define ESP32_FMIN_HZ           {float(dsp_cfg["fmin_hz"]):.1f}f
#define ESP32_FMAX_HZ           {float(dsp_cfg["fmax_hz"]):.1f}f

#define CNN3_INPUT_HEIGHT       {int(dsp_cfg["n_mels"])}
#define CNN3_INPUT_WIDTH        {int(dsp_cfg["n_frames"])}
#define CNN3_INPUT_CHANNELS     1
#define CNN3_INPUT_SIZE         ({int(dsp_cfg["n_mels"])} * {int(dsp_cfg["n_frames"])} * 1)

// ============================================================================
// 2. Z-SCORE STANDARDIZATION (COMPUTED EXCLUSIVELY ON TRAIN SPLIT)
//    x_norm = (log_mel_db - ESP32_MEL_MEAN) / ESP32_MEL_STD
//    log_mel_db = 10.0f * log10f(fmaxf(mel_power, 1e-6f))
// ============================================================================
#define ESP32_MEL_MEAN          ({mel_mean:.6f}f)
#define ESP32_MEL_STD           ({mel_std:.6f}f)

// ============================================================================
// 3. TFLITE MICRO FULL-INT8 QUANTIZATION PARAMETERS
// ============================================================================
#define CNN3_INPUT_SCALE        ({in_scale:.10f}f)
#define CNN3_INPUT_ZERO_POINT   ({in_zp})

#define CNN3_OUTPUT_SCALE       ({out_scale:.10f}f)
#define CNN3_OUTPUT_ZERO_POINT  ({out_zp})

// Calibrated Cry Detection Threshold (from Validation + Hard-Neg Sweep)
#define CNN3_CRY_THRESHOLD      {float(threshold):.2f}f

static inline int8_t cnn3_quantize_input(float x_norm) {{
    int32_t q = (int32_t)__builtin_lrintf(x_norm / CNN3_INPUT_SCALE) + CNN3_INPUT_ZERO_POINT;
    if (q < -128) return -128;
    if (q > 127)  return 127;
    return (int8_t)q;
}}

static inline float cnn3_dequantize_output(int8_t y_q) {{
    return ((float)y_q - (float)CNN3_OUTPUT_ZERO_POINT) * CNN3_OUTPUT_SCALE;
}}

// ============================================================================
// 4. TFLITE INT8 FLATBUFFER MODEL (CryCare-DSCNN-v2: {size_bytes} bytes, {size_kb:.2f} KB)
//    Single-definition linkage guard: define CRYCARE_DEFINE_MODEL_DATA in ai_inference.cpp only.
// ============================================================================
#ifdef CRYCARE_DEFINE_MODEL_DATA
#ifdef __cplusplus
extern "C"
#endif
alignas(16) const unsigned char g_cnn3_model_data[] = {{
{array_body}
}};
#ifdef __cplusplus
extern "C"
#endif
const unsigned int g_cnn3_model_data_len = sizeof(g_cnn3_model_data);
#else
#ifdef __cplusplus
extern "C" {{
#endif
extern const unsigned char g_cnn3_model_data[];
extern const unsigned int g_cnn3_model_data_len;
#ifdef __cplusplus
}}
#endif
#endif

#endif // CRY_CARE_CNN3_MODEL_DATA_H
"""
    return header


def run_qat_finetuning(
    base_model: tf.keras.Model,
    train_seq_builder: Callable[[], tf.keras.utils.Sequence],
    x_valid_mel: np.ndarray,
    y_valid: np.ndarray,
    epochs: int = 10,
    lr: float = 1e-4,
    checkpoint_path: Optional[Path] = None,
) -> tf.keras.Model:
    """Fine-tune CryCare-DSCNN-v2 with TFMOT 0.8.0 QAT."""
    with tfmot.quantization.keras.quantize_scope():
        qat_model = tfmot.quantization.keras.quantize_model(base_model)
        qat_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss=tf.keras.losses.BinaryFocalCrossentropy(
                apply_class_balancing=True,
                alpha=0.25,
                gamma=2.0,
                label_smoothing=0.03,
            ),
            metrics=[
                tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.Precision(name="precision"),
            ],
        )

        callbacks: List[tf.keras.callbacks.Callback] = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_pr_auc",
                mode="max",
                factor=0.5,
                patience=2,
                min_lr=1e-5,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_pr_auc",
                mode="max",
                patience=4,
                restore_best_weights=True,
                verbose=1,
            ),
        ]
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            callbacks.append(
                tf.keras.callbacks.ModelCheckpoint(
                    filepath=str(checkpoint_path),
                    monitor="val_pr_auc",
                    mode="max",
                    save_best_only=True,
                    verbose=1,
                )
            )

        train_seq = train_seq_builder()
        qat_model.fit(
            train_seq,
            validation_data=(x_valid_mel, y_valid),
            epochs=epochs,
            callbacks=callbacks,
            verbose=1,
        )
    return qat_model


def _write_text_atomic(target: Path, content: str) -> None:
    """Write UTF-8 LF text atomically, clearing a stale read-only target if needed."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        if target.exists():
            try:
                os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def build_per_slice_acceptance(int8_eval: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build per_slice_acceptance block for model_eval_report.json checking overall
    and weak-slice acceptance gates against baseline measurements (SPEC section 4.2).
    """
    test_m = int8_eval["test"]
    hn_m = int8_eval["hard_neg_test"]
    golden_m = int8_eval["golden_stress_3win"]
    by_source = int8_eval["test_slices"]["by_source"]
    by_cat = int8_eval["test_slices"]["by_category_noncry"]

    overall_recall = float(test_m["recall"])
    hn_fpr = float(hn_m["fpr"])
    golden_fw_alerts = int(golden_m["firmware_3win_alerts"])
    golden_mo_alerts = int(golden_m["model_only_3win_alerts"])

    sample01 = by_source.get("01_audio_cry_sample", {})
    sample01_recall = float(sample01["recall"]) if "recall" in sample01 else None

    crow_entry = by_cat.get("crow", {})
    crow_fpr = float(crow_entry["fpr"]) if "fpr" in crow_entry else None

    creaks_entry = by_cat.get("door_wood_creaks", {})
    creaks_fpr = float(creaks_entry["fpr"]) if "fpr" in creaks_entry else None

    cc_cry = by_source.get("crycare_datasets_cry", {})
    cc_hn = by_source.get("crycare_datasets_hard_neg", {})
    cc_rn = by_source.get("crycare_datasets_room_noise", {})

    gate_overall = overall_recall >= 0.90
    gate_hn = hn_fpr <= 0.02
    gate_golden = (golden_fw_alerts == 0) and (golden_mo_alerts == 0)
    gate_sample01 = sample01_recall is not None and sample01_recall > 0.62
    gate_crow = crow_fpr is not None and crow_fpr < 0.40
    gate_creaks = creaks_fpr is not None and creaks_fpr < 0.60

    all_passed = bool(
        gate_overall
        and gate_hn
        and gate_golden
        and gate_sample01
        and gate_crow
        and gate_creaks
    )

    return {
        "passed": all_passed,
        "all_passed": all_passed,
        "overall_test_recall": {
            "measured": round(overall_recall, 6),
            "target": ">= 0.90",
            "passed": bool(gate_overall),
        },
        "hard_neg_test_fpr": {
            "measured": round(hn_fpr, 6),
            "target": "<= 0.02",
            "passed": bool(gate_hn),
        },
        "golden_stress_3win_alerts": {
            "firmware_3win_alerts": golden_fw_alerts,
            "model_only_3win_alerts": golden_mo_alerts,
            "target": "== 0",
            "passed": bool(gate_golden),
        },
        "01_audio_cry_sample_recall": {
            "measured": round(sample01_recall, 6) if sample01_recall is not None else None,
            "baseline": 0.62,
            "delta": round(sample01_recall - 0.62, 6) if sample01_recall is not None else None,
            "n": int(sample01.get("n", 0)),
            "target": "> 0.62",
            "passed": bool(gate_sample01),
        },
        "crow_fpr": {
            "measured": round(crow_fpr, 6) if crow_fpr is not None else None,
            "baseline": 0.40,
            "delta": round(crow_fpr - 0.40, 6) if crow_fpr is not None else None,
            "n": int(crow_entry.get("n", 0)),
            "fp_count": int(crow_entry.get("fp_count", 0)),
            "target": "< 0.40",
            "passed": bool(gate_crow),
        },
        "door_wood_creaks_fpr": {
            "measured": round(creaks_fpr, 6) if creaks_fpr is not None else None,
            "baseline": 0.60,
            "delta": round(creaks_fpr - 0.60, 6) if creaks_fpr is not None else None,
            "n": int(creaks_entry.get("n", 0)),
            "fp_count": int(creaks_entry.get("fp_count", 0)),
            "target": "< 0.60",
            "passed": bool(gate_creaks),
        },
        "crycare_datasets_cry_recall": {
            "measured": cc_cry.get("recall"),
            "n": int(cc_cry.get("n", 0)),
        },
        "crycare_datasets_hard_neg_fpr": {
            "measured": cc_hn.get("fpr"),
            "n": int(cc_hn.get("n", 0)),
        },
        "crycare_datasets_room_noise_fpr": {
            "measured": cc_rn.get("fpr"),
            "n": int(cc_rn.get("n", 0)),
        },
    }


def export_and_verify_esp32(
    keras_model: tf.keras.Model,
    cfg: Dict[str, Any],
    dsp_cfg: Dict[str, Any],
    manifests: Dict[str, pd.DataFrame],
    waveforms: Dict[str, np.ndarray],
    extractor: LogMelExtractor,
    train_seq_builder: Optional[Callable[[], tf.keras.utils.Sequence]] = None,
    baseline_report: Optional[Dict[str, Any]] = None,
    force_qat: bool = False,
) -> Dict[str, Any]:
    """
    Full export pipeline:
    1. Calibrate threshold on Float32 Valid + Valid Hard-Negatives
    2. Convert to Full-INT8 TFLite using stratified Train representative dataset
    3. Check Float32 vs INT8 drop on Valid (>1.5% triggers QAT fine-tuning)
    4. Inspect TFLM ops & assert < 80 KB
    5. Run final INT8 evaluation on Test, Hard-Neg Test, Slices, Golden Stress
    6. Save .tflite, model_eval_report.json, and synced cnn3_model_data.h
    """
    output_dir = Path(cfg["paths"]["output_dir"])
    model_dir = Path(cfg["paths"]["model_dir"])
    fw_header_path = Path(cfg["paths"]["firmware_model_header"])
    model_dir.mkdir(parents=True, exist_ok=True)
    fw_header_path.parent.mkdir(parents=True, exist_ok=True)

    mel_mean = float(dsp_cfg["mel_mean"])
    mel_std = float(dsp_cfg["mel_std"])

    # 1. Float32 validation & calibration
    p_valid_f32 = predict_keras_batched(
        keras_model, waveforms["valid"], extractor, mel_mean, mel_std, batch_size=256
    )
    calib = calibrate_threshold(manifests["valid"], p_valid_f32)
    threshold = float(calib["selected_threshold"])
    print(f"[export_esp32] Calibrated threshold on Valid: {threshold:.2f} (policy={calib['policy']})")

    # Float32 full evaluation for comparison
    f32_eval = run_full_suite_evaluation(
        predict_fn=lambda _df, wavs: predict_keras_batched(
            keras_model, wavs, extractor, mel_mean, mel_std, batch_size=256
        ),
        manifests=manifests,
        waveforms=waveforms,
        threshold=threshold,
        compute_ci=False,
    )

    # 2. Stratified representative dataset from Train
    rep_idx = build_stratified_representative_indices(
        manifests["train"],
        n_samples=800,
        seed=int(cfg["prep"]["random_seed"]),
    )
    rep_wavs = waveforms["train"][rep_idx]
    rep_x_mel = extractor.extract_batch(
        rep_wavs,
        mel_mean=mel_mean,
        mel_std=mel_std,
        add_channel=True,
        chunk_size=256,
    )

    # 3. PTQ Full-INT8 conversion
    tflite_bytes = convert_to_full_int8_tflite(keras_model, rep_x_mel)

    valid_df = manifests["valid"]
    y_valid = valid_df["label"].to_numpy(dtype=np.int32)
    hn_valid_mask = valid_df["source"].isin(HARD_NEG_VALID_SOURCES).to_numpy()

    p_valid_int8, _ = predict_tflite_int8(
        tflite_bytes, waveforms["valid"], extractor, mel_mean, mel_std
    )
    m_val_f32 = compute_binary_metrics(y_valid, p_valid_f32, threshold)
    m_val_int8 = compute_binary_metrics(y_valid, p_valid_int8, threshold)

    f32_hn_fpr = float(np.mean(p_valid_f32[hn_valid_mask] >= threshold)) if np.any(hn_valid_mask) else m_val_f32["fpr"]
    int8_hn_fpr = float(np.mean(p_valid_int8[hn_valid_mask] >= threshold)) if np.any(hn_valid_mask) else m_val_int8["fpr"]

    recall_drop = float(m_val_f32["recall"] - m_val_int8["recall"])
    hn_fpr_inc = float(int8_hn_fpr - f32_hn_fpr)
    fpr_inc = float(m_val_int8["fpr"] - m_val_f32["fpr"])

    print(
        f"[export_esp32] PTQ Valid F32 vs INT8: Recall {m_val_f32['recall']:.4f}->{m_val_int8['recall']:.4f} "
        f"(drop={recall_drop:+.4f}), HN-FPR {f32_hn_fpr:.4f}->{int8_hn_fpr:.4f} (inc={hn_fpr_inc:+.4f})"
    )

    qat_triggered = False
    qat_reason = "not_needed"
    if force_qat or recall_drop > 0.015 or hn_fpr_inc > 0.015 or fpr_inc > 0.015:
        if train_seq_builder is None:
            raise RuntimeError("QAT triggered but train_seq_builder was not provided.")
        qat_triggered = True
        qat_reason = (
            "forced"
            if force_qat
            else f"recall_drop={recall_drop:.4f}, hn_fpr_inc={hn_fpr_inc:.4f}, fpr_inc={fpr_inc:.4f}"
        )
        print(f"[export_esp32] Triggering QAT fine-tuning ({qat_reason})...")
        x_valid_mel = extractor.extract_batch(
            waveforms["valid"], mel_mean=mel_mean, mel_std=mel_std, add_channel=True, chunk_size=256
        )
        qat_model = run_qat_finetuning(
            base_model=keras_model,
            train_seq_builder=train_seq_builder,
            x_valid_mel=x_valid_mel,
            y_valid=y_valid,
            epochs=10,
            lr=1e-4,
            checkpoint_path=output_dir / "checkpoints" / "crycare_dscnn_v2_qat.keras",
        )
        tflite_bytes = convert_to_full_int8_tflite(qat_model, rep_x_mel)
        p_valid_int8, _ = predict_tflite_int8(
            tflite_bytes, waveforms["valid"], extractor, mel_mean, mel_std
        )
        # Re-calibrate threshold on QAT INT8 Valid probabilities if needed
        calib_int8 = calibrate_threshold(valid_df, p_valid_int8)
        threshold = float(calib_int8["selected_threshold"])
        calib = calib_int8

    # 4. Inspect ops & enforce size limit (< 80 KB)
    tflm_info = inspect_tflite_ops_and_quant(tflite_bytes)
    assert tflm_info["tflite_size_bytes"] < 80 * 1024, (
        f"INT8 TFLite exceeds 80 KB limit: {tflm_info['tflite_size_bytes']} bytes"
    )
    assert tflm_info["input_dtype"] == "int8" and tflm_info["output_dtype"] == "int8", (
        f"Expected int8 input/output, got {tflm_info['input_dtype']} / {tflm_info['output_dtype']}"
    )

    # Save .tflite flatbuffer
    tflite_path = model_dir / "crycare_dscnn_int8.tflite"
    tflite_path.write_bytes(tflite_bytes)

    # 5. Final full evaluation on exported INT8 .tflite
    int8_eval = run_full_suite_evaluation(
        predict_fn=lambda _df, wavs: predict_tflite_int8(
            tflite_path, wavs, extractor, mel_mean, mel_std, chunk_size=256
        )[0],
        manifests=manifests,
        waveforms=waveforms,
        threshold=threshold,
        compute_ci=True,
    )

    # Save plots
    save_eval_plots(
        valid_df=manifests["valid"],
        y_valid_prob=int8_eval["_probs"]["valid"],
        test_df=manifests["test"],
        y_test_prob=int8_eval["_probs"]["test"],
        threshold=threshold,
        calibration_sweep=calib["sweep"],
        plots_dir=output_dir / "plots",
        prefix="dscnn_int8",
    )

    # 6. Write byte-identical cnn3_model_data.h to output_dir, model/, and firmware/
    header_text = render_cnn3_header(
        tflite_bytes=tflite_bytes,
        dsp_cfg=dsp_cfg,
        quant_info=tflm_info,
        threshold=threshold,
    )
    out_header_path = output_dir / "cnn3_model_data.h"
    model_header_path = model_dir / "cnn3_model_data.h"
    for target_h in (out_header_path, model_header_path, fw_header_path):
        _write_text_atomic(target_h, header_text)

    assert (
        model_header_path.read_bytes()
        == out_header_path.read_bytes()
        == fw_header_path.read_bytes()
    ), "Synced cnn3_model_data.h copies are not byte-identical!"

    # Strip internal _probs arrays before JSON serialization
    f32_clean = {k: v for k, v in f32_eval.items() if k != "_probs"}
    int8_clean = {k: v for k, v in int8_eval.items() if k != "_probs"}
    per_slice_acceptance = build_per_slice_acceptance(int8_clean)

    report = {
        "model_name": "CryCare-DSCNN-v2",
        "tflite_path": str(tflite_path),
        "model_header_paths": [str(model_header_path), str(fw_header_path)],
        "tflite_size_bytes": tflm_info["tflite_size_bytes"],
        "tflite_size_kb": tflm_info["tflite_size_kb"],
        "required_tflm_ops": tflm_info["required_tflm_ops"],
        "quantization": {
            "input_shape": tflm_info["input_shape"],
            "input_dtype": tflm_info["input_dtype"],
            "input_scale": tflm_info["input_scale"],
            "input_zero_point": tflm_info["input_zero_point"],
            "output_shape": tflm_info["output_shape"],
            "output_dtype": tflm_info["output_dtype"],
            "output_scale": tflm_info["output_scale"],
            "output_zero_point": tflm_info["output_zero_point"],
        },
        "dsp_config": dsp_cfg,
        "calibrated_threshold": threshold,
        "threshold_calibration_policy": calib["policy"],
        "threshold_calibration_valid_metrics": calib["selected_metrics"],
        "qat_triggered": qat_triggered,
        "qat_reason": qat_reason,
        "float32_vs_int8_delta": {
            "valid_recall_drop": round(f32_clean["valid"]["recall"] - int8_clean["valid"]["recall"], 6),
            "valid_hn_fpr_increase": round(
                int8_clean["valid"].get("hard_neg_fpr", int8_clean["valid"]["fpr"])
                - f32_clean["valid"].get("hard_neg_fpr", f32_clean["valid"]["fpr"]),
                6,
            ),
            "test_recall_drop": round(f32_clean["test"]["recall"] - int8_clean["test"]["recall"], 6),
            "test_hn_fpr_increase": round(
                int8_clean["hard_neg_test"]["fpr"] - f32_clean["hard_neg_test"]["fpr"], 6
            ),
        },
        "per_slice_acceptance": per_slice_acceptance,
        "baselines": baseline_report or {},
        "float32_metrics": f32_clean,
        "int8_metrics": int8_clean,
    }

    report_path = model_dir / "model_eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "model_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained CryCare-DSCNN-v2 to Full-INT8 TFLite & C header.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--keras-model", type=str, default=None)
    parser.add_argument("--force-qat", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(cfg["paths"]["output_dir"])
    manifest_dir = output_dir / "manifests"
    cache_dir = Path(cfg["paths"]["work_dir"]) / "cache"
    out_cache_dir = output_dir / "cache"
    extractor = LogMelExtractor.from_config(cfg)
    dsp_cfg = load_dsp_config(output_dir / "esp32_dsp_config.json")

    manifests = {
        sp: pd.read_csv(manifest_dir / f"{sp}.csv")
        for sp in ("train", "valid", "test", "hard_neg_test", "golden_stress")
    }
    waveforms = {
        sp: load_or_cache_waveforms_int16(
            manifests[sp],
            resolve_cache_file(cfg, f"{sp}_wav_int16.npy"),
            fallback_cache_path=out_cache_dir / f"{sp}_wav_int16.npy",
        )
        for sp in ("train", "valid", "test", "hard_neg_test", "golden_stress")
    }

    keras_path = Path(args.keras_model) if args.keras_model else output_dir / "checkpoints" / "crycare_dscnn_v2_best.keras"
    model = tf.keras.models.load_model(keras_path)

    baseline_path = output_dir / "baseline_comparison.json"
    baseline_report = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}

    from ai_pipeline.src.train import CryCareTrainSequence

    def seq_builder() -> CryCareTrainSequence:
        return CryCareTrainSequence(
            train_df=manifests["train"],
            train_waveforms_int16=waveforms["train"],
            extractor=extractor,
            mel_mean=float(dsp_cfg["mel_mean"]),
            mel_std=float(dsp_cfg["mel_std"]),
            batch_size=64,
            seed=int(cfg["prep"]["random_seed"]) + 100,
        )

    report = export_and_verify_esp32(
        keras_model=model,
        cfg=cfg,
        dsp_cfg=dsp_cfg,
        manifests=manifests,
        waveforms=waveforms,
        extractor=extractor,
        train_seq_builder=seq_builder,
        baseline_report=baseline_report,
        force_qat=args.force_qat,
    )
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
