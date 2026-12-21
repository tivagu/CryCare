"""Evaluation, threshold calibration, bootstrap 95% CIs, slice analysis, and Golden Stress Test (SPEC section 4.3)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parents[2] / "ai_output" / ".keras"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ai_pipeline.src.feature_extractor import (
    LogMelExtractor,
    dequantize_output_int8,
    quantize_input_int8,
)

HARD_NEG_VALID_SOURCES = {
    "esc50",
    "hard_negatives",
    "background_noise",
    "musan_music",
    "musan_speech",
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


def compute_acoustic_features_c_parity(pcm_int16: np.ndarray) -> Tuple[int, int, int]:
    """
    Exact Python port of acoustic_dsp_compute_features() in acoustic_dsp.c.
    Returns (dbfs, f0_hz, duty_cycle).
    """
    n_samples = len(pcm_int16)
    if n_samples < 512:
        return -90, 0, 0

    total_frame = n_samples // 512
    frames = pcm_int16[: total_frame * 512].reshape(total_frame, 512).astype(np.float64)
    frame_means = np.mean(frames, axis=1, keepdims=True)
    centered = frames - frame_means
    sum_sq_per_frame = np.sum(centered * centered, axis=1)

    best_frame_idx = int(np.argmax(sum_sq_per_frame))
    rms_per_frame = np.sqrt(sum_sq_per_frame / 512.0)
    frame_dbfs = 20.0 * np.log10(np.maximum(rms_per_frame, 1.0) / 32768.0)
    active_frame = int(np.sum(frame_dbfs > -35.0))

    total_sum_sq = float(np.sum(sum_sq_per_frame))
    total_rms = float(np.sqrt(total_sum_sq / float(total_frame * 512)))
    dbfs = int(20.0 * np.log10(max(total_rms, 1.0) / 32768.0))
    duty_cycle = int((active_frame * 100) // total_frame)

    f0_hz = 0
    if active_frame > 0:
        best_c = centered[best_frame_idx]
        max_r = 0.0
        best_lag = 0
        for lag in range(20, 81):
            a = best_c[: 512 - lag]
            b = best_c[lag:512]
            e1 = float(np.dot(a, a))
            e2 = float(np.dot(b, b))
            if e1 > 0.0 and e2 > 0.0:
                r = float(np.dot(a, b) / np.sqrt(e1 * e2))
                if r > max_r:
                    max_r = r
                    best_lag = lag
        if max_r > 0.3 and best_lag > 0:
            f0_hz = int(16000 // best_lag)

    return dbfs, f0_hz, duty_cycle


def extract_features_for_manifest_waveforms(waveforms_int16: np.ndarray) -> List[Tuple[int, int, int]]:
    return [compute_acoustic_features_c_parity(w) for w in waveforms_int16]


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_prob, dtype=np.float32)
    y_pred = (y_p >= threshold).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    total = int(tn + fp + fn + tp)
    acc = float((tp + tn) / total) if total > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    has_both = len(np.unique(y_t)) == 2
    pr_auc = float(average_precision_score(y_t, y_p)) if has_both else None
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both else None

    return {
        "n": total,
        "positives": int(tp + fn),
        "negatives": int(tn + fp),
        "threshold": float(threshold),
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "fpr": round(fpr, 6),
        "specificity": round(specificity, 6),
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Compute 95% bootstrap confidence intervals for key metrics."""
    rng = np.random.default_rng(seed)
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_prob, dtype=np.float32)
    n = len(y_t)
    if n == 0:
        return {}

    has_both = len(np.unique(y_t)) == 2
    has_pos = np.any(y_t == 1)
    has_neg = np.any(y_t == 0)

    metrics_samples: Dict[str, List[float]] = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "fpr": [],
    }
    if has_both:
        metrics_samples["pr_auc"] = []
        metrics_samples["roc_auc"] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b = y_t[idx]
        yp_b = y_p[idx]
        pred_b = (yp_b >= threshold).astype(np.int32)

        tp = int(np.sum((yt_b == 1) & (pred_b == 1)))
        tn = int(np.sum((yt_b == 0) & (pred_b == 0)))
        fp = int(np.sum((yt_b == 0) & (pred_b == 1)))
        fn = int(np.sum((yt_b == 1) & (pred_b == 0)))

        metrics_samples["accuracy"].append((tp + tn) / float(n))
        if has_pos and (tp + fn) > 0:
            metrics_samples["recall"].append(tp / float(tp + fn))
        if (tp + fp) > 0:
            metrics_samples["precision"].append(tp / float(tp + fp))
        if (2 * tp + fp + fn) > 0:
            metrics_samples["f1"].append((2.0 * tp) / float(2 * tp + fp + fn))
        if has_neg and (fp + tn) > 0:
            metrics_samples["fpr"].append(fp / float(fp + tn))
        if has_both and len(np.unique(yt_b)) == 2:
            metrics_samples["pr_auc"].append(float(average_precision_score(yt_b, yp_b)))
            metrics_samples["roc_auc"].append(float(roc_auc_score(yt_b, yp_b)))

    ci_out: Dict[str, List[float]] = {}
    for k, vals in metrics_samples.items():
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            ci_out[k] = [round(float(lo), 6), round(float(hi), 6)]
    return ci_out


def calibrate_threshold(
    valid_df: pd.DataFrame,
    y_valid_prob: np.ndarray,
    t_min: float = 0.50,
    t_max: float = 0.90,
    step: float = 0.01,
    target_recall: float = 0.90,
    target_hn_fpr: float = 0.02,
) -> Dict[str, Any]:
    """
    Sweep threshold t in [0.50, 0.90] on Validation + Validation Hard-Negatives
    to select CNN3_CRY_THRESHOLD targeting Cry Recall >= 90% and Hard-Neg FPR <= 1-2%.
    """
    y_valid = valid_df["label"].to_numpy(dtype=np.int32)
    hn_mask = valid_df["source"].isin(HARD_NEG_VALID_SOURCES).to_numpy()
    if not np.any(hn_mask):
        hn_mask = y_valid == 0

    y_hn = y_valid[hn_mask]
    p_hn = y_valid_prob[hn_mask]

    thresholds = np.round(np.arange(t_min, t_max + 1e-9, step), 4)
    sweep_rows: List[Dict[str, Any]] = []
    for t in thresholds:
        m = compute_binary_metrics(y_valid, y_valid_prob, float(t))
        hn_fpr = float(np.mean(p_hn >= float(t))) if len(p_hn) > 0 else m["fpr"]
        sweep_rows.append(
            {
                "threshold": float(t),
                "valid_recall": m["recall"],
                "valid_precision": m["precision"],
                "valid_f1": m["f1"],
                "valid_fpr": m["fpr"],
                "valid_hn_fpr": round(hn_fpr, 6),
                "valid_accuracy": m["accuracy"],
            }
        )

    feasible = [
        r for r in sweep_rows
        if r["valid_recall"] >= target_recall and r["valid_hn_fpr"] <= target_hn_fpr
    ]
    if feasible:
        # Prefer strong F1 while keeping margin on recall and minimizing hard-negative FPR
        best = max(
            feasible,
            key=lambda r: (
                r["valid_f1"] - 0.5 * r["valid_hn_fpr"] - 0.25 * r["valid_fpr"],
                r["valid_recall"],
            ),
        )
        policy = "feasible_recall_and_hn_fpr"
    else:
        recall_ok = [r for r in sweep_rows if r["valid_recall"] >= target_recall]
        if recall_ok:
            best = min(recall_ok, key=lambda r: (r["valid_hn_fpr"], r["valid_fpr"], -r["valid_f1"]))
            policy = "recall_target_min_hn_fpr"
        else:
            best = max(sweep_rows, key=lambda r: (r["valid_f1"], -r["valid_hn_fpr"]))
            policy = "max_f1_fallback"

    return {
        "selected_threshold": float(best["threshold"]),
        "policy": policy,
        "selected_metrics": best,
        "sweep": sweep_rows,
    }


def compute_slice_analysis(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Evaluate per-source and key category error slices."""
    slices: Dict[str, Any] = {"by_source": {}, "by_category_noncry": {}}
    y_true = df["label"].to_numpy(dtype=np.int32)
    y_pred = (y_prob >= threshold).astype(np.int32)

    for src, grp in df.groupby("source", sort=True):
        idx = grp.index.to_numpy()
        yt = y_true[idx]
        yp = y_prob[idx]
        pred = y_pred[idx]
        n = len(idx)
        entry: Dict[str, Any] = {
            "n": int(n),
            "label_values": sorted({int(v) for v in yt}),
            "accuracy": round(float(np.mean(pred == yt)), 6),
        }
        if np.any(yt == 1):
            entry["recall"] = round(float(np.mean(pred[yt == 1] == 1)), 6)
        if np.any(yt == 0):
            entry["fpr"] = round(float(np.mean(pred[yt == 0] == 1)), 6)
        entry["mean_conf"] = round(float(np.mean(yp)), 6)
        slices["by_source"][str(src)] = entry

    noncry_df = df[df["label"] == 0]
    # Group by (source, category) so speech_commands categories (e.g. 'cat') never mask esc50 categories
    for (src_name, cat), grp in noncry_df.groupby(["source", "category"], sort=True):
        src_str = str(src_name)
        cat_str = str(cat)
        if src_str == "speech_commands" and len(grp) < 100:
            continue
        idx = grp.index.to_numpy()
        fp_count = int(np.sum(y_pred[idx] == 1))
        is_tracked_esc50 = (src_str == "esc50") and (cat_str in TRACKED_ESC50_WEAK_CATEGORIES)
        is_priority_src = src_str in {
            "hard_negatives",
            "background_noise",
            "crycare_datasets_hard_neg",
            "crycare_datasets_room_noise",
        }
        if is_tracked_esc50 or is_priority_src or fp_count > 0:
            key = cat_str if cat_str not in slices["by_category_noncry"] else f"{src_str}::{cat_str}"
            if is_tracked_esc50 and cat_str in slices["by_category_noncry"]:
                # Ensure esc50 tracked weak category owns the canonical unprefixed key
                prev_entry = slices["by_category_noncry"].pop(cat_str)
                slices["by_category_noncry"][f"{prev_entry['source']}::{cat_str}"] = prev_entry
                key = cat_str
            slices["by_category_noncry"][key] = {
                "n": int(len(idx)),
                "source": src_str,
                "fpr": round(float(np.mean(y_pred[idx] == 1)), 6),
                "fp_count": fp_count,
                "max_conf": round(float(np.max(y_prob[idx])), 6),
            }

    for tracked_cat in sorted(TRACKED_ESC50_WEAK_CATEGORIES):
        if tracked_cat not in slices["by_category_noncry"]:
            slices["by_category_noncry"][tracked_cat] = {
                "n": 0,
                "source": "esc50",
                "fpr": 0.0,
                "fp_count": 0,
                "max_conf": 0.0,
            }
    slices["by_category_noncry"] = dict(sorted(slices["by_category_noncry"].items()))

    return slices


def evaluate_golden_stress(
    golden_df: pd.DataFrame,
    y_prob: np.ndarray,
    golden_waveforms_int16: np.ndarray,
    threshold: float,
    required_consec_hits: int = 3,
    min_duty_base: int = 12,
    min_f0_hz: int = 200,
    max_f0_hz: int = 800,
    min_dbfs: int = -52,
    cooldown_ms: int = 3000,
) -> Dict[str, Any]:
    """
    Evaluate Golden Stress Test (noise_high_db: tiktok_1..11.mp3) reporting BOTH:
      (a) Model-only 3-consecutive-window bound (without acoustic_dsp gates)
      (b) Full firmware pipeline simulation (acoustic_dsp_compute_features + cry_detector_update)
    """
    work = golden_df.copy()
    work["_prob"] = y_prob
    work["_orig_idx"] = np.arange(len(work))

    per_file: List[Dict[str, Any]] = []
    total_windows = len(work)
    total_single_hits = 0
    total_model_only_consec_raw = 0
    total_model_only_alerts = 0
    total_fw_alerts = 0
    total_fw_pending = 0
    total_fw_gate_pass = 0

    for parent_id, grp in work.groupby("parent_id", sort=True):
        grp_sorted = grp.sort_values("window_id")
        probs = grp_sorted["_prob"].to_numpy(dtype=np.float32)
        orig_indices = grp_sorted["_orig_idx"].to_numpy()

        # (a) Model-only sliding 3-window simulation
        single_hits = int(np.sum(probs >= threshold))
        total_single_hits += single_hits

        consec_raw = 0
        run = 0
        for p in probs:
            if p >= threshold:
                run += 1
                if run >= required_consec_hits:
                    consec_raw += 1
            else:
                run = 0
        total_model_only_consec_raw += consec_raw

        # With firmware cooldown semantics (alert resets consec_hits=0 + 3000ms cooldown)
        mo_consec = 0
        mo_has_alerted = False
        mo_last_alert_ms = 0
        mo_alerts = 0
        for step_idx, p in enumerate(probs):
            now_ms = step_idx * 1000
            if p >= threshold:
                mo_consec += 1
                if mo_consec >= required_consec_hits:
                    if not mo_has_alerted or (now_ms - mo_last_alert_ms) >= cooldown_ms:
                        mo_alerts += 1
                        mo_has_alerted = True
                        mo_last_alert_ms = now_ms
                        mo_consec = 0
            else:
                mo_consec = 0
        total_model_only_alerts += mo_alerts

        # (b) Full firmware pipeline simulation (acoustic_dsp + crycare_logic)
        fw_consec = 0
        fw_has_alerted = False
        fw_last_alert_ms = 0
        fw_alerts = 0
        fw_pending = 0
        fw_gate_pass = 0
        max_fw_consec = 0

        for step_idx, (p, w_idx) in enumerate(zip(probs, orig_indices)):
            now_ms = step_idx * 1000
            dbfs, f0_hz, duty_cycle = compute_acoustic_features_c_parity(golden_waveforms_int16[w_idx])

            if dbfs < min_dbfs or np.isnan(p) or p < 0.0 or p > 1.0:
                fw_consec = 0
                continue

            f0_valid = (min_f0_hz <= f0_hz <= max_f0_hz)
            if p >= threshold and duty_cycle >= min_duty_base and f0_valid:
                fw_gate_pass += 1
                fw_consec = min(255, fw_consec + 1)
                max_fw_consec = max(max_fw_consec, fw_consec)
                if fw_consec >= required_consec_hits:
                    if not fw_has_alerted or (now_ms - fw_last_alert_ms) >= cooldown_ms:
                        fw_alerts += 1
                        fw_has_alerted = True
                        fw_last_alert_ms = now_ms
                        fw_consec = 0
                else:
                    fw_pending += 1
            else:
                fw_consec = 0

        total_fw_alerts += fw_alerts
        total_fw_pending += fw_pending
        total_fw_gate_pass += fw_gate_pass

        per_file.append(
            {
                "parent_id": str(parent_id),
                "windows": int(len(probs)),
                "single_window_hits": single_hits,
                "max_conf": round(float(np.max(probs)), 6) if len(probs) else 0.0,
                "mean_conf": round(float(np.mean(probs)), 6) if len(probs) else 0.0,
                "model_only_consec3_raw_hits": int(consec_raw),
                "model_only_3win_alerts": int(mo_alerts),
                "firmware_gate_pass_windows": int(fw_gate_pass),
                "firmware_max_consec_hits": int(max_fw_consec),
                "firmware_3win_alerts": int(fw_alerts),
            }
        )

    files_mo_alert = sum(1 for f in per_file if f["model_only_3win_alerts"] > 0)
    files_fw_alert = sum(1 for f in per_file if f["firmware_3win_alerts"] > 0)

    return {
        "threshold": float(threshold),
        "required_consec_hits": int(required_consec_hits),
        "total_files": len(per_file),
        "total_windows": int(total_windows),
        "single_window_hits": int(total_single_hits),
        "single_window_fpr": round(total_single_hits / float(max(1, total_windows)), 6),
        "model_only_consec3_raw_hits": int(total_model_only_consec_raw),
        "model_only_3win_alerts": int(total_model_only_alerts),
        "files_with_model_only_alert": int(files_mo_alert),
        "firmware_gate_pass_windows": int(total_fw_gate_pass),
        "firmware_3win_alerts": int(total_fw_alerts),
        "files_with_firmware_alert": int(files_fw_alert),
        "per_file": per_file,
    }


def predict_keras_batched(
    model: tf.keras.Model,
    waveforms_int16: np.ndarray,
    extractor: LogMelExtractor,
    mel_mean: float,
    mel_std: float,
    batch_size: int = 256,
) -> np.ndarray:
    """Run Float32 Keras inference directly from cached int16 waveforms."""
    n = len(waveforms_int16)
    preds = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x_mel = extractor.extract_batch(
            waveforms_int16[start:end],
            mel_mean=mel_mean,
            mel_std=mel_std,
            add_channel=True,
            chunk_size=batch_size,
        )
        p = model.predict(x_mel, batch_size=batch_size, verbose=0).reshape(-1)
        preds[start:end] = p
    return preds


def predict_tflite_int8(
    tflite_path_or_bytes: str | Path | bytes,
    waveforms_int16: np.ndarray,
    extractor: LogMelExtractor,
    mel_mean: float,
    mel_std: float,
    chunk_size: int = 256,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Run exact Full-INT8 TFLite inference matching ESP32-S3 quantization:
    int8 input -> interpreter.invoke() -> int8 output -> float probability.
    """
    if isinstance(tflite_path_or_bytes, (str, Path)):
        interp = tf.lite.Interpreter(model_path=str(tflite_path_or_bytes))
    else:
        interp = tf.lite.Interpreter(model_content=tflite_path_or_bytes)

    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]
    in_idx = in_det["index"]
    out_idx = out_det["index"]

    n = len(waveforms_int16)
    preds = np.empty(n, dtype=np.float32)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        x_norm = extractor.extract_batch(
            waveforms_int16[start:end],
            mel_mean=mel_mean,
            mel_std=mel_std,
            add_channel=True,
            chunk_size=chunk_size,
        )
        x_q = quantize_input_int8(x_norm, float(in_scale), int(in_zp))
        for i in range(end - start):
            interp.set_tensor(in_idx, x_q[i : i + 1])
            interp.invoke()
            y_q = interp.get_tensor(out_idx).reshape(-1)[0]
            preds[start + i] = float(dequantize_output_int8(int(y_q), float(out_scale), int(out_zp)))

    quant_info = {
        "input_scale": float(in_scale),
        "input_zero_point": int(in_zp),
        "output_scale": float(out_scale),
        "output_zero_point": int(out_zp),
        "input_dtype": str(in_det["dtype"]),
        "output_dtype": str(out_det["dtype"]),
    }
    return preds, quant_info


def save_eval_plots(
    valid_df: pd.DataFrame,
    y_valid_prob: np.ndarray,
    test_df: pd.DataFrame,
    y_test_prob: np.ndarray,
    threshold: float,
    calibration_sweep: Sequence[Dict[str, Any]],
    plots_dir: str | Path,
    prefix: str = "dscnn",
) -> None:
    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Threshold Calibration Curve
    ts = [r["threshold"] for r in calibration_sweep]
    recalls = [r["valid_recall"] for r in calibration_sweep]
    hn_fprs = [r["valid_hn_fpr"] for r in calibration_sweep]
    f1s = [r["valid_f1"] for r in calibration_sweep]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(ts, recalls, label="Valid Cry Recall", color="tab:blue", linewidth=2)
    ax1.plot(ts, f1s, label="Valid F1", color="tab:green", linestyle="--")
    ax1.plot(ts, hn_fprs, label="Valid Hard-Neg FPR", color="tab:red", linewidth=2)
    ax1.axvline(threshold, color="black", linestyle=":", label=f"Selected t={threshold:.2f}")
    ax1.set_xlabel("Classification Threshold")
    ax1.set_ylabel("Score / Rate")
    ax1.set_title(f"{prefix.upper()} Validation Threshold Calibration")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_threshold_calibration.png", dpi=150)
    plt.close(fig)

    # 2. Test Confusion Matrix
    y_test = test_df["label"].to_numpy(dtype=np.int32)
    cm = confusion_matrix(y_test, (y_test_prob >= threshold).astype(np.int32), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Non-Cry", "Pred Cry"])
    ax.set_yticklabels(["True Non-Cry", "True Cry"])
    ax.set_title(f"{prefix.upper()} Test Confusion Matrix (t={threshold:.2f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_test_confusion_matrix.png", dpi=150)
    plt.close(fig)


def run_full_suite_evaluation(
    predict_fn: Callable[[pd.DataFrame, np.ndarray], np.ndarray],
    manifests: Dict[str, pd.DataFrame],
    waveforms: Dict[str, np.ndarray],
    threshold: float,
    compute_ci: bool = True,
) -> Dict[str, Any]:
    """Run standardized evaluation across Valid, Test, Hard-Neg Test, Slices, and Golden Stress."""
    valid_df = manifests["valid"]
    test_df = manifests["test"]
    hn_df = manifests["hard_neg_test"]
    golden_df = manifests["golden_stress"]

    p_valid = predict_fn(valid_df, waveforms["valid"])
    p_test = predict_fn(test_df, waveforms["test"])
    # hard_neg_test is a subset of test, or evaluate directly on waveforms["hard_neg_test"]
    p_hn = predict_fn(hn_df, waveforms["hard_neg_test"])
    p_golden = predict_fn(golden_df, waveforms["golden_stress"])

    y_valid = valid_df["label"].to_numpy(dtype=np.int32)
    y_test = test_df["label"].to_numpy(dtype=np.int32)
    y_hn = hn_df["label"].to_numpy(dtype=np.int32)

    valid_metrics = compute_binary_metrics(y_valid, p_valid, threshold)
    hn_valid_mask = valid_df["source"].isin(HARD_NEG_VALID_SOURCES).to_numpy()
    if np.any(hn_valid_mask):
        valid_metrics["hard_neg_fpr"] = round(float(np.mean(p_valid[hn_valid_mask] >= threshold)), 6)
        valid_metrics["hard_neg_n"] = int(np.sum(hn_valid_mask))

    test_metrics = compute_binary_metrics(y_test, p_test, threshold)
    hn_test_fp = int(np.sum(p_hn >= threshold))
    hn_test_fpr = float(hn_test_fp / max(1, len(y_hn)))
    hard_neg_metrics = {
        "n": int(len(y_hn)),
        "threshold": float(threshold),
        "fp": hn_test_fp,
        "tn": int(len(y_hn) - hn_test_fp),
        "fpr": round(hn_test_fpr, 6),
        "specificity": round(1.0 - hn_test_fpr, 6),
        "max_conf": round(float(np.max(p_hn)), 6) if len(p_hn) else 0.0,
        "mean_conf": round(float(np.mean(p_hn)), 6) if len(p_hn) else 0.0,
    }

    if compute_ci:
        test_metrics["bootstrap_95ci"] = compute_bootstrap_ci(y_test, p_test, threshold)
        valid_metrics["bootstrap_95ci"] = compute_bootstrap_ci(y_valid, p_valid, threshold)
        # Bootstrap CI for hard-neg FPR
        rng = np.random.default_rng(42)
        hn_fpr_boot = []
        pred_hn = (p_hn >= threshold).astype(np.int32)
        for _ in range(1000):
            idx = rng.integers(0, len(pred_hn), size=len(pred_hn))
            hn_fpr_boot.append(float(np.mean(pred_hn[idx])))
        lo, hi = np.percentile(hn_fpr_boot, [2.5, 97.5])
        hard_neg_metrics["fpr_bootstrap_95ci"] = [round(float(lo), 6), round(float(hi), 6)]

    slices = compute_slice_analysis(test_df, p_test, threshold)
    golden_3win = evaluate_golden_stress(
        golden_df=golden_df,
        y_prob=p_golden,
        golden_waveforms_int16=waveforms["golden_stress"],
        threshold=threshold,
        required_consec_hits=3,
    )
    golden_2win = evaluate_golden_stress(
        golden_df=golden_df,
        y_prob=p_golden,
        golden_waveforms_int16=waveforms["golden_stress"],
        threshold=threshold,
        required_consec_hits=2,
    )

    return {
        "valid": valid_metrics,
        "test": test_metrics,
        "hard_neg_test": hard_neg_metrics,
        "test_slices": slices,
        "golden_stress_3win": golden_3win,
        "golden_stress_2win": golden_2win,
        "_probs": {
            "valid": p_valid,
            "test": p_test,
            "hard_neg_test": p_hn,
            "golden_stress": p_golden,
        },
    }
