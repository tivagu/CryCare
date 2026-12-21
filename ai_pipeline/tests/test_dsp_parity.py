"""Bit-exact Python vs C (acoustic_dsp.c) Log-Mel INT8 parity tests."""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from ai_pipeline.src.audio_io import load_config
from ai_pipeline.src.feature_extractor import (
    LogMelExtractor,
    load_dsp_config,
    quantize_input_int8,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FW_S3_MAIN = REPO_ROOT / "firmware" / "s3_listener" / "main"
ACOUSTIC_DSP_C = FW_S3_MAIN / "src" / "acoustic_dsp.c"
FW_INCLUDE_DIR = FW_S3_MAIN / "include"
FW_MODEL_HEADER = FW_INCLUDE_DIR / "cnn3_model_data.h"
GCC_CANDIDATES = [
    Path(r"D:\MSYS2\ucrt64\bin\gcc.exe"),
    Path("gcc"),
]


def _find_gcc() -> str:
    for cand in GCC_CANDIDATES:
        if cand.name == "gcc" or cand.exists():
            return str(cand)
    raise FileNotFoundError("gcc compiler not found for host DSP parity build")


def _parse_header_macros(header_path: Path) -> Dict[str, float]:
    text = header_path.read_text(encoding="utf-8")
    macros: Dict[str, float] = {}
    for name in (
        "ESP32_MEL_MEAN",
        "ESP32_MEL_STD",
        "CNN3_INPUT_SCALE",
        "CNN3_INPUT_ZERO_POINT",
        "CNN3_OUTPUT_SCALE",
        "CNN3_OUTPUT_ZERO_POINT",
        "CNN3_CRY_THRESHOLD",
    ):
        m = re.search(rf"#define\s+{name}\s+\(?([+-]?[0-9.eE+-]+)f?\)?", text)
        assert m is not None, f"Macro {name} not found in {header_path}"
        macros[name] = float(m.group(1))
    return macros


@pytest.fixture(scope="module")
def dsp_shared_lib(tmp_path_factory: pytest.TempPathFactory):
    """Compile real firmware acoustic_dsp.c into a host shared library with ESP-DSP shims."""
    build_dir = tmp_path_factory.mktemp("dsp_parity_c")
    stub_dir = build_dir / "stubs"
    stub_dir.mkdir(parents=True, exist_ok=True)

    (stub_dir / "esp_err.h").write_text(
        "#pragma once\n"
        "#include <stdint.h>\n"
        "typedef int esp_err_t;\n"
        "#define ESP_OK 0\n"
        "#define ESP_FAIL -1\n",
        encoding="utf-8",
    )
    (stub_dir / "esp_attr.h").write_text(
        "#pragma once\n"
        "#define EXT_RAM_BSS_ATTR\n",
        encoding="utf-8",
    )
    (stub_dir / "esp_log.h").write_text(
        "#pragma once\n"
        "#define ESP_LOGI(tag, fmt, ...) ((void)0)\n"
        "#define ESP_LOGW(tag, fmt, ...) ((void)0)\n"
        "#define ESP_LOGE(tag, fmt, ...) ((void)0)\n",
        encoding="utf-8",
    )
    # Exact ESP-DSP 1.8.2 ANSI implementations for dsps_wind_hann_f32 + radix-2 complex FFT
    (stub_dir / "esp_dsp.h").write_text(
        "#pragma once\n"
        "#include <math.h>\n"
        "#include <stddef.h>\n"
        "#include \"esp_err.h\"\n"
        "#ifndef M_PI\n"
        "#define M_PI 3.14159265358979323846\n"
        "#endif\n"
        "static inline esp_err_t dsps_fft2r_init_fc32(float *fft_table_buff, int table_size) {\n"
        "    (void)fft_table_buff; (void)table_size; return ESP_OK;\n"
        "}\n"
        "static inline void dsps_wind_hann_f32(float *window, int len) {\n"
        "    float len_mult = 1.0f / (float)(len - 1);\n"
        "    for (int i = 0; i < len; i++) {\n"
        "        window[i] = 0.5f * (1.0f - cosf((float)i * 2.0f * (float)M_PI * len_mult));\n"
        "    }\n"
        "}\n"
        "static inline esp_err_t dsps_fft2r_fc32(float *data, int N) {\n"
        "    /* Decimation-in-frequency radix-2 FFT matching esp-dsp dsps_fft2r_fc32_ansi */\n"
        "    int N2 = N >> 1;\n"
        "    for (int ie = 1; N2 > 0; N2 >>= 1, ie <<= 1) {\n"
        "        float step = -2.0f * (float)M_PI / (float)(N2 << 1);\n"
        "        for (int j = 0; j < N2; j++) {\n"
        "            float c = cosf((float)j * step);\n"
        "            float s = sinf((float)j * step);\n"
        "            for (int k = j; k < N; k += (N2 << 1)) {\n"
        "                int idx1 = 2 * k;\n"
        "                int idx2 = 2 * (k + N2);\n"
        "                float re1 = data[idx1], im1 = data[idx1 + 1];\n"
        "                float re2 = data[idx2], im2 = data[idx2 + 1];\n"
        "                data[idx1]     = re1 + re2;\n"
        "                data[idx1 + 1] = im1 + im2;\n"
        "                float dre = re1 - re2;\n"
        "                float dim = im1 - im2;\n"
        "                data[idx2]     = dre * c - dim * s;\n"
        "                data[idx2 + 1] = dre * s + dim * c;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return ESP_OK;\n"
        "}\n"
        "static inline esp_err_t dsps_bit_rev_fc32(float *data, int N) {\n"
        "    int j = 0;\n"
        "    for (int i = 1; i < N - 1; i++) {\n"
        "        int k = N >> 1;\n"
        "        while (k <= j) { j -= k; k >>= 1; }\n"
        "        j += k;\n"
        "        if (i < j) {\n"
        "            float tr = data[2 * i];     data[2 * i]     = data[2 * j];     data[2 * j]     = tr;\n"
        "            float ti = data[2 * i + 1]; data[2 * i + 1] = data[2 * j + 1]; data[2 * j + 1] = ti;\n"
        "        }\n"
        "    }\n"
        "    return ESP_OK;\n"
        "}\n",
        encoding="utf-8",
    )

    # Provide minimal dummy model symbols since acoustic_dsp.c includes cnn3_model_data.h without defining model bytes
    model_stub_c = build_dir / "model_stub.c"
    model_stub_c.write_text(
        "const unsigned char g_cnn3_model_data[] = {0};\n"
        "const unsigned int g_cnn3_model_data_len = 1;\n",
        encoding="utf-8",
    )

    dll_path = build_dir / "acoustic_dsp_host.dll"
    gcc = _find_gcc()
    env = os.environ.copy()
    if Path(gcc).is_absolute():
        env["PATH"] = f"{Path(gcc).parent};{env.get('PATH', '')}"

    cmd = [
        gcc,
        "-shared",
        "-O2",
        "-std=c11",
        f"-I{stub_dir}",
        f"-I{FW_INCLUDE_DIR}",
        str(ACOUSTIC_DSP_C),
        str(model_stub_c),
        "-lm",
        "-o",
        str(dll_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert res.returncode == 0, f"Failed to compile acoustic_dsp.c:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    if hasattr(os, "add_dll_directory") and Path(gcc).is_absolute():
        os.add_dll_directory(str(Path(gcc).parent))

    lib = ctypes.CDLL(str(dll_path))
    lib.acoustic_dsp_init.argtypes = []
    lib.acoustic_dsp_init.restype = ctypes.c_int

    lib.acoustic_dsp_compute_log_mel.argtypes = [
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int8),
    ]
    lib.acoustic_dsp_compute_log_mel.restype = None

    assert lib.acoustic_dsp_init() == 0, "acoustic_dsp_init() failed"
    return lib


def _load_10_diverse_pcm_windows(cfg: Dict) -> List[tuple[str, np.ndarray]]:
    """Load 10 diverse 32000-sample int16 clips (real .wav files + cached golden_stress)."""
    raw_dir = Path(cfg["paths"]["data_raw_dir"])
    out_dir = Path(cfg["paths"]["output_dir"])
    selected: List[tuple[str, np.ndarray]] = []

    # 1. Read real .wav files directly from raw dataset directories (cry + non-cry)
    wav_folders = [
        ("cry_sample", raw_dir / "01_audio_cry_sample"),
        ("donateacry", raw_dir / "02_donateacry_corpus"),
        ("baby_cry_ds", raw_dir / "03_Baby Cry Dataset"),
        ("infants_cry", raw_dir / "04_Infants Cry Sound"),
        ("butembo_noncry", raw_dir / "Butembo-baby-cry-dataset"),
        ("noise_06", raw_dir / "noise" / "06_noise"),
        ("bg_noise", raw_dir / "noise" / "_background_noise_"),
        ("audio_05", raw_dir / "05_audio"),
    ]
    for tag, folder in wav_folders:
        if not folder.exists():
            continue
        for wav_path in sorted(folder.rglob("*.wav")):
            try:
                data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
                if data.ndim > 1:
                    data = np.mean(data, axis=1)
                if sr != 16000:
                    # Resample cleanly to 16kHz using linear interpolation for parity test signal
                    n_out = int(round(len(data) * 16000.0 / float(sr)))
                    data = np.interp(
                        np.linspace(0.0, 1.0, n_out, endpoint=False),
                        np.linspace(0.0, 1.0, len(data), endpoint=False),
                        data,
                    ).astype(np.float32)
                pcm = np.clip(np.rint(data * 32767.0), -32768, 32767).astype(np.int16)
                if len(pcm) < 32000:
                    buf = np.zeros(32000, dtype=np.int16)
                    buf[: len(pcm)] = pcm
                    pcm = buf
                else:
                    pcm = np.ascontiguousarray(pcm[:32000], dtype=np.int16)
                if np.max(np.abs(pcm.astype(np.int32))) > 50:
                    selected.append((f"{tag}:{wav_path.name}", pcm))
                    break
            except Exception:
                continue

    # 2. Add 2 real golden_stress (TikTok noise_high_db) 16kHz int16 windows from cache
    golden_cache = out_dir / "cache" / "golden_stress_wav_int16.npy"
    if golden_cache.exists():
        g_arr = np.load(golden_cache, mmap_mode="r")
        for idx in (0, min(100, len(g_arr) - 1)):
            selected.append((f"golden_stress[{idx}]", np.array(g_arr[idx], dtype=np.int16, copy=True)))

    assert len(selected) >= 10, f"Expected >= 10 sample clips, found {len(selected)}"
    return selected[:10]


def test_python_vs_c_log_mel_int8_parity_10_wavs(dsp_shared_lib) -> None:
    """Verify max element-wise difference <= 1 int8 unit across 10 diverse .wav clips."""
    cfg = load_config()
    dsp_cfg = load_dsp_config()
    macros = _parse_header_macros(FW_MODEL_HEADER)

    # First ensure header Z-score macros match esp32_dsp_config.json
    assert macros["ESP32_MEL_MEAN"] == pytest.approx(float(dsp_cfg["mel_mean"]), abs=1e-5)
    assert macros["ESP32_MEL_STD"] == pytest.approx(float(dsp_cfg["mel_std"]), abs=1e-5)

    extractor = LogMelExtractor.from_config(cfg)
    sample_clips = _load_10_diverse_pcm_windows(cfg)

    global_max_diff = 0
    total_elements = 0
    exact_matches = 0

    for clip_name, pcm in sample_clips:
        pcm = np.ascontiguousarray(pcm[:32000], dtype=np.int16)

        # Python reference path
        py_norm = extractor.extract_single(
            pcm,
            mel_mean=macros["ESP32_MEL_MEAN"],
            mel_std=macros["ESP32_MEL_STD"],
            add_channel=False,
        )
        py_int8 = quantize_input_int8(
            py_norm,
            input_scale=macros["CNN3_INPUT_SCALE"],
            input_zero_point=int(macros["CNN3_INPUT_ZERO_POINT"]),
        )  # shape (40, 201), row-major [m * 201 + t]

        # C firmware path
        c_out = np.empty(40 * 201, dtype=np.int8)
        dsp_shared_lib.acoustic_dsp_compute_log_mel(
            pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ctypes.c_size_t(32000),
            c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )
        c_int8 = c_out.reshape(40, 201)

        diff = np.abs(c_int8.astype(np.int32) - py_int8.astype(np.int32))
        max_diff = int(np.max(diff))
        global_max_diff = max(global_max_diff, max_diff)
        total_elements += diff.size
        exact_matches += int(np.sum(diff == 0))

        assert max_diff <= 1, (
            f"DSP parity failed on {clip_name}: max_diff={max_diff} int8 units "
            f"(mean_diff={float(np.mean(diff)):.4f})"
        )

    assert global_max_diff <= 1
    assert exact_matches / total_elements > 0.99, (
        f"Exact match ratio unexpectedly low: {exact_matches / total_elements:.4f}"
    )
