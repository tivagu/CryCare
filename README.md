# CryCare — Edge AI Infant Cry Monitoring System

CryCare is an offline-resilient, privacy-preserving infant cry monitoring system combining an **ESP32-S3 Edge AI Listener (`s3_listener`)**, an **ESP32-C3 Caregiver Alarm (`c3_alarm`)**, **MQTTS (TLS 8883)** cloud telemetry, and a reproducible **TensorFlow/Keras INT8 training & DSP parity pipeline (`ai_pipeline`)**.

---

## System Overview

- **On-Device Edge AI (`s3_listener`, ESP32-S3-N16R8):** Captures `16 kHz` mono PCM from an INMP441 I2S microphone, computes `40 x 201` HTK Log-Mel spectrograms using `esp-dsp`, runs Full-INT8 **`CryCare-DSCNN-v2`** (`41,312 B` / `40.34 KB`) via TFLite Micro + ESP-NN, and applies unconditional `f0_hz` (`[200, 800]` Hz), `-52 dBFS` energy gating, and multi-window confirmation before alerting.
- **Local Bedside Alarm (`c3_alarm`, ESP32-C3 SuperMini):** Receives 16-byte ESP-NOW frames (`CRY`, `OFF_ACK`, `PAIR_ACK`, `HEARTBEAT`, `PONG_CHAN`), drives an escalating alarm (`SOFT 50% -> 60s ESCALATED 100% -> 180s auto-timeout`) on MAX98357A I2S / PWM buzzer, and sends caregiver `ACK_PRESS`, `CARE_FEED`, and `CARE_DIAPER` events back to S3.
- **Offline-First & Hardened Real-Time Pipeline:**
  - Startup `hop_counter` cadence (`crycare_hop_cadence_t`): Inference #1 fires at chunk `63` (`2016 ms`), Inference #2 fires `1024 ms` later at chunk `95` (eliminating the `32 ms` / 98.4% overlap bug).
  - Non-blocking Core 1 -> Core 0 decoupling: `consume_task` pushes MQTT alerts (`0`-tick) to static `mqtt_alert_queue` (depth `4`), drained by Core 0 `control_task` with Task WDT protection.
  - Non-blocking Wi-Fi boot: `wifi_sta_init()` returns immediately so local audio + ESP-NOW are operational in `< 3 s` even when the router is offline.
  - Application-level `PONG_CHAN = 0x0A` channel sweep: `c3_espnow_sweep_channel()` scans channels `1..13` and locks **only** on a matching `PONG_CHAN` echo in `back_up[0..3]` within `120 ms`.
  - ESP-NOW anti-replay & spoof protection: Unicast source MAC allowlist + `crycare_replay_accept()` 32-packet sliding window backed by NVS `tx_epoch` (`1U << 20` stride).
  - Runtime telemetry: `[AI_INFO_001]`, `[HEALTH]`, MQTT `crycare/s3/health` JSON, and `hil_serial_monitor.py` track `ai_max_ms`, `svc_max_ms`, and `q_max_depth`.

---

## Single Audio/DSP & `CryCare-DSCNN-v2` Contract

| Parameter / Metric | Verified Value |
|---|---|
| **Audio / Windowing** | `16000 Hz`, `32000` samples (`2.0 s`), `16000` hop (`1.0 s`) |
| **Log-Mel Spectrogram** | `40 x 201 x 1` HTK Mel (`n_fft=512`, `hop_length=160`, `fmin=50.0 Hz`, `fmax=7600.0 Hz`, symmetric Hann) |
| **Normalization & Threshold** | `ESP32_MEL_MEAN = -28.446933f`, `ESP32_MEL_STD = 19.547166f`, `CNN3_CRY_THRESHOLD = 0.65f` |
| **Acoustic Gates** | `CRYCARE_DETECTOR_MIN_DBFS = -52`, active frame `-46.0f`, `f0_hz in [200, 800]` Hz, `required_consec_hits = 3` |
| **INT8 Model (`CryCare-DSCNN-v2`)** | `41,312` bytes (`40.34 KB`), ops: `CONV_2D`, `DEPTHWISE_CONV_2D`, `MEAN`, `FULLY_CONNECTED`, `LOGISTIC` |
| **Leakage-Free Splits (`prep_summary.json`)** | `train = 40,000`, `valid = 8,730`, `test = 8,398`, `hard_neg_test = 1,749`, `golden_stress = 1,712` (`window_md5_cross_split_overlaps = 0`, zero UUID leakage) |
| **Test Metrics (`model_eval_report.json`)** | Recall **`95.57%`**, Precision **`98.99%`**, F1 **`97.25%`**, `hard_neg_test` FPR **`1.37%`** (`24/1,749`) |
| **Golden Stress (`-52 dBFS`, `1,712` windows)** | **`0`** false alerts (`0` model-only, `0` firmware 3-win) |
| **Weak-Slice Improvements** | `01_audio_cry_sample` Recall **`70.00%`** (`14/20` vs `62%`), `crow` FPR **`33.33%`** (`2/6` vs `40%`), `door_wood_creaks` FPR **`20.00%`** (`2/10` vs `60%`), `car_horn`/`cat`/`hen`/`rooster`/`siren` **`0.0%`** FPR |
| **New Corpora Slices (`D:/CryCare_Data/data/raw`)** | `161,131` audited files, `0%` split leakage; `crycare_datasets_cry` Recall `89.91%`, `hard_neg` FPR `2.40%`, `room_noise` FPR `0.32%` |

> **Dataset Hygiene:** Raw audio resides strictly outside the repository at `D:/CryCare_Data/data/raw` (zero raw audio files are copied into `E:\AI_Model\CryCare`).

---

## Repository Structure

```text
E:\AI_Model\CryCare\
├── ai_pipeline/                  # Dataset audit, data_prep, CryCare-DSCNN-v2 train, eval, INT8 export & pytest
├── model/                        # CryCare-DSCNN-v2 .tflite, cnn3_model_data.h & model_eval_report.json
├── firmware/
│   ├── shared/                   # crycare_logic, crycare_protocols, crycare_nvs, wifi_sta, crycare_config.h
│   ├── s3_listener/              # ESP32-S3 Edge AI listener (16MB Flash, 8MB Octal PSRAM)
│   ├── c3_alarm/                 # ESP32-C3 alarm node (2MB Flash floor safe for 2MB/4MB chips)
│   ├── tests/                    # Host C11 unit & regression suite (42 tests)
│   ├── scripts/                  # run_host_tests.ps1 & hil_serial_monitor.py
│   └── docs/                     # SYSTEM_ARCHITECTURE.md, FIRMWARE_TEST_AND_HIL_PLAN.md, SECURITY_AUDIT.md
└── README.md
```

---

## Verification, Builds & Security Profiles

### 1. Host C11 Unit & Regression Tests (`42/42 PASSED`)
Compiled with MSYS2 UCRT64 GCC (`-std=c11 -Wall -Wextra -Wpedantic -Werror`, zero warnings):
```powershell
powershell -ExecutionPolicy Bypass -File "E:\AI_Model\CryCare\firmware\scripts\run_host_tests.ps1" -Clean
```

### 2. AI Pipeline & C DSP Parity (`15/15 PASSED`)
```powershell
$env:KERAS_HOME = "E:\AI_Model\CryCare\ai_output\.keras"
$env:PYTHONPATH = "E:\AI_Model\CryCare"
E:\AI_Model\CryCare\.venv311\Scripts\python.exe -m pytest E:\AI_Model\CryCare\ai_pipeline\tests\ -v
```

### 3. ESP-IDF v6.1.0 Firmware Builds & `idf.py size` (`0` Errors)
```powershell
$env:IDF_PATH = "E:\Espressif\v6.1\esp-idf"
$env:IDF_TOOLS_PATH = "E:\Espressif\tools"
$env:IDF_PYTHON_ENV_PATH = "E:\Espressif\tools\python\v6.0.2\venv"
. "E:\Espressif\v6.1\esp-idf\export.ps1"

Set-Location E:\AI_Model\CryCare\firmware\s3_listener; idf.py build; idf.py size
Set-Location E:\AI_Model\CryCare\firmware\c3_alarm; idf.py build; idf.py size
```
- **`s3_listener`:** `s3_listener.bin` = `1,011,504 B` (`34%` free in `0x177000`); `idf.py size` Total `1,011,382 B` (`Flash Code: 708,424 B`, `PSRAM .bss: 411,716 B`, `DIRAM: 146,546 / 341,760 B` = `42.88%`).
- **`c3_alarm`:** `CONFIG_ESPTOOLPY_FLASHSIZE_2MB=y` (`2MB` safe flash floor pending physical `esptool flash_id`); `c3_alarm.bin` = `876,192 B` (`16%` free in `0x100000`); `idf.py size` Total `875,818 B` (`Flash Code: 666,412 B`, `DRAM: 111,574 / 321,296 B` = `34.73%`).

### 4. Security & Hardware Documentation
- `firmware/shared/crycare_config.h` contains `YOUR_*` placeholders only (`SEC-001` fixed); production Wi-Fi/peer/epoch state loads from NVS.
- Development `sdkconfig.defaults` leave Secure Boot V2 and Flash Encryption disabled so **dev eFuses are never burned**. Production hardening overlays (`Secure Boot V2`, `Flash Encryption Release`, `NVS Encryption`, `CONFIG_NVS_SEC_KEY_PROTECT_USING_FLASH_ENC=y`, `CONFIG_PARTITION_TABLE_OFFSET=0x10000`, `ROM DL disable`) live in `firmware/s3_listener/sdkconfig.release.defaults` and `firmware/c3_alarm/sdkconfig.release.defaults`.
- Full details:
  - [`firmware/docs/SYSTEM_ARCHITECTURE.md`](firmware/docs/SYSTEM_ARCHITECTURE.md)
  - [`firmware/docs/FIRMWARE_TEST_AND_HIL_PLAN.md`](firmware/docs/FIRMWARE_TEST_AND_HIL_PLAN.md)
  - [`firmware/docs/SECURITY_AUDIT.md`](firmware/docs/SECURITY_AUDIT.md)
