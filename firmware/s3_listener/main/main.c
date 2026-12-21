#include <stdio.h>
#include <string.h>
#include <math.h>
#include <esp_log.h>
#include <esp_attr.h>
#include <esp_system.h>
#include <esp_timer.h>
#include <esp_heap_caps.h>
#include <esp_task_wdt.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>

#include "crycare_protocols.h"
#include "crycare_config.h"
#include "crycare_nvs.h"
#include "crycare_logic.h"
#include "wifi_sta.h"
#include "i2s_mic.h"
#include "espnow_trans.h"
#include "mqtt_app.h"
#include "ai_inference.h"
#include "acoustic_dsp.h"
#include "cnn3_model_data.h"

#define AUDIO_WINDOW_SAMPLES  32000U
#define AUDIO_HOP_SAMPLES     16000U
#define AUDIO_QUEUE_DEPTH     24U
#define ESPNOW_RX_QUEUE_DEPTH 16U
#define MQTT_CMD_QUEUE_DEPTH  8U

typedef struct {
    int16_t sample[I2S_READ_CHUNK_MAX];
    size_t  size;
} audio_chunk_t;

static const char *TAG = "S3";

// PSRAM static buffers (zero heap allocation in runtime loops)
static EXT_RAM_BSS_ATTR int16_t ring_buf[AUDIO_WINDOW_SAMPLES];
static EXT_RAM_BSS_ATTR int16_t linear_buf[AUDIO_WINDOW_SAMPLES];
static EXT_RAM_BSS_ATTR int8_t  mel_input[40 * 201];

// Inter-task synchronization primitives (created once in app_main)
static QueueHandle_t     audio_queue      = NULL;
static QueueHandle_t     espnow_rx_queue  = NULL;
static QueueHandle_t     mqtt_cmd_queue   = NULL;
static QueueHandle_t     mqtt_alert_queue = NULL;
static StaticQueue_t     s_mqtt_alert_queue_struct;
static uint8_t           s_mqtt_alert_queue_storage[CRYCARE_MQTT_ALERT_QUEUE_DEPTH * sizeof(mqtt_alert_msg_t)];
static SemaphoreHandle_t s_det_mutex      = NULL;
static portMUX_TYPE      s_metrics_mux    = portMUX_INITIALIZER_UNLOCKED;

// Task handles for stack high-water mark diagnostics
static TaskHandle_t s_produce_task_handle = NULL;
static TaskHandle_t s_consume_task_handle = NULL;
static TaskHandle_t s_control_task_handle = NULL;

// Shared cry detector state (guarded by s_det_mutex)
static cry_detector_t s_detector;

// Runtime telemetry counters
static volatile uint32_t s_dropped_chunks    = 0U;
static uint64_t          s_ai_latency_sum_ms = 0ULL;
static uint32_t          s_ai_count          = 0U;
static uint32_t          s_ai_max_ms         = 0U;
static uint32_t          s_svc_max_ms        = 0U;
static uint32_t          s_q_max_depth       = 0U;

static inline uint32_t get_uptime_ms(void) {
    return (uint32_t)(esp_timer_get_time() / 1000LL);
}

static const char *decision_to_str(cry_decision_t dec) {
    switch (dec) {
        case CRY_DECISION_NONE:         return "NONE";
        case CRY_DECISION_PENDING:      return "PEND";
        case CRY_DECISION_SILENCED_ACK: return "MUTE";
        case CRY_DECISION_COOLDOWN:     return "COOL";
        case CRY_DECISION_ALERT:        return "ALERT";
        default:                        return "UNK";
    }
}

static const char *reset_reason_to_str(esp_reset_reason_t reason) {
    switch (reason) {
        case ESP_RST_POWERON:   return "POWERON";
        case ESP_RST_EXT:       return "EXT";
        case ESP_RST_SW:        return "SW_RESET";
        case ESP_RST_PANIC:     return "PANIC";
        case ESP_RST_INT_WDT:   return "INT_WDT";
        case ESP_RST_TASK_WDT:  return "TASK_WDT";
        case ESP_RST_WDT:       return "WDT";
        case ESP_RST_DEEPSLEEP: return "DEEPSLEEP";
        case ESP_RST_BROWNOUT:  return "BROWNOUT";
        case ESP_RST_SDIO:      return "SDIO";
        default:                return "UNKNOWN";
    }
}

static bool wdt_subscribe_self(const char *task_name) {
    esp_err_t st = esp_task_wdt_status(NULL);
    if (st == ESP_OK) {
        return true;
    }
    if (st == ESP_ERR_NOT_FOUND) {
        esp_err_t err = esp_task_wdt_add(NULL);
        if (err == ESP_OK) {
            return true;
        }
        ESP_LOGW(TAG, "[WDT_WARN] %s WDT add failed: %s", task_name, esp_err_to_name(err));
        return false;
    }
    ESP_LOGW(TAG, "[WDT_WARN] %s TWDT unavailable: %s", task_name, esp_err_to_name(st));
    return false;
}

static void produce_task(void *param) {
    (void)param;
    audio_chunk_t box;
    int64_t last_drop_log_us = 0;
    const bool wdt_ok = wdt_subscribe_self("produce_task");

    while (1) {
        if (wdt_ok) {
            (void)esp_task_wdt_reset();
        }

        box.size = 0U;
        esp_err_t ret_read = i2s_mic_read(box.sample, I2S_READ_CHUNK_MAX, &box.size);
        if (ret_read != ESP_OK || box.size == 0U) {
            ESP_LOGE(TAG, "[AUDIO_ERR_001] I2S read failed (%s, size=%zu); retry in 32ms",
                     esp_err_to_name(ret_read), box.size);
            vTaskDelay(pdMS_TO_TICKS(32));
            continue;
        }

        if (xQueueSend(audio_queue, &box, pdMS_TO_TICKS(10)) != pdTRUE) {
            s_dropped_chunks++;
            int64_t now_us = esp_timer_get_time();
            if (last_drop_log_us == 0 || (now_us - last_drop_log_us) >= 1000000LL) {
                last_drop_log_us = now_us;
                ESP_LOGW(TAG, "[AUDIO_WARN_001] Audio queue full; dropped_chunks=%lu",
                         (unsigned long)s_dropped_chunks);
            }
        }
    }
}

static void consume_task(void *param) {
    (void)param;
    audio_chunk_t box;
    size_t write_idx = 0U;
    crycare_hop_cadence_t hop_cadence;
    crycare_hop_cadence_init(&hop_cadence, AUDIO_WINDOW_SAMPLES, AUDIO_HOP_SAMPLES);
    int64_t last_gate_log_us = 0;
    acoustic_features_t feat = {0};

    const bool wdt_ok = wdt_subscribe_self("consume_task");

    while (1) {
        if (wdt_ok) {
            (void)esp_task_wdt_reset();
        }

        if (xQueueReceive(audio_queue, &box, pdMS_TO_TICKS(1000)) != pdTRUE) {
            continue;
        }
        uint32_t q_depth = (uint32_t)uxQueueMessagesWaiting(audio_queue) + 1U;
        portENTER_CRITICAL(&s_metrics_mux);
        if (q_depth > s_q_max_depth) {
            s_q_max_depth = q_depth;
        }
        portEXIT_CRITICAL(&s_metrics_mux);

        if (box.size > I2S_READ_CHUNK_MAX) {
            box.size = I2S_READ_CHUNK_MAX;
        }

        for (size_t i = 0U; i < box.size; i++) {
            ring_buf[write_idx] = box.sample[i];
            write_idx = (write_idx + 1U) % AUDIO_WINDOW_SAMPLES;
        }

        if (!crycare_hop_cadence_on_chunk(&hop_cadence, box.size)) {
            continue;
        }

        // Linearize 2s ring buffer into chronological order (oldest -> newest)
        int64_t t_svc_start = esp_timer_get_time();
        size_t tail_len = AUDIO_WINDOW_SAMPLES - write_idx;
        memcpy(linear_buf, &ring_buf[write_idx], tail_len * sizeof(int16_t));
        if (write_idx > 0U) {
            memcpy(&linear_buf[tail_len], ring_buf, write_idx * sizeof(int16_t));
        }

        // Stage 1: Acoustic DSP features
        int64_t t0 = esp_timer_get_time();
        acoustic_dsp_compute_features(linear_buf, AUDIO_WINDOW_SAMPLES, &feat);
        int64_t t1 = esp_timer_get_time();
        uint32_t feat_ms = (uint32_t)((t1 - t0) / 1000LL);

        // Stage 2: Energy gate (0.5m - 2.5m sensitivity; throttled room floor log)
        if (feat.dbfs < CRYCARE_DETECTOR_MIN_DBFS) {
            if (xSemaphoreTake(s_det_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
                (void)cry_detector_update(&s_detector, 0.0f, feat.dbfs, feat.f0_hz,
                                          feat.duty_cycle, get_uptime_ms());
                xSemaphoreGive(s_det_mutex);
            }
            int64_t now_us = esp_timer_get_time();
            if (now_us - last_gate_log_us >= 3000000LL) {
                last_gate_log_us = now_us;
                ESP_LOGI(TAG, "[AUDIO_GATE] Quiet skipped: dbfs=%d f0=%uHz duty=%u%% (gate=%d)",
                         (int)feat.dbfs, (unsigned)feat.f0_hz, (unsigned)feat.duty_cycle,
                         (int)CRYCARE_DETECTOR_MIN_DBFS);
            }
            continue;
        }

        // Stage 3: Log-Mel spectrogram + CNN3 TFLite Micro inference
        int64_t t2 = esp_timer_get_time();
        acoustic_dsp_compute_log_mel(linear_buf, AUDIO_WINDOW_SAMPLES, mel_input);
        int64_t t3 = esp_timer_get_time();
        float conf = ai_inference_run(mel_input);
        int64_t t4 = esp_timer_get_time();

        uint32_t mel_ms = (uint32_t)((t3 - t2) / 1000LL);
        uint32_t ai_ms  = (uint32_t)((t4 - t3) / 1000LL);
        uint32_t svc_ms = (uint32_t)((t4 - t_svc_start) / 1000LL);

        uint32_t q_max_snap = 0U;
        portENTER_CRITICAL(&s_metrics_mux);
        s_ai_latency_sum_ms += ai_ms;
        s_ai_count++;
        if (ai_ms > s_ai_max_ms) {
            s_ai_max_ms = ai_ms;
        }
        if (svc_ms > s_svc_max_ms) {
            s_svc_max_ms = svc_ms;
        }
        q_max_snap = s_q_max_depth;
        portEXIT_CRITICAL(&s_metrics_mux);

        // Yield CPU briefly to IDLE1 and feed WDT (excluded from svc_ms)
        vTaskDelay(pdMS_TO_TICKS(20));

        // Stage 4: Anti-false-positive decision logic
        uint32_t now_ms = get_uptime_ms();
        cry_decision_t dec = CRY_DECISION_NONE;
        if (xSemaphoreTake(s_det_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
            dec = cry_detector_update(&s_detector, conf, feat.dbfs, feat.f0_hz,
                                      feat.duty_cycle, now_ms);
            xSemaphoreGive(s_det_mutex);
        }

        ESP_LOGI(TAG,
                 "[AI_INFO_001] conf=%.2f dbfs=%d f0=%uHz duty=%u%% dec=%s "
                 "feat=%lums mel=%lums ai=%lums svc=%lums qmax=%lu drop=%lu",
                 conf, (int)feat.dbfs, (unsigned)feat.f0_hz, (unsigned)feat.duty_cycle,
                 decision_to_str(dec), (unsigned long)feat_ms, (unsigned long)mel_ms,
                 (unsigned long)ai_ms, (unsigned long)svc_ms,
                 (unsigned long)q_max_snap, (unsigned long)s_dropped_chunks);

        if (dec == CRY_DECISION_ALERT) {
            uint8_t conf_pct = 0U;
            if (conf >= 1.0f) {
                conf_pct = 100U;
            } else if (conf > 0.0f) {
                conf_pct = (uint8_t)(conf * 100.0f);
            }

            ESP_LOGW(TAG, "[CRY_ALERT] conf=%u%% dbfs=%d f0=%uHz duty=%u%%",
                     (unsigned)conf_pct, (int)feat.dbfs,
                     (unsigned)feat.f0_hz, (unsigned)feat.duty_cycle);

            esp_err_t espnow_ret = espnow_trans_send(conf_pct, feat.dbfs, feat.f0_hz, feat.duty_cycle);
            if (espnow_ret != ESP_OK) {
                ESP_LOGE(TAG, "[ESPNOW_ERR_TX] Failed to send CRY to C3 (%s)",
                         esp_err_to_name(espnow_ret));
            }

            mqtt_alert_msg_t alert_msg = {
                .conf_pct   = conf_pct,
                .dbfs       = feat.dbfs,
                .f0_hz      = feat.f0_hz,
                .duty_cycle = feat.duty_cycle,
            };
            BaseType_t mqtt_q_ok = xQueueSend(mqtt_alert_queue, &alert_msg, 0);
            if (mqtt_q_ok != pdTRUE) {
                ESP_LOGW(TAG, "[MQTT_WARN_TX] Alert queue full (depth=%u); dropped MQTT alert",
                         (unsigned)CRYCARE_MQTT_ALERT_QUEUE_DEPTH);
            }

            if (espnow_ret == ESP_OK || mqtt_q_ok == pdTRUE) {
                if (xSemaphoreTake(s_det_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
                    cry_detector_mark_alert_sent(&s_detector, get_uptime_ms());
                    xSemaphoreGive(s_det_mutex);
                }
            }
        }
    }
}

static void control_task(void *param) {
    (void)param;
    espnow_rx_msg_t rx_msg;
    crycare_cmd_t   cmd;
    uint32_t        app_ack_seq       = 0U;
    uint32_t        last_health_ms    = get_uptime_ms();
    uint32_t        last_heartbeat_ms = get_uptime_ms();
    bool            c3_link_warned    = false;

    const bool wdt_ok = wdt_subscribe_self("control_task");

    while (1) {
        if (wdt_ok) {
            (void)esp_task_wdt_reset();
        }

        // 1. Process incoming ESP-NOW packets from C3
        while (xQueueReceive(espnow_rx_queue, &rx_msg, 0) == pdTRUE) {
            uint32_t now_ms = get_uptime_ms();
            switch ((event_enum)rx_msg.pkt.event_type) {
                case ACK_PRESS:
                    ESP_LOGI(TAG, "[CTRL_INFO_001] C3 ACK_PRESS received (seq=%lu)",
                             (unsigned long)rx_msg.pkt.seq_id);
                    if (xSemaphoreTake(s_det_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
                        cry_detector_trigger_ack_silence(&s_detector, now_ms, CRYCARE_ACK_SILENCE_MS);
                        xSemaphoreGive(s_det_mutex);
                    }
                    (void)mqtt_app_publish_care_event(ACK_PRESS, rx_msg.pkt.seq_id, "c3_button");
                    break;

                case CARE_FEED:
                case CARE_DIAPER:
                    ESP_LOGI(TAG, "[CTRL_INFO_002] C3 care event=%u received (seq=%lu)",
                             (unsigned)rx_msg.pkt.event_type, (unsigned long)rx_msg.pkt.seq_id);
                    (void)mqtt_app_publish_care_event(
                        rx_msg.pkt.event_type, rx_msg.pkt.seq_id, "c3_button");
                    break;

                case PAIR_REQ: {
                    ESP_LOGI(TAG, "[CTRL_INFO_003] C3 PAIR_REQ from %02X:%02X:%02X:%02X:%02X:%02X",
                             rx_msg.src_mac[0], rx_msg.src_mac[1], rx_msg.src_mac[2],
                             rx_msg.src_mac[3], rx_msg.src_mac[4], rx_msg.src_mac[5]);
                    esp_err_t pair_ret = espnow_trans_update_peer_mac(rx_msg.src_mac);
                    if (pair_ret == ESP_OK) {
                        esp_err_t ack_ret = espnow_trans_send_event(PAIR_ACK);
                        if (ack_ret != ESP_OK) {
                            ESP_LOGW(TAG, "[CTRL_WARN_001] Failed to send PAIR_ACK: %s",
                                     esp_err_to_name(ack_ret));
                        }
                    } else {
                        ESP_LOGW(TAG, "[CTRL_WARN_005] Failed to pair C3 peer: %s",
                                 esp_err_to_name(pair_ret));
                    }
                    break;
                }

                case PING_CHAN:
                    ESP_LOGI(TAG, "[CTRL_INFO_007] C3 PING_CHAN probe (seq=%lu, c3_wifi=%u) -> replying PONG_CHAN",
                             (unsigned long)rx_msg.pkt.seq_id,
                             (unsigned)rx_msg.pkt.back_up[0]);
                    (void)espnow_trans_send_pong(rx_msg.pkt.seq_id);
                    break;

                default:
                    ESP_LOGD(TAG, "[CTRL_DBG_001] Ignored ESP-NOW evt=%u",
                             (unsigned)rx_msg.pkt.event_type);
                    break;
            }
        }

        // 2. Process incoming MQTT commands from App (crycare/s3/cmd)
        while (xQueueReceive(mqtt_cmd_queue, &cmd, 0) == pdTRUE) {
            uint32_t now_ms = get_uptime_ms();
            switch (cmd.type) {
                case CRYCARE_CMD_ACK:
                    ESP_LOGI(TAG, "[CTRL_INFO_004] MQTT remote ACK command received");
                    if (xSemaphoreTake(s_det_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
                        cry_detector_trigger_ack_silence(&s_detector, now_ms, CRYCARE_ACK_SILENCE_MS);
                        xSemaphoreGive(s_det_mutex);
                    }
                    if (espnow_trans_send_event(OFF_ACK) != ESP_OK) {
                        ESP_LOGW(TAG, "[CTRL_WARN_002] Failed to forward OFF_ACK to C3");
                    }
                    app_ack_seq++;
                    (void)mqtt_app_publish_care_event(OFF_ACK, app_ack_seq, "app_mqtt");
                    break;

                case CRYCARE_CMD_SET_THRESHOLD: {
                    bool updated = false;
                    if (xSemaphoreTake(s_det_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
                        updated = cry_detector_set_threshold(&s_detector, cmd.threshold_pct);
                        xSemaphoreGive(s_det_mutex);
                    }
                    if (updated) {
                        esp_err_t nvs_ret = crycare_nvs_save_threshold(cmd.threshold_pct);
                        ESP_LOGI(TAG, "[CTRL_INFO_005] Threshold set to %u%% (nvs=%s)",
                                 (unsigned)cmd.threshold_pct, esp_err_to_name(nvs_ret));
                    } else {
                        ESP_LOGW(TAG, "[CTRL_WARN_003] Rejected invalid threshold=%u%%",
                                 (unsigned)cmd.threshold_pct);
                    }
                    break;
                }

                case CRYCARE_CMD_PAIR_C3: {
                    ESP_LOGI(TAG, "[CTRL_INFO_006] MQTT PAIR_C3 MAC=%02X:%02X:%02X:%02X:%02X:%02X",
                             cmd.peer_mac[0], cmd.peer_mac[1], cmd.peer_mac[2],
                             cmd.peer_mac[3], cmd.peer_mac[4], cmd.peer_mac[5]);
                    esp_err_t pair_ret = espnow_trans_update_peer_mac(cmd.peer_mac);
                    if (pair_ret != ESP_OK) {
                        ESP_LOGW(TAG, "[CTRL_WARN_004] PAIR_C3 update returned %s",
                                 esp_err_to_name(pair_ret));
                    }
                    break;
                }

                default:
                    break;
            }
        }

        // 2b. Drain outbound MQTT alerts queued by Core 1 consume_task (WDT-safe)
        mqtt_alert_msg_t alert_msg;
        while (xQueueReceive(mqtt_alert_queue, &alert_msg, 0) == pdTRUE) {
            if (wdt_ok) {
                (void)esp_task_wdt_reset();
            }
            esp_err_t mqtt_ret = mqtt_app_publish_alert(
                alert_msg.conf_pct, alert_msg.dbfs, alert_msg.f0_hz, alert_msg.duty_cycle);
            if (mqtt_ret != ESP_OK) {
                ESP_LOGW(TAG, "[MQTT_WARN_TX] Alert publish skipped/offline (%s)",
                         esp_err_to_name(mqtt_ret));
            }
        }

        // 3. Periodic C3 keepalive heartbeat every 15s (enables C3 auto-channel resync)
        uint32_t now_ms = get_uptime_ms();
        if (espnow_trans_is_unicast() && (uint32_t)(now_ms - last_heartbeat_ms) >= 15000U) {
            last_heartbeat_ms = now_ms;
            (void)espnow_trans_send_event(HEARTBEAT);

            uint32_t fails = espnow_trans_get_consec_fail_count();
            if (fails >= 2U && !c3_link_warned) {
                c3_link_warned = true;
                ESP_LOGW(TAG, "[CTRL_WARN_C3_OFFLINE] C3 unreachable via ESP-NOW (fails=%lu)",
                         (unsigned long)fails);
            } else if (fails == 0U && c3_link_warned) {
                c3_link_warned = false;
                ESP_LOGI(TAG, "[CTRL_INFO_C3_ONLINE] C3 link recovered");
            }
        }

        // 4. Periodic health telemetry every CRYCARE_HEALTH_INTERVAL_MS (5 min)
        if ((uint32_t)(now_ms - last_health_ms) >= CRYCARE_HEALTH_INTERVAL_MS) {
            last_health_ms = now_ms;

            uint32_t free_heap  = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
            uint32_t free_psram = (uint32_t)heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
            int8_t   rssi       = wifi_sta_get_rssi();
            uint32_t wifi_reconn = wifi_sta_get_reconnect_count();
            uint32_t mqtt_fails  = mqtt_app_get_publish_fail_count();
            uint32_t dropped     = s_dropped_chunks;
            uint32_t uptime_s    = (uint32_t)(esp_timer_get_time() / 1000000LL);

            uint64_t ai_sum      = 0ULL;
            uint32_t ai_count    = 0U;
            uint32_t ai_max_ms   = 0U;
            uint32_t svc_max_ms  = 0U;
            uint32_t q_max_depth = 0U;
            portENTER_CRITICAL(&s_metrics_mux);
            ai_sum      = s_ai_latency_sum_ms;
            ai_count    = s_ai_count;
            ai_max_ms   = s_ai_max_ms;
            svc_max_ms  = s_svc_max_ms;
            q_max_depth = s_q_max_depth;
            portEXIT_CRITICAL(&s_metrics_mux);
            uint32_t ai_avg_ms = (ai_count > 0U) ? (uint32_t)(ai_sum / ai_count) : 0U;

            UBaseType_t prod_hwm = (s_produce_task_handle != NULL)
                                       ? uxTaskGetStackHighWaterMark(s_produce_task_handle) : 0U;
            UBaseType_t cons_hwm = (s_consume_task_handle != NULL)
                                       ? uxTaskGetStackHighWaterMark(s_consume_task_handle) : 0U;
            UBaseType_t ctrl_hwm = uxTaskGetStackHighWaterMark(NULL);

            ESP_LOGI(TAG,
                     "[HEALTH] heap=%luB psram=%luB rssi=%d wifi_reconn=%lu mqtt_fails=%lu "
                     "ai_avg=%lums ai_max=%lums svc_max=%lums ai_n=%lu q_max=%lu drop=%lu "
                     "up=%lus arena=%zuB hwm(p/c/k)=%u/%u/%u",
                     (unsigned long)free_heap,
                     (unsigned long)free_psram,
                     (int)rssi,
                     (unsigned long)wifi_reconn,
                     (unsigned long)mqtt_fails,
                     (unsigned long)ai_avg_ms,
                     (unsigned long)ai_max_ms,
                     (unsigned long)svc_max_ms,
                     (unsigned long)ai_count,
                     (unsigned long)q_max_depth,
                     (unsigned long)dropped,
                     (unsigned long)uptime_s,
                     ai_inference_get_arena_used_bytes(),
                     (unsigned)prod_hwm,
                     (unsigned)cons_hwm,
                     (unsigned)ctrl_hwm);

            (void)mqtt_app_publish_health(free_heap, free_psram, rssi, wifi_reconn,
                                          mqtt_fails, ai_avg_ms, ai_max_ms, svc_max_ms,
                                          ai_count, q_max_depth, dropped, uptime_s);
        }

        vTaskDelay(pdMS_TO_TICKS(100));
    }
}

void app_main(void) {
    // 0. Init NVS first & log comprehensive boot diagnostics
    esp_err_t nvs_err = crycare_nvs_init();
    if (nvs_err != ESP_OK) {
        ESP_LOGE(TAG, "[BOOT_ERR_001] NVS init failed: %s", esp_err_to_name(nvs_err));
    }

    esp_reset_reason_t rst = esp_reset_reason();
    ESP_LOGI(TAG,
             "[BOOT_INFO_001] CryCare S3 Listener fw=%s reset=%s(%d) "
             "free_sram=%zuB free_psram=%zuB nvs_erased=%s",
             CRYCARE_FW_VERSION,
             reset_reason_to_str(rst),
             (int)rst,
             heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
             crycare_nvs_was_erased() ? "true" : "false");

    // 1. Create inter-task queues and mutex before starting subsystems
    audio_queue      = xQueueCreate(AUDIO_QUEUE_DEPTH, sizeof(audio_chunk_t));
    espnow_rx_queue  = xQueueCreate(ESPNOW_RX_QUEUE_DEPTH, sizeof(espnow_rx_msg_t));
    mqtt_cmd_queue   = xQueueCreate(MQTT_CMD_QUEUE_DEPTH, sizeof(crycare_cmd_t));
    mqtt_alert_queue = xQueueCreateStatic(
        CRYCARE_MQTT_ALERT_QUEUE_DEPTH,
        sizeof(mqtt_alert_msg_t),
        s_mqtt_alert_queue_storage,
        &s_mqtt_alert_queue_struct);
    s_det_mutex      = xSemaphoreCreateMutex();

    if (audio_queue == NULL || espnow_rx_queue == NULL ||
        mqtt_cmd_queue == NULL || mqtt_alert_queue == NULL || s_det_mutex == NULL) {
        ESP_LOGE(TAG, "[BOOT_ERR_002] Failed to allocate FreeRTOS queues/mutex");
        return;
    }

    // 2. Initialize anti-false-positive cry detector (NVS threshold or calibrated default)
    uint8_t saved_thresh_pct = 0U;
    float base_thresh = CNN3_CRY_THRESHOLD;
    if (crycare_nvs_load_threshold(&saved_thresh_pct)) {
        base_thresh = (float)saved_thresh_pct / 100.0f;
        ESP_LOGI(TAG, "[BOOT_INFO_002] Loaded cry threshold from NVS: %u%%",
                 (unsigned)saved_thresh_pct);
    } else {
        ESP_LOGI(TAG, "[BOOT_INFO_002] Using default cry threshold: %u%%",
                 (unsigned)lroundf(base_thresh * 100.0f));
    }
    cry_detector_init(&s_detector, base_thresh);

    // 3. Initialize I2S microphone (retry until hardware responds)
    bool is_mic_ok = false;
    while (!is_mic_ok) {
        esp_err_t ret_init = i2s_mic_init();
        if (ret_init != ESP_OK) {
            ESP_LOGE(TAG, "[BOOT_ERR_003] I2S mic init failed (%s), retrying in 500ms",
                     esp_err_to_name(ret_init));
            vTaskDelay(pdMS_TO_TICKS(500));
        } else {
            is_mic_ok = true;
        }
    }

    // 4. Initialize shared Wi-Fi STA (NVS credentials first, dev fallback second)
    if (wifi_sta_init(CRYCARE_WIFI_SSID, CRYCARE_WIFI_PASS) != ESP_OK) {
        ESP_LOGE(TAG, "[BOOT_ERR_004] Failed to init Wi-Fi STA");
        return;
    }

    // 5. Initialize bidirectional ESP-NOW (NVS unicast peer or broadcast fallback)
    if (espnow_trans_init(espnow_rx_queue) != ESP_OK) {
        ESP_LOGE(TAG, "[BOOT_ERR_005] Failed to init ESP-NOW");
        return;
    }

    // 6. Initialize EMQX MQTT TLS 8883 client (offline-tolerant)
    if (mqtt_app_init(mqtt_cmd_queue) != ESP_OK) {
        ESP_LOGW(TAG, "[BOOT_WARN_001] MQTT init returned error; continuing with local ESP-NOW");
    }

    // 7. Initialize Acoustic DSP & TFLite Micro CNN3 inference engine
    if (acoustic_dsp_init() != ESP_OK) {
        ESP_LOGE(TAG, "[BOOT_ERR_006] Failed to init Acoustic DSP");
        return;
    }
    if (ai_inference_init() != ESP_OK) {
        ESP_LOGE(TAG, "[BOOT_ERR_007] Failed to init AI inference");
        return;
    }

    // 8. Launch FreeRTOS pipeline tasks (Core 0: I2S + Control/Health, Core 1: DSP + AI + TX)
    BaseType_t ok_prod = xTaskCreatePinnedToCore(
        produce_task, "produce", 4096, NULL, 5, &s_produce_task_handle, 0);
    BaseType_t ok_cons = xTaskCreatePinnedToCore(
        consume_task, "consume", 8192, NULL, 4, &s_consume_task_handle, 1);
    BaseType_t ok_ctrl = xTaskCreatePinnedToCore(
        control_task, "control", 4096, NULL, 3, &s_control_task_handle, 0);

    if (ok_prod != pdPASS || ok_cons != pdPASS || ok_ctrl != pdPASS) {
        ESP_LOGE(TAG, "[BOOT_ERR_008] Task creation failed (prod=%d cons=%d ctrl=%d)",
                 (int)ok_prod, (int)ok_cons, (int)ok_ctrl);
        return;
    }

    ESP_LOGI(TAG, "[BOOT_INFO_003] CryCare S3 pipeline started (arena=%zuB, unicast=%s)",
             ai_inference_get_arena_used_bytes(),
             espnow_trans_is_unicast() ? "true" : "false");
}
