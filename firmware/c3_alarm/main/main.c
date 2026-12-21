#include "audio_alert.h"
#include "button_ctrl.h"
#include "buzzer_volume.h"
#include "receive_from_s3.h"

#include "crycare_config.h"
#include "crycare_logic.h"
#include "crycare_protocols.h"
#include "wifi_sta.h"

#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_system.h>
#include <esp_task_wdt.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>
#include <stdbool.h>
#include <stdint.h>

#define TAG "C3_MAIN"

#define RX_QUEUE_DEPTH          8U
#define BTN_QUEUE_DEPTH         8U
#define MAIN_LOOP_PERIOD_MS     20U
#define LED_BLINK_SOFT_MS       500U
#define LED_BLINK_ESCALATED_MS  150U

// Static FreeRTOS queue storage (ZERO dynamic allocation)
static StaticQueue_t    s_rx_queue_struct;
static uint8_t          s_rx_queue_storage[RX_QUEUE_DEPTH * sizeof(crycare_packet_t)];

static StaticQueue_t    s_btn_queue_struct;
static uint8_t          s_btn_queue_storage[BTN_QUEUE_DEPTH * sizeof(c3_btn_event_t)];

static const char *reset_reason_to_str(esp_reset_reason_t reason) {
    switch (reason) {
        case ESP_RST_POWERON:   return "POWERON";
        case ESP_RST_EXT:       return "EXT_PIN";
        case ESP_RST_SW:        return "SW_RESET";
        case ESP_RST_PANIC:     return "PANIC";
        case ESP_RST_INT_WDT:   return "INT_WDT";
        case ESP_RST_TASK_WDT:  return "TASK_WDT";
        case ESP_RST_WDT:       return "OTHER_WDT";
        case ESP_RST_DEEPSLEEP: return "DEEPSLEEP";
        case ESP_RST_BROWNOUT:  return "BROWNOUT";
        case ESP_RST_SDIO:      return "SDIO";
        case ESP_RST_USB:       return "USB";
        case ESP_RST_JTAG:      return "JTAG";
        case ESP_RST_EFUSE:     return "EFUSE";
        case ESP_RST_PWR_GLITCH:return "PWR_GLITCH";
        case ESP_RST_CPU_LOCKUP:return "CPU_LOCKUP";
        case ESP_RST_UNKNOWN:
        default:                return "UNKNOWN";
    }
}

static uint32_t get_uptime_ms(void) {
    return (uint32_t)(esp_timer_get_time() / 1000ULL);
}

static void log_boot_diagnostics(void) {
    esp_reset_reason_t reason   = esp_reset_reason();
    size_t free_internal        = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t min_free_internal    = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);

    ESP_LOGI(TAG, "============================================================");
    ESP_LOGI(TAG, "CryCare C3 Alarm Node | FW v%s", CRYCARE_FW_VERSION);
    ESP_LOGI(TAG, "Reset reason : %s (%d)", reset_reason_to_str(reason), (int)reason);
    ESP_LOGI(TAG, "Internal heap: free=%u B, min_free=%u B",
             (unsigned)free_internal, (unsigned)min_free_internal);
#if C3_AUDIO_USE_MAX98357A
    ESP_LOGI(TAG, "Audio backend: MAX98357A I2S (BCLK=%d, LRC=%d, DIN=%d, VIN=5V)",
             C3_I2S_BCLK_GPIO, C3_I2S_LRC_GPIO, C3_I2S_DIN_GPIO);
#else
    ESP_LOGI(TAG, "Audio backend: BUZZER PWM (GPIO=%d, %u Hz)",
             C3_BUZZER_GPIO, (unsigned)C3_BUZZER_DEFAULT_HZ);
#endif
    ESP_LOGI(TAG, "Buttons/LED  : ACK=GPIO%d, FEED=GPIO%d, DIAPER=GPIO%d, LED=GPIO%d (active_%s)",
             C3_BTN_ACK_GPIO, C3_BTN_FEED_GPIO, C3_BTN_DIAPER_GPIO, C3_LED_ACK_GPIO,
             C3_LED_ACK_ACTIVE_LOW ? "LOW" : "HIGH");
    ESP_LOGI(TAG, "Alarm timing : SOFT->ESCALATED=%us, AUTO_TIMEOUT=%us",
             (unsigned)(CRYCARE_ALARM_ESCALATION_MS / 1000U),
             (unsigned)(CRYCARE_ALARM_AUTO_TIMEOUT_MS / 1000U));
    ESP_LOGI(TAG, "============================================================");

    if (reason == ESP_RST_BROWNOUT) {
        ESP_LOGW(TAG, "WARNING: Previous reset was BROWNOUT! Verify 5V supply & decoupling cap.");
    }
}

void app_main(void) {
    // 1. Boot diagnostics
    log_boot_diagnostics();

    // 2. Connect Wi-Fi STA (NVS-first credentials + automatic backoff) to sync ESP-NOW radio channel
    esp_err_t ret = wifi_sta_init(CRYCARE_WIFI_SSID, CRYCARE_WIFI_PASS);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "wifi_sta_init failed: %s", esp_err_to_name(ret));
        return;
    }

    // 3. Create static queues for ESP-NOW RX packets and caregiver button events
    QueueHandle_t rx_queue = xQueueCreateStatic(
        RX_QUEUE_DEPTH,
        sizeof(crycare_packet_t),
        s_rx_queue_storage,
        &s_rx_queue_struct
    );
    QueueHandle_t btn_queue = xQueueCreateStatic(
        BTN_QUEUE_DEPTH,
        sizeof(c3_btn_event_t),
        s_btn_queue_storage,
        &s_btn_queue_struct
    );
    if (rx_queue == NULL || btn_queue == NULL) {
        ESP_LOGE(TAG, "Failed to create static queues");
        return;
    }

    // 4. Initialize Bidirectional ESP-NOW, Audio Backend, and Caregiver Buttons/LED
    ret = receive_from_s3_init(rx_queue);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "receive_from_s3_init failed: %s", esp_err_to_name(ret));
        return;
    }

    ret = audio_alert_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "audio_alert_init failed: %s", esp_err_to_name(ret));
        return;
    }

    ret = button_ctrl_init(btn_queue);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "button_ctrl_init failed: %s", esp_err_to_name(ret));
        return;
    }

    // 5. Initialize Escalating Alarm FSM (60s SOFT 50% -> ESCALATED 100%, 180s auto-timeout)
    alarm_fsm_t fsm;
    alarm_fsm_init(&fsm, CRYCARE_ALARM_ESCALATION_MS, CRYCARE_ALARM_AUTO_TIMEOUT_MS);

    // 6. Subscribe app_main to Task Watchdog Timer (handle already-subscribed safely)
    bool wdt_subscribed = false;
    esp_err_t wdt_status = esp_task_wdt_status(NULL);
    if (wdt_status == ESP_OK) {
        wdt_subscribed = true;
    } else if (wdt_status == ESP_ERR_NOT_FOUND) {
        esp_err_t wdt_ret = esp_task_wdt_add(NULL);
        wdt_subscribed = (wdt_ret == ESP_OK);
        if (!wdt_subscribed) {
            ESP_LOGW(TAG, "TWDT subscribe skipped for app_main: %s", esp_err_to_name(wdt_ret));
        }
    } else {
        ESP_LOGW(TAG, "TWDT unavailable for app_main: %s", esp_err_to_name(wdt_status));
    }

    ESP_LOGI(TAG, "C3 Alarm Node ready (free heap=%u B)",
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));

    alarm_state_t last_driven_state = ALARM_STATE_IDLE;
    crycare_packet_t pkt = {0};
    c3_btn_event_t btn_evt = BTN_EVT_ACK_SHORT;
    uint32_t last_s3_rx_ms = get_uptime_ms();
    uint32_t last_sweep_ms = 0U;

    // 7. Non-blocking 20ms main control loop
    while (1) {
        if (wdt_subscribed) {
            (void)esp_task_wdt_reset();
        }

        uint32_t now_ms = get_uptime_ms();

        // 7a. Drain ESP-NOW RX queue (non-blocking)
        while (xQueueReceive(rx_queue, &pkt, 0) == pdTRUE) {
            last_s3_rx_ms = now_ms;
            switch ((event_enum)pkt.event_type) {
                case CRY: {
                    ESP_LOGW(TAG, "RX CRY from S3 (conf=%u%%, dbfs=%d, f0=%uHz, duty=%u%%, seq=%lu)",
                             (unsigned)pkt.conf, (int)pkt.dbfs, (unsigned)pkt.f0_hz,
                             (unsigned)pkt.duty_cycle, (unsigned long)pkt.seq_id);
                    alarm_state_t before = fsm.state;
                    alarm_state_t after  = alarm_fsm_on_cry(&fsm, now_ms);
                    if (before == ALARM_STATE_IDLE && after == ALARM_STATE_SOFT) {
                        ESP_LOGW(TAG, "Alarm FSM: IDLE -> SOFT (50%%)");
                    }
                    break;
                }
                case OFF_ACK: {
                    ESP_LOGI(TAG, "RX OFF_ACK from S3/App (seq=%lu) -> silencing alarm",
                             (unsigned long)pkt.seq_id);
                    (void)alarm_fsm_on_ack(&fsm);
                    audio_alert_stop();
                    button_ctrl_set_ack_led(false);
                    break;
                }
                case PAIR_ACK: {
                    ESP_LOGI(TAG, "RX PAIR_ACK from S3 (seq=%lu) -> committing paired MAC",
                             (unsigned long)pkt.seq_id);
                    (void)c3_espnow_commit_pending_pair();
                    if (fsm.state == ALARM_STATE_IDLE) {
                        audio_alert_play_beep(1600U, 80U, 40U);
                    }
                    break;
                }
                case HEARTBEAT:
                    ESP_LOGD(TAG, "RX HEARTBEAT from S3 (seq=%lu)", (unsigned long)pkt.seq_id);
                    break;

                case PONG_CHAN:
                    ESP_LOGD(TAG, "RX PONG_CHAN from S3 (seq=%lu, echo=%lu)",
                             (unsigned long)pkt.seq_id,
                             (unsigned long)crycare_packet_get_u32_aux(&pkt));
                    break;

                default:
                    ESP_LOGD(TAG, "RX unhandled event=%u seq=%lu",
                             (unsigned)pkt.event_type, (unsigned long)pkt.seq_id);
                    break;
            }
        }

        // 7b. Drain Caregiver Button event queue (non-blocking)
        while (xQueueReceive(btn_queue, &btn_evt, 0) == pdTRUE) {
            switch (btn_evt) {
                case BTN_EVT_ACK_SHORT:
                    ESP_LOGI(TAG, "BTN ACK short -> silence alarm & send ACK_PRESS to S3");
                    (void)alarm_fsm_on_ack(&fsm);
                    audio_alert_stop();
                    button_ctrl_set_ack_led(false);
                    audio_alert_play_beep(1200U, 70U, 40U);
                    (void)c3_espnow_send_event(ACK_PRESS);
                    break;

                case BTN_EVT_ACK_LONG:
                    ESP_LOGI(TAG, "BTN ACK long (>=2.5s) -> self-test chime & PAIR_REQ broadcast");
                    (void)alarm_fsm_on_ack(&fsm);
                    audio_alert_stop();
                    button_ctrl_set_ack_led(true);
                    audio_alert_play_beep(880U, 70U, 45U);
                    vTaskDelay(pdMS_TO_TICKS(60));
                    audio_alert_play_beep(1320U, 70U, 45U);
                    button_ctrl_set_ack_led(false);
                    (void)c3_espnow_send_event(PAIR_REQ);
                    break;

                case BTN_EVT_FEED_SHORT:
                    ESP_LOGI(TAG, "BTN FEED -> confirmation beep & send CARE_FEED to S3");
                    audio_alert_play_beep(1000U, 70U, 40U);
                    (void)c3_espnow_send_event(CARE_FEED);
                    break;

                case BTN_EVT_DIAPER_SHORT:
                    ESP_LOGI(TAG, "BTN DIAPER -> confirmation beep & send CARE_DIAPER to S3");
                    audio_alert_play_beep(1400U, 70U, 40U);
                    (void)c3_espnow_send_event(CARE_DIAPER);
                    break;

                default:
                    break;
            }
        }

        // 7c. Self-healing ESP-NOW Active Channel Sweep when offline from Router or S3 link stale
        if (!wifi_sta_is_connected() &&
            c3_espnow_is_unicast() &&
            fsm.state == ALARM_STATE_IDLE &&
            (uint32_t)(now_ms - last_s3_rx_ms) >= 35000U &&
            (uint32_t)(now_ms - last_sweep_ms) >= 15000U) {
            last_sweep_ms = now_ms;
            wifi_sta_pause_reconnect(true);
            uint8_t locked_ch = 0U;
            if (c3_espnow_sweep_channel(&locked_ch, wdt_subscribed)) {
                last_s3_rx_ms = get_uptime_ms();
            } else {
                wifi_sta_pause_reconnect(false);
            }
        }

        // 7d. Tick Escalating Alarm FSM and log transitions
        now_ms = get_uptime_ms();
        alarm_state_t prev_state = fsm.state;
        alarm_state_t cur_state  = alarm_fsm_tick(&fsm, now_ms);

        if (prev_state == ALARM_STATE_SOFT && cur_state == ALARM_STATE_ESCALATED) {
            ESP_LOGW(TAG, "Alarm FSM: SOFT -> ESCALATED (100%%) after %us!",
                     (unsigned)(CRYCARE_ALARM_ESCALATION_MS / 1000U));
        } else if (prev_state != ALARM_STATE_IDLE && cur_state == ALARM_STATE_IDLE) {
            ESP_LOGW(TAG, "Alarm FSM: auto-timeout (%us) -> IDLE",
                     (unsigned)(CRYCARE_ALARM_AUTO_TIMEOUT_MS / 1000U));
        }

        // 7d. Drive Audio Alert & ACK LED according to FSM state
        if (cur_state == ALARM_STATE_IDLE) {
            if (last_driven_state != ALARM_STATE_IDLE) {
                audio_alert_stop();
            }
            button_ctrl_set_ack_led(false);
            last_driven_state = cur_state;
            vTaskDelay(pdMS_TO_TICKS(MAIN_LOOP_PERIOD_MS));
        } else {
            const bool     escalated  = (cur_state == ALARM_STATE_ESCALATED);
            const uint8_t  vol_pct    = alarm_fsm_get_volume_pct(&fsm);
            const uint32_t elapsed_ms = (uint32_t)(now_ms - fsm.start_ms);

            const uint32_t blink_ms = escalated ? LED_BLINK_ESCALATED_MS : LED_BLINK_SOFT_MS;
            const bool     led_on   = (((elapsed_ms / blink_ms) % 2U) == 0U);
            button_ctrl_set_ack_led(led_on);

            const int64_t step_start_us = esp_timer_get_time();
            audio_alert_alarm_step(vol_pct, escalated, elapsed_ms);
            const int64_t step_ms = (esp_timer_get_time() - step_start_us) / 1000LL;

            last_driven_state = cur_state;

            if (step_ms < 15LL) {
                uint32_t rem_ms = (uint32_t)(MAIN_LOOP_PERIOD_MS - step_ms);
                if (rem_ms < 10U) {
                    rem_ms = 10U;
                }
                vTaskDelay(pdMS_TO_TICKS(rem_ms));
            } else {
                // I2S DMA write already blocked ~20ms (allowing IDLE task to run)
                taskYIELD();
            }
        }
    }
}
