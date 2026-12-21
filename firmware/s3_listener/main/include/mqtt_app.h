#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <esp_err.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include "crycare_logic.h"

#ifdef __cplusplus
extern "C" {
#endif

// Initialize MQTT TLS 8883 client (embedded EMQX CA cert) and bind command queue (crycare_cmd_t items)
esp_err_t mqtt_app_init(QueueHandle_t cmd_queue);

// Return true if MQTT broker session is currently active
bool mqtt_app_is_connected(void);

// Publish cry alert JSON to crycare/s3/alert (QoS 1, Retain 0)
esp_err_t mqtt_app_publish_alert(uint8_t conf, int8_t dbfs, uint16_t f0_hz, uint8_t duty_cycle);

// Publish care/ACK event JSON to crycare/c3/care (QoS 1, Retain 0)
esp_err_t mqtt_app_publish_care_event(uint8_t event_type, uint32_t seq_id, const char *source);

// Publish periodic health telemetry JSON to crycare/s3/health (QoS 0, Retain 0)
esp_err_t mqtt_app_publish_health(uint32_t free_heap,
                                  uint32_t free_psram,
                                  int8_t rssi,
                                  uint32_t wifi_reconn,
                                  uint32_t mqtt_fails,
                                  uint32_t ai_avg_ms,
                                  uint32_t ai_max_ms,
                                  uint32_t svc_max_ms,
                                  uint32_t ai_count,
                                  uint32_t q_max_depth,
                                  uint32_t dropped_chunks,
                                  uint32_t uptime_s);

// Return cumulative count of failed MQTT publish attempts
uint32_t mqtt_app_get_publish_fail_count(void);

#ifdef __cplusplus
}
#endif
