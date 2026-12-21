#include "mqtt_app.h"
#include "crycare_config.h"
#include "crycare_protocols.h"
#include "crycare_logic.h"
#include "wifi_sta.h"

#include <stdio.h>
#include <string.h>
#include <esp_log.h>
#include <mqtt_client.h>

static const char *TAG = "MQTT_APP";

// Embedded EMQX Cloud root CA certificate in Flash (EMBED_TXTFILES)
extern const uint8_t emqxsl_ca_crt_start[] asm("_binary_emqxsl_ca_crt_start");
extern const uint8_t emqxsl_ca_crt_end[]   asm("_binary_emqxsl_ca_crt_end");

static esp_mqtt_client_handle_t s_client              = NULL;
static QueueHandle_t            s_cmd_queue           = NULL;
static volatile bool            s_mqtt_connected      = false;
static uint32_t                 s_mqtt_pub_fail_count = 0U;
static uint32_t                 s_mqtt_seq            = 0U;
static portMUX_TYPE             s_mqtt_mux            = portMUX_INITIALIZER_UNLOCKED;

static void increment_pub_fail_count(void) {
    portENTER_CRITICAL(&s_mqtt_mux);
    s_mqtt_pub_fail_count++;
    portEXIT_CRITICAL(&s_mqtt_mux);
}

static const char *care_event_to_str(uint8_t event_type) {
    switch ((event_enum)event_type) {
        case ACK_PRESS:
        case OFF_ACK:
            return "ACK";
        case CARE_FEED:
            return "FEED";
        case CARE_DIAPER:
            return "DIAPER";
        default:
            return "UNKNOWN";
    }
}

static void mqtt_event_handler(void *handler_args,
                               esp_event_base_t base,
                               int32_t event_id,
                               void *event_data) {
    (void)handler_args;
    (void)base;
    esp_mqtt_event_handle_t event = (esp_mqtt_event_handle_t)event_data;
    if (event == NULL) {
        return;
    }

    switch ((esp_mqtt_event_id_t)event_id) {
        case MQTT_EVENT_CONNECTED: {
            s_mqtt_connected = true;
            ESP_LOGI(TAG, "[MQTT_INFO_001] Connected to EMQX TLS 8883 broker");

            const char *online_msg = "{\"status\":\"online\",\"fw\":\"" CRYCARE_FW_VERSION "\"}";
            int pub_id = esp_mqtt_client_publish(
                event->client, CRYCARE_MQTT_TOPIC_STATUS, online_msg, 0, 1, 1);
            if (pub_id < 0) {
                increment_pub_fail_count();
                ESP_LOGW(TAG, "[MQTT_WARN_004] Failed to publish online status");
            }

            int sub_id = esp_mqtt_client_subscribe(event->client, CRYCARE_MQTT_TOPIC_CMD, 1);
            if (sub_id < 0) {
                ESP_LOGE(TAG, "[MQTT_ERR_002] Failed to subscribe %s", CRYCARE_MQTT_TOPIC_CMD);
            } else {
                ESP_LOGI(TAG, "[MQTT_INFO_002] Subscribed %s (msg_id=%d)",
                         CRYCARE_MQTT_TOPIC_CMD, sub_id);
            }
            break;
        }

        case MQTT_EVENT_DISCONNECTED:
            s_mqtt_connected = false;
            ESP_LOGW(TAG, "[MQTT_WARN_005] Disconnected from EMQX broker");
            break;

        case MQTT_EVENT_PUBLISHED:
            ESP_LOGD(TAG, "[MQTT_INFO_003] QoS1 ACK msg_id=%d", event->msg_id);
            break;

        case MQTT_EVENT_DATA: {
            size_t cmd_topic_len = strlen(CRYCARE_MQTT_TOPIC_CMD);
            if (event->topic != NULL &&
                event->topic_len == (int)cmd_topic_len &&
                strncmp(event->topic, CRYCARE_MQTT_TOPIC_CMD, cmd_topic_len) == 0) {
                crycare_cmd_t cmd;
                memset(&cmd, 0, sizeof(cmd));

                bool valid_frame = (event->data != NULL &&
                                    event->current_data_offset == 0 &&
                                    event->data_len > 0 &&
                                    event->total_data_len == event->data_len &&
                                    event->data_len <= (int)CRYCARE_CMD_MAX_PAYLOAD_LEN);

                if (valid_frame &&
                    crycare_parse_cmd_json(event->data, (size_t)event->data_len, &cmd)) {
                    if (s_cmd_queue != NULL) {
                        if (xQueueSend(s_cmd_queue, &cmd, 0) != pdTRUE) {
                            ESP_LOGW(TAG, "[MQTT_WARN_003] Command queue full, dropped cmd=%d",
                                     (int)cmd.type);
                        }
                    }
                } else {
                    ESP_LOGW(TAG, "[MQTT_WARN_002] Invalid/oversized cmd payload (len=%d total=%d)",
                             event->data_len, event->total_data_len);
                }
            }
            break;
        }

        case MQTT_EVENT_ERROR:
            ESP_LOGE(TAG, "[MQTT_ERR_003] MQTT_EVENT_ERROR");
            if (event->error_handle != NULL &&
                event->error_handle->error_type == MQTT_ERROR_TYPE_TCP_TRANSPORT) {
                ESP_LOGE(TAG, "[MQTT_ERR_004] TLS/TCP error: esp_tls=%d stack=%d errno=%d",
                         event->error_handle->esp_tls_last_esp_err,
                         event->error_handle->esp_tls_stack_err,
                         event->error_handle->esp_transport_sock_errno);
            }
            break;

        default:
            break;
    }
}

esp_err_t mqtt_app_init(QueueHandle_t cmd_queue) {
    s_cmd_queue = cmd_queue;
    if (s_client != NULL) {
        return ESP_OK;
    }

    if (strncmp(CRYCARE_MQTT_PASS, "YOUR_", 5U) == 0) {
        ESP_LOGW(TAG, "[MQTT_WARN_001] Placeholder MQTT password detected; "
                      "skipping broker start and continuing in local ESP-NOW mode");
        return ESP_OK;
    }

    if (wifi_sta_needs_provisioning()) {
        ESP_LOGW(TAG, "[MQTT_WARN_001] Wi-Fi provisioning pending; "
                      "starting MQTT client in offline-tolerant mode");
    }

    esp_mqtt_client_config_t mqtt_cfg = {
        .broker = {
            .address.uri = CRYCARE_MQTT_URI,
            .verification.certificate = (const char *)emqxsl_ca_crt_start,
        },
        .credentials = {
            .client_id = CRYCARE_MQTT_CLIENT_ID,
            .username = CRYCARE_MQTT_USER,
            .authentication.password = CRYCARE_MQTT_PASS,
        },
        .session = {
            .last_will = {
                .topic = CRYCARE_MQTT_TOPIC_STATUS,
                .msg = "{\"status\":\"offline\",\"fw\":\"" CRYCARE_FW_VERSION "\"}",
                .qos = 1,
                .retain = 1,
            },
        },
    };

    s_client = esp_mqtt_client_init(&mqtt_cfg);
    if (s_client == NULL) {
        ESP_LOGE(TAG, "[MQTT_ERR_001] Failed to initialize MQTT client");
        return ESP_FAIL;
    }

    esp_err_t err = esp_mqtt_client_register_event(
        s_client, ESP_EVENT_ANY_ID, mqtt_event_handler, NULL);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "[MQTT_ERR_005] Failed to register MQTT event handler: %s",
                 esp_err_to_name(err));
        (void)esp_mqtt_client_destroy(s_client);
        s_client = NULL;
        return err;
    }

    err = esp_mqtt_client_start(s_client);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "[MQTT_ERR_012] Failed to start MQTT client: %s", esp_err_to_name(err));
        (void)esp_mqtt_client_destroy(s_client);
        s_client = NULL;
        return err;
    }

    return ESP_OK;
}

bool mqtt_app_is_connected(void) {
    return s_mqtt_connected;
}

esp_err_t mqtt_app_publish_alert(uint8_t conf, int8_t dbfs, uint16_t f0_hz, uint8_t duty_cycle) {
    if (s_client == NULL || !s_mqtt_connected) {
        increment_pub_fail_count();
        return ESP_ERR_INVALID_STATE;
    }

    char payload[160];
    portENTER_CRITICAL(&s_mqtt_mux);
    uint32_t seq = ++s_mqtt_seq;
    portEXIT_CRITICAL(&s_mqtt_mux);

    int n = snprintf(payload, sizeof(payload),
                     "{\"event\":\"CRY\",\"conf\":%u,\"dbfs\":%d,\"f0_hz\":%u,\"duty_cycle\":%u,\"seq_id\":%lu}",
                     (unsigned)conf, (int)dbfs, (unsigned)f0_hz,
                     (unsigned)duty_cycle, (unsigned long)seq);
    if (n <= 0 || (size_t)n >= sizeof(payload)) {
        increment_pub_fail_count();
        ESP_LOGE(TAG, "[MQTT_ERR_006] Alert JSON format overflow");
        return ESP_ERR_INVALID_SIZE;
    }

    int msg_id = esp_mqtt_client_publish(s_client, CRYCARE_MQTT_TOPIC_ALERT, payload, n, 1, 0);
    if (msg_id < 0) {
        increment_pub_fail_count();
        ESP_LOGE(TAG, "[MQTT_ERR_007] Failed to enqueue alert publish");
        return ESP_FAIL;
    }

    ESP_LOGI(TAG, "[MQTT_INFO_004] Alert queued msg_id=%d: %s", msg_id, payload);
    return ESP_OK;
}

esp_err_t mqtt_app_publish_care_event(uint8_t event_type, uint32_t seq_id, const char *source) {
    if (s_client == NULL || !s_mqtt_connected) {
        increment_pub_fail_count();
        return ESP_ERR_INVALID_STATE;
    }

    const char *evt_str = care_event_to_str(event_type);
    const char *src_str = (source != NULL && source[0] != '\0') ? source : "unknown";

    char payload[160];
    int n = snprintf(payload, sizeof(payload),
                     "{\"event\":\"%s\",\"source\":\"%s\",\"seq_id\":%lu}",
                     evt_str, src_str, (unsigned long)seq_id);
    if (n <= 0 || (size_t)n >= sizeof(payload)) {
        increment_pub_fail_count();
        ESP_LOGE(TAG, "[MQTT_ERR_008] Care event JSON format overflow");
        return ESP_ERR_INVALID_SIZE;
    }

    int msg_id = esp_mqtt_client_publish(s_client, CRYCARE_MQTT_TOPIC_CARE, payload, n, 1, 0);
    if (msg_id < 0) {
        increment_pub_fail_count();
        ESP_LOGE(TAG, "[MQTT_ERR_009] Failed to enqueue care event publish");
        return ESP_FAIL;
    }

    ESP_LOGI(TAG, "[MQTT_INFO_005] Care event queued msg_id=%d: %s", msg_id, payload);
    return ESP_OK;
}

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
                                  uint32_t uptime_s) {
    if (s_client == NULL || !s_mqtt_connected) {
        increment_pub_fail_count();
        return ESP_ERR_INVALID_STATE;
    }

    char payload[384];
    int n = snprintf(payload, sizeof(payload),
                     "{\"free_heap\":%lu,\"free_psram\":%lu,\"rssi\":%d,\"wifi_reconn\":%lu,"
                     "\"mqtt_fails\":%lu,\"ai_avg_ms\":%lu,\"ai_max_ms\":%lu,\"svc_max_ms\":%lu,"
                     "\"ai_count\":%lu,\"q_max_depth\":%lu,\"dropped_chunks\":%lu,\"uptime_s\":%lu}",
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
                     (unsigned long)dropped_chunks,
                     (unsigned long)uptime_s);
    if (n <= 0 || (size_t)n >= sizeof(payload)) {
        increment_pub_fail_count();
        ESP_LOGE(TAG, "[MQTT_ERR_010] Health JSON format overflow");
        return ESP_ERR_INVALID_SIZE;
    }

    int msg_id = esp_mqtt_client_publish(s_client, CRYCARE_MQTT_TOPIC_HEALTH, payload, n, 0, 0);
    if (msg_id < 0) {
        increment_pub_fail_count();
        ESP_LOGE(TAG, "[MQTT_ERR_011] Failed to enqueue health publish");
        return ESP_FAIL;
    }

    ESP_LOGI(TAG, "[MQTT_INFO_006] Health published msg_id=%d", msg_id);
    return ESP_OK;
}

uint32_t mqtt_app_get_publish_fail_count(void) {
    uint32_t fails = 0U;
    portENTER_CRITICAL(&s_mqtt_mux);
    fails = s_mqtt_pub_fail_count;
    portEXIT_CRITICAL(&s_mqtt_mux);
    return fails;
}
