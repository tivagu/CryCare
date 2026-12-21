#include "wifi_sta.h"
#include "crycare_config.h"
#include "crycare_nvs.h"

#include <esp_event.h>
#include <esp_log.h>
#include <esp_netif.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/event_groups.h>
#include <string.h>

#define TAG "WIFI_STA"

#define WIFI_CONNECTED_BIT             BIT0
#define WIFI_FAST_RETRY_LIMIT          5U
#define WIFI_FAST_RETRY_DELAY_US       (2ULL * 1000000ULL)
#define WIFI_SLOW_RETRY_DELAY_US       (30ULL * 1000000ULL)

static StaticEventGroup_t s_wifi_event_group_buf;
static EventGroupHandle_t s_wifi_event_group      = NULL;
static esp_timer_handle_t s_reconnect_timer       = NULL;
static portMUX_TYPE       s_state_mux             = portMUX_INITIALIZER_UNLOCKED;

static bool     s_wifi_initialized       = false;
static bool     s_has_valid_credentials  = false;
static bool     s_needs_provisioning     = false;
static bool     s_reconnect_paused       = false;
static uint32_t s_reconnect_count        = 0U;
static uint32_t s_consec_failures        = 0U;
static int64_t  s_disconnected_since_us  = 0;

static bool is_placeholder_or_empty_ssid(const char *ssid) {
    if (ssid == NULL || ssid[0] == '\0') {
        return true;
    }
    return (strncmp(ssid, "YOUR_", 5U) == 0);
}

static void reconnect_timer_cb(void *arg) {
    (void)arg;
    bool should_connect = false;
    bool paused = false;
    portENTER_CRITICAL(&s_state_mux);
    should_connect = s_has_valid_credentials;
    paused         = s_reconnect_paused;
    portEXIT_CRITICAL(&s_state_mux);

    if (!should_connect || paused || wifi_sta_is_connected()) {
        return;
    }

    esp_err_t err = esp_wifi_connect();
    if (err != ESP_OK && err != ESP_ERR_WIFI_CONN) {
        ESP_LOGW(TAG, "Delayed esp_wifi_connect returned: %s", esp_err_to_name(err));
    }
}

static void wifi_event_handler(void *arg,
                               esp_event_base_t event_base,
                               int32_t event_id,
                               void *event_data) {
    (void)arg;

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        bool should_connect = false;
        portENTER_CRITICAL(&s_state_mux);
        should_connect = s_has_valid_credentials;
        portEXIT_CRITICAL(&s_state_mux);

        if (should_connect) {
            esp_err_t err = esp_wifi_connect();
            if (err != ESP_OK) {
                ESP_LOGE(TAG, "esp_wifi_connect failed: %s", esp_err_to_name(err));
            }
        }
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        const wifi_event_sta_disconnected_t *disc =
            (const wifi_event_sta_disconnected_t *)event_data;
        uint8_t disc_reason = (disc != NULL) ? disc->reason : 0U;

        if (s_wifi_event_group != NULL) {
            xEventGroupClearBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        }

        bool should_connect = false;
        uint32_t failures = 0U;
        bool entered_provisioning = false;

        portENTER_CRITICAL(&s_state_mux);
        should_connect = s_has_valid_credentials;
        if (should_connect) {
            s_reconnect_count++;
            s_consec_failures++;
            failures = s_consec_failures;
            if (s_disconnected_since_us == 0) {
                s_disconnected_since_us = esp_timer_get_time();
            }
            if (s_consec_failures > WIFI_FAST_RETRY_LIMIT && !s_needs_provisioning) {
                s_needs_provisioning = true;
                entered_provisioning = true;
            }
        }
        portEXIT_CRITICAL(&s_state_mux);

        if (!should_connect) {
            return;
        }

        if (entered_provisioning) {
            ESP_LOGW(TAG, "WIFI_WARN_002: Auto-provisioning ready after %lu consecutive failures; "
                          "backing off reconnect to 30s to keep ESP-NOW channel stable",
                     (unsigned long)failures);
        }

        uint64_t retry_delay_us = (failures <= WIFI_FAST_RETRY_LIMIT)
                                      ? WIFI_FAST_RETRY_DELAY_US
                                      : WIFI_SLOW_RETRY_DELAY_US;

        ESP_LOGW(TAG, "Wi-Fi disconnected (reason=%u, failures=%lu), scheduling retry in %lus",
                 (unsigned)disc_reason,
                 (unsigned long)failures,
                 (unsigned long)(retry_delay_us / 1000000ULL));

        if (s_reconnect_timer != NULL) {
            (void)esp_timer_stop(s_reconnect_timer);
            esp_err_t t_err = esp_timer_start_once(s_reconnect_timer, retry_delay_us);
            if (t_err != ESP_OK) {
                ESP_LOGE(TAG, "Failed to start reconnect timer: %s", esp_err_to_name(t_err));
            }
        }
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        if (s_reconnect_timer != NULL) {
            (void)esp_timer_stop(s_reconnect_timer);
        }

        portENTER_CRITICAL(&s_state_mux);
        s_consec_failures       = 0U;
        s_needs_provisioning    = false;
        s_disconnected_since_us = 0;
        portEXIT_CRITICAL(&s_state_mux);

        if (event != NULL) {
            ESP_LOGI(TAG, "Got IP: " IPSTR, IP2STR(&event->ip_info.ip));
        }
        if (s_wifi_event_group != NULL) {
            xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        }
    }
}

esp_err_t wifi_sta_init(const char *fallback_ssid, const char *fallback_password) {
    if (s_wifi_initialized) {
        return ESP_OK;
    }

    // 1. Initialize NVS via shared CryCare NVS layer
    esp_err_t ret = crycare_nvs_init();
    if (ret != ESP_OK) {
        return ret;
    }

    // 2. Load Wi-Fi credentials from NVS first; fall back to dev placeholders only if missing
    char ssid_buf[33] = {0};
    char pass_buf[65] = {0};
    bool loaded_from_nvs = crycare_nvs_load_wifi(ssid_buf, sizeof(ssid_buf), pass_buf, sizeof(pass_buf));
    if (loaded_from_nvs) {
        ESP_LOGI(TAG, "Loaded Wi-Fi credentials from NVS (SSID='%s')", ssid_buf);
    } else {
        if (fallback_ssid != NULL) {
            size_t len = strlen(fallback_ssid);
            if (len >= sizeof(ssid_buf)) {
                len = sizeof(ssid_buf) - 1U;
            }
            memcpy(ssid_buf, fallback_ssid, len);
            ssid_buf[len] = '\0';
        }
        if (fallback_password != NULL) {
            size_t len = strlen(fallback_password);
            if (len >= sizeof(pass_buf)) {
                len = sizeof(pass_buf) - 1U;
            }
            memcpy(pass_buf, fallback_password, len);
            pass_buf[len] = '\0';
        }
    }

    bool valid_creds = !is_placeholder_or_empty_ssid(ssid_buf);

    // 3. Initialize TCP/IP stack (LwIP) and default event loop
    ret = esp_netif_init();
    if (ret != ESP_OK && ret != ESP_ERR_INVALID_STATE) {
        return ret;
    }

    ret = esp_event_loop_create_default();
    if (ret != ESP_OK && ret != ESP_ERR_INVALID_STATE) {
        return ret;
    }

    esp_netif_t *sta_netif = esp_netif_create_default_wifi_sta();
    if (sta_netif == NULL) {
        return ESP_FAIL;
    }

    // 4. Initialize Wi-Fi driver
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ret = esp_wifi_init(&cfg);
    if (ret != ESP_OK) {
        return ret;
    }

    // 5. Create static EventGroup and one-shot reconnect timer
    s_wifi_event_group = xEventGroupCreateStatic(&s_wifi_event_group_buf);
    if (s_wifi_event_group == NULL) {
        return ESP_ERR_NO_MEM;
    }

    const esp_timer_create_args_t timer_args = {
        .callback = &reconnect_timer_cb,
        .arg = NULL,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "wifi_reconn",
        .skip_unhandled_events = true
    };
    ret = esp_timer_create(&timer_args, &s_reconnect_timer);
    if (ret != ESP_OK) {
        return ret;
    }

    ret = esp_event_handler_instance_register(WIFI_EVENT,
                                              ESP_EVENT_ANY_ID,
                                              &wifi_event_handler,
                                              NULL,
                                              NULL);
    if (ret != ESP_OK) {
        return ret;
    }

    ret = esp_event_handler_instance_register(IP_EVENT,
                                              IP_EVENT_STA_GOT_IP,
                                              &wifi_event_handler,
                                              NULL,
                                              NULL);
    if (ret != ESP_OK) {
        return ret;
    }

    portENTER_CRITICAL(&s_state_mux);
    s_has_valid_credentials = valid_creds;
    s_needs_provisioning    = !valid_creds;
    s_reconnect_count       = 0U;
    s_consec_failures       = 0U;
    s_disconnected_since_us = valid_creds ? esp_timer_get_time() : 0;
    portEXIT_CRITICAL(&s_state_mux);

    // 6. Start Wi-Fi in STA mode
    ret = esp_wifi_set_mode(WIFI_MODE_STA);
    if (ret != ESP_OK) {
        return ret;
    }

    if (!valid_creds) {
        ESP_LOGW(TAG, "WIFI_WARN_001: No provisioned Wi-Fi credentials (placeholder/empty SSID); "
                      "starting STA radio offline for ESP-NOW and flagging provisioning");
        ret = esp_wifi_start();
        if (ret != ESP_OK) {
            return ret;
        }
    } else {
        wifi_config_t wifi_cfg;
        memset(&wifi_cfg, 0, sizeof(wifi_cfg));
        size_t ssid_copy_len = strlen(ssid_buf);
        if (ssid_copy_len >= sizeof(wifi_cfg.sta.ssid)) {
            ssid_copy_len = sizeof(wifi_cfg.sta.ssid) - 1U;
        }
        memcpy(wifi_cfg.sta.ssid, ssid_buf, ssid_copy_len);
        wifi_cfg.sta.ssid[ssid_copy_len] = '\0';

        size_t pass_copy_len = strlen(pass_buf);
        if (pass_copy_len >= sizeof(wifi_cfg.sta.password)) {
            pass_copy_len = sizeof(wifi_cfg.sta.password) - 1U;
        }
        memcpy(wifi_cfg.sta.password, pass_buf, pass_copy_len);
        wifi_cfg.sta.password[pass_copy_len] = '\0';

        ret = esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg);
        if (ret != ESP_OK) {
            return ret;
        }

        ret = esp_wifi_start();
        if (ret != ESP_OK) {
            return ret;
        }
    }

    // Disable Wi-Fi Modem Sleep so ESP-NOW RX stays 100% awake on USB-powered S3/C3
    esp_err_t ps_ret = esp_wifi_set_ps(WIFI_PS_NONE);
    if (ps_ret != ESP_OK) {
        ESP_LOGW(TAG, "esp_wifi_set_ps(WIFI_PS_NONE) failed: %s", esp_err_to_name(ps_ret));
    }

#ifdef CONFIG_IDF_TARGET_ESP32C3
    // ESP32-C3 SuperMini ceramic antenna often fails Wi-Fi auth (0x200) at default 20 dBm
    // due to RF self-interference; capping at 11 dBm (44 * 0.25 dBm) stabilizes handshake.
    esp_err_t txp_ret = esp_wifi_set_max_tx_power(44);
    if (txp_ret != ESP_OK) {
        ESP_LOGW(TAG, "esp_wifi_set_max_tx_power failed: %s", esp_err_to_name(txp_ret));
    }
#endif

    // Non-blocking boot: WIFI_EVENT_STA_START triggers async esp_wifi_connect() when valid_creds=true.
    if (valid_creds) {
        ESP_LOGI(TAG, "Wi-Fi STA started (non-blocking async connect in progress)");
    }

    s_wifi_initialized = true;
    return ESP_OK;
}

bool wifi_sta_is_connected(void) {
    if (s_wifi_event_group == NULL) {
        return false;
    }
    return ((xEventGroupGetBits(s_wifi_event_group) & WIFI_CONNECTED_BIT) != 0U);
}

int8_t wifi_sta_get_rssi(void) {
    if (!wifi_sta_is_connected()) {
        return -127;
    }

    wifi_ap_record_t ap_info;
    memset(&ap_info, 0, sizeof(ap_info));
    if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK) {
        return ap_info.rssi;
    }
    return -127;
}

uint32_t wifi_sta_get_reconnect_count(void) {
    uint32_t count = 0U;
    portENTER_CRITICAL(&s_state_mux);
    count = s_reconnect_count;
    portEXIT_CRITICAL(&s_state_mux);
    return count;
}

bool wifi_sta_needs_provisioning(void) {
    bool needs = false;
    int64_t disconnected_since = 0;

    portENTER_CRITICAL(&s_state_mux);
    needs = s_needs_provisioning;
    disconnected_since = s_disconnected_since_us;
    portEXIT_CRITICAL(&s_state_mux);

    if (needs) {
        return true;
    }

    if (!wifi_sta_is_connected() && disconnected_since > 0) {
        int64_t now_us = esp_timer_get_time();
        if (now_us >= disconnected_since &&
            (uint64_t)(now_us - disconnected_since) >=
                ((uint64_t)CRYCARE_WIFI_PROVISION_DELAY_MS * 1000ULL)) {
            portENTER_CRITICAL(&s_state_mux);
            s_needs_provisioning = true;
            portEXIT_CRITICAL(&s_state_mux);
            return true;
        }
    }

    return false;
}

uint8_t wifi_sta_get_channel(void) {
    uint8_t primary = 0U;
    wifi_second_chan_t second = WIFI_SECOND_CHAN_NONE;
    if (esp_wifi_get_channel(&primary, &second) == ESP_OK) {
        return primary;
    }
    return 0U;
}

void wifi_sta_pause_reconnect(bool pause) {
    portENTER_CRITICAL(&s_state_mux);
    s_reconnect_paused = pause;
    portEXIT_CRITICAL(&s_state_mux);

    if (pause && s_reconnect_timer != NULL) {
        (void)esp_timer_stop(s_reconnect_timer);
    }
}
