#include "crycare_nvs.h"
#include "crycare_logic.h"

#include <esp_log.h>
#include <nvs.h>
#include <nvs_flash.h>
#include <string.h>

#define TAG "CRYCARE_NVS"

#define NVS_KEY_WIFI_SSID  "wifi_ssid"
#define NVS_KEY_WIFI_PASS  "wifi_pass"
#define NVS_KEY_PEER_MAC   "peer_mac"
#define NVS_KEY_THRESHOLD  "thresh_pct"
#define NVS_KEY_TX_EPOCH   "tx_epoch"

#define WIFI_SSID_MAX_LEN  32U
#define WIFI_PASS_MAX_LEN  64U
#define THRESHOLD_MIN_PCT  50U
#define THRESHOLD_MAX_PCT  95U

static bool s_nvs_initialized = false;
static bool s_nvs_was_erased  = false;

static bool is_valid_unicast_peer_mac(const uint8_t mac[6]) {
    if (mac == NULL) {
        return false;
    }

    bool all_zero = true;
    bool all_ff   = true;
    for (size_t i = 0U; i < 6U; i++) {
        if (mac[i] != 0x00U) {
            all_zero = false;
        }
        if (mac[i] != 0xFFU) {
            all_ff = false;
        }
    }
    return (!all_zero && !all_ff);
}

esp_err_t crycare_nvs_init(void) {
    if (s_nvs_initialized) {
        return ESP_OK;
    }

    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_LOGW(TAG, "NVS_WARN_001: NVS partition full or version mismatch (%s), erasing...",
                 esp_err_to_name(ret));
        ret = nvs_flash_erase();
        if (ret != ESP_OK) {
            ESP_LOGE(TAG, "NVS_ERR_001: nvs_flash_erase failed: %s", esp_err_to_name(ret));
            return ret;
        }
        s_nvs_was_erased = true;
        ret = nvs_flash_init();
    }

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "NVS_ERR_002: nvs_flash_init failed: %s", esp_err_to_name(ret));
        return ret;
    }

    s_nvs_initialized = true;
    return ESP_OK;
}

bool crycare_nvs_was_erased(void) {
    return s_nvs_was_erased;
}

bool crycare_nvs_load_wifi(char *ssid_out, size_t ssid_len, char *pass_out, size_t pass_len) {
    if (ssid_out == NULL || ssid_len < 2U || pass_out == NULL || pass_len < 1U) {
        return false;
    }

    if (!s_nvs_initialized && crycare_nvs_init() != ESP_OK) {
        return false;
    }

    nvs_handle_t handle = 0;
    esp_err_t ret = nvs_open(CRYCARE_NVS_NAMESPACE, NVS_READONLY, &handle);
    if (ret != ESP_OK) {
        return false;
    }

    size_t req_ssid_len = ssid_len;
    ret = nvs_get_str(handle, NVS_KEY_WIFI_SSID, ssid_out, &req_ssid_len);
    if (ret != ESP_OK || ssid_out[0] == '\0') {
        nvs_close(handle);
        ssid_out[0] = '\0';
        pass_out[0] = '\0';
        return false;
    }

    size_t req_pass_len = pass_len;
    ret = nvs_get_str(handle, NVS_KEY_WIFI_PASS, pass_out, &req_pass_len);
    nvs_close(handle);

    if (ret != ESP_OK) {
        ssid_out[0] = '\0';
        pass_out[0] = '\0';
        return false;
    }

    return true;
}

esp_err_t crycare_nvs_save_wifi(const char *ssid, const char *pass) {
    if (ssid == NULL || pass == NULL || ssid[0] == '\0') {
        return ESP_ERR_INVALID_ARG;
    }

    size_t ssid_len = strlen(ssid);
    size_t pass_len = strlen(pass);
    if (ssid_len > WIFI_SSID_MAX_LEN || pass_len > WIFI_PASS_MAX_LEN) {
        return ESP_ERR_INVALID_ARG;
    }

    esp_err_t ret = crycare_nvs_init();
    if (ret != ESP_OK) {
        return ret;
    }

    nvs_handle_t handle = 0;
    ret = nvs_open(CRYCARE_NVS_NAMESPACE, NVS_READWRITE, &handle);
    if (ret != ESP_OK) {
        return ret;
    }

    ret = nvs_set_str(handle, NVS_KEY_WIFI_SSID, ssid);
    if (ret == ESP_OK) {
        ret = nvs_set_str(handle, NVS_KEY_WIFI_PASS, pass);
    }
    if (ret == ESP_OK) {
        ret = nvs_commit(handle);
    }

    nvs_close(handle);
    return ret;
}

bool crycare_nvs_load_peer_mac(uint8_t mac_out[6]) {
    if (mac_out == NULL) {
        return false;
    }

    if (!s_nvs_initialized && crycare_nvs_init() != ESP_OK) {
        return false;
    }

    nvs_handle_t handle = 0;
    esp_err_t ret = nvs_open(CRYCARE_NVS_NAMESPACE, NVS_READONLY, &handle);
    if (ret != ESP_OK) {
        return false;
    }

    uint8_t tmp[6] = {0};
    size_t len = sizeof(tmp);
    ret = nvs_get_blob(handle, NVS_KEY_PEER_MAC, tmp, &len);
    nvs_close(handle);

    if (ret != ESP_OK || len != sizeof(tmp) || !is_valid_unicast_peer_mac(tmp)) {
        return false;
    }

    memcpy(mac_out, tmp, sizeof(tmp));
    return true;
}

esp_err_t crycare_nvs_save_peer_mac(const uint8_t mac[6]) {
    if (!is_valid_unicast_peer_mac(mac)) {
        return ESP_ERR_INVALID_ARG;
    }

    esp_err_t ret = crycare_nvs_init();
    if (ret != ESP_OK) {
        return ret;
    }

    nvs_handle_t handle = 0;
    ret = nvs_open(CRYCARE_NVS_NAMESPACE, NVS_READWRITE, &handle);
    if (ret != ESP_OK) {
        return ret;
    }

    ret = nvs_set_blob(handle, NVS_KEY_PEER_MAC, mac, 6U);
    if (ret == ESP_OK) {
        ret = nvs_commit(handle);
    }

    nvs_close(handle);
    return ret;
}

bool crycare_nvs_load_threshold(uint8_t *threshold_pct_out) {
    if (threshold_pct_out == NULL) {
        return false;
    }

    if (!s_nvs_initialized && crycare_nvs_init() != ESP_OK) {
        return false;
    }

    nvs_handle_t handle = 0;
    esp_err_t ret = nvs_open(CRYCARE_NVS_NAMESPACE, NVS_READONLY, &handle);
    if (ret != ESP_OK) {
        return false;
    }

    uint8_t val = 0U;
    ret = nvs_get_u8(handle, NVS_KEY_THRESHOLD, &val);
    nvs_close(handle);

    if (ret != ESP_OK || val < THRESHOLD_MIN_PCT || val > THRESHOLD_MAX_PCT) {
        return false;
    }

    *threshold_pct_out = val;
    return true;
}

esp_err_t crycare_nvs_save_threshold(uint8_t threshold_pct) {
    if (threshold_pct < THRESHOLD_MIN_PCT || threshold_pct > THRESHOLD_MAX_PCT) {
        return ESP_ERR_INVALID_ARG;
    }

    esp_err_t ret = crycare_nvs_init();
    if (ret != ESP_OK) {
        return ret;
    }

    nvs_handle_t handle = 0;
    ret = nvs_open(CRYCARE_NVS_NAMESPACE, NVS_READWRITE, &handle);
    if (ret != ESP_OK) {
        return ret;
    }

    ret = nvs_set_u8(handle, NVS_KEY_THRESHOLD, threshold_pct);
    if (ret == ESP_OK) {
        ret = nvs_commit(handle);
    }

    nvs_close(handle);
    return ret;
}

uint32_t crycare_nvs_next_seq_base(void) {
    if (!s_nvs_initialized && crycare_nvs_init() != ESP_OK) {
        return 0U;
    }

    nvs_handle_t handle = 0;
    esp_err_t ret = nvs_open(CRYCARE_NVS_NAMESPACE, NVS_READWRITE, &handle);
    if (ret != ESP_OK) {
        ESP_LOGW(TAG, "NVS_WARN_002: Failed to open namespace for tx_epoch: %s",
                 esp_err_to_name(ret));
        return 0U;
    }

    uint32_t epoch = 0U;
    ret = nvs_get_u32(handle, NVS_KEY_TX_EPOCH, &epoch);
    if (ret == ESP_ERR_NVS_NOT_FOUND) {
        epoch = 0U;
    } else if (ret != ESP_OK) {
        ESP_LOGW(TAG, "NVS_WARN_003: Failed to read tx_epoch (%s), starting at 0",
                 esp_err_to_name(ret));
        epoch = 0U;
    }

    uint32_t next_epoch = epoch + 1U;
    ret = nvs_set_u32(handle, NVS_KEY_TX_EPOCH, next_epoch);
    if (ret == ESP_OK) {
        ret = nvs_commit(handle);
    }
    nvs_close(handle);

    if (ret != ESP_OK) {
        ESP_LOGW(TAG, "NVS_WARN_004: Failed to persist next tx_epoch=%lu: %s",
                 (unsigned long)next_epoch, esp_err_to_name(ret));
    }

    return (uint32_t)(epoch * CRYCARE_SEQ_EPOCH_STRIDE);
}

esp_err_t crycare_nvs_save_seq_epoch(uint32_t next_epoch) {
    esp_err_t ret = crycare_nvs_init();
    if (ret != ESP_OK) {
        return ret;
    }

    nvs_handle_t handle = 0;
    ret = nvs_open(CRYCARE_NVS_NAMESPACE, NVS_READWRITE, &handle);
    if (ret != ESP_OK) {
        return ret;
    }

    ret = nvs_set_u32(handle, NVS_KEY_TX_EPOCH, next_epoch);
    if (ret == ESP_OK) {
        ret = nvs_commit(handle);
    }

    nvs_close(handle);
    return ret;
}
