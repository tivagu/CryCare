#include "receive_from_s3.h"

#include "crycare_logic.h"
#include "crycare_nvs.h"
#include "wifi_sta.h"

#include <esp_log.h>
#include <esp_now.h>
#include <esp_task_wdt.h>
#include <esp_wifi.h>
#include <freertos/task.h>
#include <string.h>

#define TAG "C3_ESPNOW"

static const uint8_t kBroadcastMac[ESP_NOW_ETH_ALEN] = {
    0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU
};

static QueueHandle_t          s_rx_queue = NULL;
static uint8_t                s_s3_mac[ESP_NOW_ETH_ALEN] = {
    0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU
};
static uint8_t                s_pending_pair_mac[ESP_NOW_ETH_ALEN] = {0};
static bool                   s_pending_pair_valid   = false;
static uint32_t               s_tx_seq_id            = 0U;
static uint32_t               s_epoch_base           = 0U;
static uint32_t               s_persisted_next_epoch = 1U;
static crycare_replay_state_t s_rx_replay;
static uint32_t               s_pending_ping_seq     = 0U;
static bool                   s_ping_in_flight       = false;
static bool                   s_pong_matched         = false;
static bool                   s_espnow_ready         = false;
static portMUX_TYPE           s_peer_mux             = portMUX_INITIALIZER_UNLOCKED;

static bool is_broadcast_mac(const uint8_t mac[ESP_NOW_ETH_ALEN]) {
    return (memcmp(mac, kBroadcastMac, ESP_NOW_ETH_ALEN) == 0);
}

static esp_err_t ensure_peer_registered(const uint8_t mac[ESP_NOW_ETH_ALEN]) {
    if (esp_now_is_peer_exist(mac)) {
        return ESP_OK;
    }

    esp_now_peer_info_t peer_info = {0};
    memcpy(peer_info.peer_addr, mac, ESP_NOW_ETH_ALEN);
    peer_info.channel = 0U; // Follow current Wi-Fi STA channel
    peer_info.ifidx   = WIFI_IF_STA;
    peer_info.encrypt = false;

    esp_err_t ret = esp_now_add_peer(&peer_info);
    if (ret != ESP_OK && ret != ESP_ERR_ESPNOW_EXIST) {
        ESP_LOGE(TAG, "esp_now_add_peer(%02X:%02X:%02X:%02X:%02X:%02X) failed: %s",
                 mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], esp_err_to_name(ret));
        return ret;
    }
    return ESP_OK;
}

static void on_data_recv(const esp_now_recv_info_t *esp_now_info, const uint8_t *data, int data_len) {
    if (data == NULL || data_len <= 0 || s_rx_queue == NULL) {
        return;
    }

    crycare_packet_t pkg = {0};
    if (!crycare_packet_validate(data, (size_t)data_len, &pkg)) {
        ESP_LOGW(TAG, "Dropped invalid ESP-NOW packet (len=%d)", data_len);
        return;
    }

    bool allow = true;
    const char *reject_reason = NULL;

    portENTER_CRITICAL(&s_peer_mux);
    bool is_unicast = !is_broadcast_mac(s_s3_mac);
    if (is_unicast && pkg.event_type != (uint8_t)PAIR_ACK) {
        if (esp_now_info == NULL || esp_now_info->src_addr == NULL ||
            memcmp(esp_now_info->src_addr, s_s3_mac, ESP_NOW_ETH_ALEN) != 0) {
            allow = false;
            reject_reason = "mac_mismatch";
        } else if (!crycare_replay_accept(&s_rx_replay, pkg.seq_id)) {
            allow = false;
            reject_reason = "replay_seq";
        }
    }

    if (allow && pkg.event_type == (uint8_t)PONG_CHAN) {
        if (s_ping_in_flight && crycare_packet_get_u32_aux(&pkg) == s_pending_ping_seq) {
            s_pong_matched = true;
        }
    }

    if (allow && pkg.event_type == (uint8_t)PAIR_ACK &&
        esp_now_info != NULL &&
        esp_now_info->src_addr != NULL) {
        memcpy(s_pending_pair_mac, esp_now_info->src_addr, ESP_NOW_ETH_ALEN);
        s_pending_pair_valid = true;
    }
    portEXIT_CRITICAL(&s_peer_mux);

    if (!allow) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_SEC] Rejected RX evt=%u seq=%lu reason=%s",
                 (unsigned)pkg.event_type, (unsigned long)pkg.seq_id, reject_reason);
        return;
    }

    if (xQueueSend(s_rx_queue, &pkg, 0) != pdTRUE) {
        ESP_LOGW(TAG, "RX queue full, dropped event=%u", (unsigned)pkg.event_type);
    }
}

static void on_data_sent(const esp_now_send_info_t *tx_info, esp_now_send_status_t status) {
    if (status != ESP_NOW_SEND_SUCCESS) {
        if (tx_info != NULL && tx_info->des_addr != NULL) {
            ESP_LOGW(TAG, "ESP-NOW TX failed to %02X:%02X:%02X:%02X:%02X:%02X",
                     tx_info->des_addr[0], tx_info->des_addr[1], tx_info->des_addr[2],
                     tx_info->des_addr[3], tx_info->des_addr[4], tx_info->des_addr[5]);
        } else {
            ESP_LOGW(TAG, "ESP-NOW TX failed");
        }
    }
}

esp_err_t c3_espnow_commit_pending_pair(void) {
    uint8_t new_mac[ESP_NOW_ETH_ALEN] = {0};
    bool    has_pending = false;

    portENTER_CRITICAL(&s_peer_mux);
    if (s_pending_pair_valid) {
        memcpy(new_mac, s_pending_pair_mac, ESP_NOW_ETH_ALEN);
        s_pending_pair_valid = false;
        has_pending          = true;
    }
    portEXIT_CRITICAL(&s_peer_mux);

    if (!has_pending || is_broadcast_mac(new_mac)) {
        return ESP_OK;
    }

    esp_err_t save_ret = crycare_nvs_save_peer_mac(new_mac);
    if (save_ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to save paired S3 MAC to NVS: %s", esp_err_to_name(save_ret));
        return save_ret;
    }

    uint8_t old_mac[ESP_NOW_ETH_ALEN] = {0};
    portENTER_CRITICAL(&s_peer_mux);
    memcpy(old_mac, s_s3_mac, ESP_NOW_ETH_ALEN);
    memcpy(s_s3_mac, new_mac, ESP_NOW_ETH_ALEN);
    // Unconditionally reset anti-replay window whenever PAIR_ACK commits a pairing
    crycare_replay_reset(&s_rx_replay);
    portEXIT_CRITICAL(&s_peer_mux);

    if (!is_broadcast_mac(old_mac) && memcmp(old_mac, new_mac, ESP_NOW_ETH_ALEN) != 0) {
        if (esp_now_is_peer_exist(old_mac)) {
            (void)esp_now_del_peer(old_mac);
        }
    }

    esp_err_t peer_ret = ensure_peer_registered(new_mac);
    if (peer_ret == ESP_OK) {
        ESP_LOGI(TAG, "Dynamic S3 pairing complete: %02X:%02X:%02X:%02X:%02X:%02X (saved to NVS)",
                 new_mac[0], new_mac[1], new_mac[2], new_mac[3], new_mac[4], new_mac[5]);
    }
    return peer_ret;
}

void c3_espnow_get_peer_mac(uint8_t mac_out[6]) {
    if (mac_out == NULL) {
        return;
    }
    portENTER_CRITICAL(&s_peer_mux);
    memcpy(mac_out, s_s3_mac, ESP_NOW_ETH_ALEN);
    portEXIT_CRITICAL(&s_peer_mux);
}

esp_err_t receive_from_s3_init(QueueHandle_t queue) {
    if (queue == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    if (s_espnow_ready) {
        return ESP_OK;
    }

    s_rx_queue = queue;
    crycare_replay_init(&s_rx_replay);
    s_tx_seq_id            = crycare_nvs_next_seq_base();
    s_epoch_base           = s_tx_seq_id;
    s_persisted_next_epoch = (s_tx_seq_id / CRYCARE_SEQ_EPOCH_STRIDE) + 1U;

    // Wi-Fi STA is already initialized by wifi_sta_init() so channel stays synced with router & S3
    esp_err_t ret = esp_now_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "esp_now_init failed: %s", esp_err_to_name(ret));
        return ret;
    }

    ret = esp_now_register_recv_cb(on_data_recv);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "esp_now_register_recv_cb failed: %s", esp_err_to_name(ret));
        return ret;
    }

    ret = esp_now_register_send_cb(on_data_sent);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "esp_now_register_send_cb failed: %s", esp_err_to_name(ret));
        return ret;
    }

    // Always keep broadcast peer registered so PAIR_REQ discovery and unpaired fallback work
    ret = ensure_peer_registered(kBroadcastMac);
    if (ret != ESP_OK) {
        return ret;
    }

    // Load paired S3 peer MAC from NVS first; fall back to broadcast if unpaired
    uint8_t loaded_mac[ESP_NOW_ETH_ALEN] = {0};
    if (crycare_nvs_load_peer_mac(loaded_mac)) {
        portENTER_CRITICAL(&s_peer_mux);
        memcpy(s_s3_mac, loaded_mac, ESP_NOW_ETH_ALEN);
        portEXIT_CRITICAL(&s_peer_mux);

        ret = ensure_peer_registered(loaded_mac);
        if (ret != ESP_OK) {
            return ret;
        }
        ESP_LOGI(TAG, "Loaded S3 peer MAC from NVS: %02X:%02X:%02X:%02X:%02X:%02X",
                 loaded_mac[0], loaded_mac[1], loaded_mac[2],
                 loaded_mac[3], loaded_mac[4], loaded_mac[5]);
    } else {
        portENTER_CRITICAL(&s_peer_mux);
        memcpy(s_s3_mac, kBroadcastMac, ESP_NOW_ETH_ALEN);
        portEXIT_CRITICAL(&s_peer_mux);
        ESP_LOGW(TAG, "No S3 peer MAC in NVS -> using broadcast (long-press ACK 2.5s to pair)");
    }

    s_espnow_ready = true;
    return ESP_OK;
}

static esp_err_t send_event_internal(event_enum event_type, bool track_ping) {
    if (!s_espnow_ready) {
        return ESP_ERR_INVALID_STATE;
    }

    // Commit any pending PAIR_ACK before sending
    (void)c3_espnow_commit_pending_pair();

    uint32_t seq             = 0U;
    bool     need_epoch_save = false;
    uint32_t next_epoch      = 0U;
    uint8_t  target_mac[ESP_NOW_ETH_ALEN] = {0};

    portENTER_CRITICAL(&s_peer_mux);
    seq = s_tx_seq_id++;
    if ((uint32_t)(seq - s_epoch_base) >= CRYCARE_SEQ_EPOCH_STRIDE) {
        s_epoch_base += CRYCARE_SEQ_EPOCH_STRIDE;
        s_persisted_next_epoch++;
        next_epoch      = s_persisted_next_epoch;
        need_epoch_save = true;
    }
    if (event_type == PAIR_REQ) {
        memcpy(target_mac, kBroadcastMac, ESP_NOW_ETH_ALEN);
    } else {
        memcpy(target_mac, s_s3_mac, ESP_NOW_ETH_ALEN);
    }
    if (track_ping) {
        s_pending_ping_seq = seq;
        s_pong_matched     = false;
        s_ping_in_flight   = true;
    }
    portEXIT_CRITICAL(&s_peer_mux);

    if (need_epoch_save) {
        (void)crycare_nvs_save_seq_epoch(next_epoch);
    }

    crycare_packet_t pkt = {0};
    pkt.magic_byte = CRYCARE_MAGIC_BYTE;
    pkt.event_type = (uint8_t)event_type;
    pkt.seq_id     = seq;
    pkt.back_up[0] = wifi_sta_is_connected() ? 1U : 0U;
    pkt.check      = checksum_xor(&pkt);

    esp_err_t ret = esp_now_send(target_mac, (const uint8_t *)&pkt, sizeof(pkt));
    if (ret != ESP_OK) {
        if (track_ping) {
            portENTER_CRITICAL(&s_peer_mux);
            s_ping_in_flight = false;
            portEXIT_CRITICAL(&s_peer_mux);
        }
        ESP_LOGE(TAG, "esp_now_send(evt=%u) failed: %s",
                 (unsigned)event_type, esp_err_to_name(ret));
    } else {
        ESP_LOGI(TAG, "ESP-NOW TX evt=%u seq=%lu -> %02X:%02X:%02X:%02X:%02X:%02X",
                 (unsigned)event_type, (unsigned long)pkt.seq_id,
                 target_mac[0], target_mac[1], target_mac[2],
                 target_mac[3], target_mac[4], target_mac[5]);
    }
    return ret;
}

esp_err_t c3_espnow_send_event(event_enum event_type) {
    return send_event_internal(event_type, false);
}

bool c3_espnow_is_unicast(void) {
    uint8_t mac[ESP_NOW_ETH_ALEN] = {0};
    c3_espnow_get_peer_mac(mac);
    return !is_broadcast_mac(mac);
}

bool c3_espnow_sweep_channel(uint8_t *locked_ch_out, bool wdt_subscribed) {
    if (!s_espnow_ready || !c3_espnow_is_unicast()) {
        return false;
    }

    static const uint8_t kSweepOrder[13] = {
        1U, 6U, 11U, 2U, 3U, 4U, 5U, 7U, 8U, 9U, 10U, 12U, 13U
    };

    // Stop any pending STA scan/connect so esp_wifi_set_channel succeeds cleanly
    (void)esp_wifi_disconnect();
    vTaskDelay(pdMS_TO_TICKS(20));

    ESP_LOGW(TAG, "Starting ESP-NOW Active Channel Sweep (PONG_CHAN) to locate paired S3...");

    for (size_t i = 0U; i < sizeof(kSweepOrder); i++) {
        if (wdt_subscribed) {
            (void)esp_task_wdt_reset();
        }

        uint8_t ch = kSweepOrder[i];
        if (esp_wifi_set_channel(ch, WIFI_SECOND_CHAN_NONE) != ESP_OK) {
            continue;
        }

        if (send_event_internal(PING_CHAN, true) != ESP_OK) {
            continue;
        }

        bool matched = false;
        for (int wait = 0; wait < 12; wait++) {
            vTaskDelay(pdMS_TO_TICKS(10));
            portENTER_CRITICAL(&s_peer_mux);
            matched = s_pong_matched;
            portEXIT_CRITICAL(&s_peer_mux);
            if (matched) {
                break;
            }
        }

        portENTER_CRITICAL(&s_peer_mux);
        s_ping_in_flight = false;
        portEXIT_CRITICAL(&s_peer_mux);

        if (matched) {
            ESP_LOGI(TAG, "Active Channel Sweep LOCKED onto S3 via PONG_CHAN at channel=%u!",
                     (unsigned)ch);
            if (locked_ch_out != NULL) {
                *locked_ch_out = ch;
            }
            return true;
        }
    }

    ESP_LOGW(TAG, "Active Channel Sweep finished without PONG_CHAN from S3");
    return false;
}
