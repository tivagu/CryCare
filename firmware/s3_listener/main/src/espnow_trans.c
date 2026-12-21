#include "espnow_trans.h"
#include "crycare_logic.h"
#include "crycare_protocols.h"
#include "crycare_nvs.h"

#include <string.h>
#include <esp_log.h>
#include <esp_now.h>
#include <freertos/semphr.h>

static const char *TAG = "ESPNOW_TX";

static const uint8_t BROADCAST_MAC[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

static uint8_t                s_peer_mac[6]          = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static volatile bool          s_is_unicast           = false;
static uint32_t               s_seq                  = 0U;
static uint32_t               s_epoch_base           = 0U;
static uint32_t               s_persisted_next_epoch = 1U;
static crycare_replay_state_t s_rx_replay;
static QueueHandle_t          s_rx_queue             = NULL;
static SemaphoreHandle_t      s_peer_mutex           = NULL;
static bool                   s_initialized          = false;
static volatile uint32_t      s_consec_tx_fail       = 0U;

static bool is_broadcast_mac(const uint8_t mac[6]) {
    for (size_t i = 0U; i < 6U; i++) {
        if (mac[i] != 0xFFU) {
            return false;
        }
    }
    return true;
}

static bool is_zero_mac(const uint8_t mac[6]) {
    for (size_t i = 0U; i < 6U; i++) {
        if (mac[i] != 0x00U) {
            return false;
        }
    }
    return true;
}

static void on_data_sent(const esp_now_send_info_t *tx_info, esp_now_send_status_t status) {
    (void)tx_info;
    if (status == ESP_NOW_SEND_SUCCESS) {
        s_consec_tx_fail = 0U;
        ESP_LOGI(TAG, "[ESPNOW_INFO_003] Packet delivered to C3");
    } else {
        s_consec_tx_fail++;
        ESP_LOGW(TAG, "[ESPNOW_WARN_001] Delivery to C3 failed (status=%d, consec=%lu)",
                 (int)status, (unsigned long)s_consec_tx_fail);
    }
}

static void on_data_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
    if (data == NULL || len <= 0 || s_rx_queue == NULL) {
        return;
    }

    espnow_rx_msg_t msg;
    memset(&msg, 0, sizeof(msg));

    if (!crycare_packet_validate(data, (size_t)len, &msg.pkt)) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_002] Dropped invalid ESP-NOW packet (len=%d)", len);
        return;
    }

    if (info != NULL && info->src_addr != NULL) {
        memcpy(msg.src_mac, info->src_addr, 6U);
    }

    if (s_peer_mutex == NULL || xSemaphoreTake(s_peer_mutex, pdMS_TO_TICKS(20)) != pdTRUE) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_SEC] Peer mutex unavailable in RX callback; dropped evt=%u",
                 (unsigned)msg.pkt.event_type);
        return;
    }

    bool allow = true;
    const char *reject_reason = NULL;
    if (s_is_unicast && msg.pkt.event_type != (uint8_t)PAIR_REQ) {
        if (info == NULL || info->src_addr == NULL ||
            memcmp(info->src_addr, s_peer_mac, 6U) != 0) {
            allow = false;
            reject_reason = "mac_mismatch";
        } else if (!crycare_replay_accept(&s_rx_replay, msg.pkt.seq_id)) {
            allow = false;
            reject_reason = "replay_seq";
        }
    }
    xSemaphoreGive(s_peer_mutex);

    if (!allow) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_SEC] Rejected RX evt=%u seq=%lu reason=%s",
                 (unsigned)msg.pkt.event_type, (unsigned long)msg.pkt.seq_id, reject_reason);
        return;
    }

    if (xQueueSend(s_rx_queue, &msg, 0) != pdTRUE) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_003] RX queue full, dropped evt=%u", (unsigned)msg.pkt.event_type);
    }
}

esp_err_t espnow_trans_init(QueueHandle_t rx_event_queue) {
    if (s_initialized) {
        s_rx_queue = rx_event_queue;
        return ESP_OK;
    }

    if (s_peer_mutex == NULL) {
        s_peer_mutex = xSemaphoreCreateMutex();
        if (s_peer_mutex == NULL) {
            ESP_LOGE(TAG, "[ESPNOW_ERR_001] Failed to create peer mutex");
            return ESP_ERR_NO_MEM;
        }
    }

    s_rx_queue = rx_event_queue;
    crycare_replay_init(&s_rx_replay);
    s_seq                  = crycare_nvs_next_seq_base();
    s_epoch_base           = s_seq;
    s_persisted_next_epoch = (s_seq / CRYCARE_SEQ_EPOCH_STRIDE) + 1U;

    uint8_t nvs_mac[6] = {0};
    if (crycare_nvs_load_peer_mac(nvs_mac) && !is_broadcast_mac(nvs_mac) && !is_zero_mac(nvs_mac)) {
        memcpy(s_peer_mac, nvs_mac, 6U);
        s_is_unicast = true;
        ESP_LOGI(TAG, "[ESPNOW_INFO_001] Loaded unicast C3 peer MAC: %02X:%02X:%02X:%02X:%02X:%02X",
                 s_peer_mac[0], s_peer_mac[1], s_peer_mac[2],
                 s_peer_mac[3], s_peer_mac[4], s_peer_mac[5]);
    } else {
        memcpy(s_peer_mac, BROADCAST_MAC, 6U);
        s_is_unicast = false;
        ESP_LOGI(TAG, "[ESPNOW_INFO_002] No peer MAC in NVS; using broadcast fallback FF:FF:FF:FF:FF:FF");
    }

    esp_err_t ret = esp_now_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "[ESPNOW_ERR_002] esp_now_init failed: %s", esp_err_to_name(ret));
        return ret;
    }

    ret = esp_now_register_send_cb(on_data_sent);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "[ESPNOW_ERR_003] esp_now_register_send_cb failed: %s", esp_err_to_name(ret));
        return ret;
    }

    ret = esp_now_register_recv_cb(on_data_recv);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "[ESPNOW_ERR_004] esp_now_register_recv_cb failed: %s", esp_err_to_name(ret));
        return ret;
    }

    esp_now_peer_info_t peer;
    memset(&peer, 0, sizeof(peer));
    memcpy(peer.peer_addr, s_peer_mac, 6U);
    peer.channel = 0;     // Follow current STA Wi-Fi channel
    peer.ifidx   = WIFI_IF_STA;
    peer.encrypt = false; // Broadcast cannot be encrypted; future LMK encryption supported for unicast

    ret = esp_now_add_peer(&peer);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "[ESPNOW_ERR_005] esp_now_add_peer failed: %s", esp_err_to_name(ret));
        return ret;
    }

    s_initialized = true;
    return ESP_OK;
}

esp_err_t espnow_trans_send(uint8_t conf, int8_t dbfs, uint16_t f0_hz, uint8_t duty_cycle) {
    if (!s_initialized || s_peer_mutex == NULL) {
        return ESP_ERR_INVALID_STATE;
    }

    if (xSemaphoreTake(s_peer_mutex, pdMS_TO_TICKS(100)) != pdTRUE) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_004] Peer mutex timeout during CRY send");
        return ESP_ERR_TIMEOUT;
    }

    crycare_packet_t pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.magic_byte = CRYCARE_MAGIC_BYTE;
    pkt.event_type = (uint8_t)CRY;
    pkt.conf       = conf;
    pkt.f0_hz      = f0_hz;
    pkt.dbfs       = dbfs;
    pkt.duty_cycle = duty_cycle;
    pkt.seq_id     = s_seq++;
    pkt.check      = checksum_xor(&pkt);

    bool need_epoch_save = false;
    uint32_t next_epoch  = 0U;
    if ((uint32_t)(pkt.seq_id - s_epoch_base) >= CRYCARE_SEQ_EPOCH_STRIDE) {
        s_epoch_base += CRYCARE_SEQ_EPOCH_STRIDE;
        s_persisted_next_epoch++;
        next_epoch      = s_persisted_next_epoch;
        need_epoch_save = true;
    }

    esp_err_t ret = esp_now_send(s_peer_mac, (const uint8_t *)&pkt, sizeof(crycare_packet_t));
    xSemaphoreGive(s_peer_mutex);

    if (need_epoch_save) {
        (void)crycare_nvs_save_seq_epoch(next_epoch);
    }

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "[ESPNOW_ERR_006] esp_now_send(CRY) failed: %s", esp_err_to_name(ret));
    }
    return ret;
}

esp_err_t espnow_trans_send_event(event_enum event_type) {
    if (!s_initialized || s_peer_mutex == NULL) {
        return ESP_ERR_INVALID_STATE;
    }

    if (xSemaphoreTake(s_peer_mutex, pdMS_TO_TICKS(100)) != pdTRUE) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_005] Peer mutex timeout during event send");
        return ESP_ERR_TIMEOUT;
    }

    crycare_packet_t pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.magic_byte = CRYCARE_MAGIC_BYTE;
    pkt.event_type = (uint8_t)event_type;
    pkt.seq_id     = s_seq++;
    pkt.check      = checksum_xor(&pkt);

    bool need_epoch_save = false;
    uint32_t next_epoch  = 0U;
    if ((uint32_t)(pkt.seq_id - s_epoch_base) >= CRYCARE_SEQ_EPOCH_STRIDE) {
        s_epoch_base += CRYCARE_SEQ_EPOCH_STRIDE;
        s_persisted_next_epoch++;
        next_epoch      = s_persisted_next_epoch;
        need_epoch_save = true;
    }

    esp_err_t ret = esp_now_send(s_peer_mac, (const uint8_t *)&pkt, sizeof(crycare_packet_t));
    xSemaphoreGive(s_peer_mutex);

    if (need_epoch_save) {
        (void)crycare_nvs_save_seq_epoch(next_epoch);
    }

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "[ESPNOW_ERR_007] esp_now_send(evt=%u) failed: %s",
                 (unsigned)event_type, esp_err_to_name(ret));
    }
    return ret;
}

esp_err_t espnow_trans_send_pong(uint32_t ping_seq_id) {
    if (!s_initialized || s_peer_mutex == NULL) {
        return ESP_ERR_INVALID_STATE;
    }

    if (xSemaphoreTake(s_peer_mutex, pdMS_TO_TICKS(100)) != pdTRUE) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_005] Peer mutex timeout during PONG_CHAN send");
        return ESP_ERR_TIMEOUT;
    }

    crycare_packet_t pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.magic_byte = CRYCARE_MAGIC_BYTE;
    pkt.event_type = (uint8_t)PONG_CHAN;
    pkt.seq_id     = s_seq++;
    crycare_packet_set_u32_aux(&pkt, ping_seq_id);
    pkt.check      = checksum_xor(&pkt);

    bool need_epoch_save = false;
    uint32_t next_epoch  = 0U;
    if ((uint32_t)(pkt.seq_id - s_epoch_base) >= CRYCARE_SEQ_EPOCH_STRIDE) {
        s_epoch_base += CRYCARE_SEQ_EPOCH_STRIDE;
        s_persisted_next_epoch++;
        next_epoch      = s_persisted_next_epoch;
        need_epoch_save = true;
    }

    esp_err_t ret = esp_now_send(s_peer_mac, (const uint8_t *)&pkt, sizeof(crycare_packet_t));
    xSemaphoreGive(s_peer_mutex);

    if (need_epoch_save) {
        (void)crycare_nvs_save_seq_epoch(next_epoch);
    }

    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "[ESPNOW_ERR_007] esp_now_send(PONG_CHAN) failed: %s", esp_err_to_name(ret));
    }
    return ret;
}

esp_err_t espnow_trans_update_peer_mac(const uint8_t new_mac[6]) {
    if (!s_initialized || s_peer_mutex == NULL) {
        return ESP_ERR_INVALID_STATE;
    }
    if (new_mac == NULL || is_zero_mac(new_mac) || is_broadcast_mac(new_mac)) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_006] Rejected invalid unicast peer MAC");
        return ESP_ERR_INVALID_ARG;
    }

    if (xSemaphoreTake(s_peer_mutex, pdMS_TO_TICKS(200)) != pdTRUE) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_007] Peer mutex timeout during peer MAC update");
        return ESP_ERR_TIMEOUT;
    }

    // Always reset anti-replay window on pairing / re-pairing (even if new_mac == current peer)
    crycare_replay_reset(&s_rx_replay);

    bool changed = false;
    if (!s_is_unicast || memcmp(s_peer_mac, new_mac, 6U) != 0) {
        uint8_t old_mac[6];
        memcpy(old_mac, s_peer_mac, 6U);

        if (esp_now_is_peer_exist(old_mac)) {
            esp_err_t del_ret = esp_now_del_peer(old_mac);
            if (del_ret != ESP_OK) {
                ESP_LOGW(TAG, "[ESPNOW_WARN_008] Failed to delete old peer: %s", esp_err_to_name(del_ret));
            }
        }

        if (!esp_now_is_peer_exist(new_mac)) {
            esp_now_peer_info_t peer;
            memset(&peer, 0, sizeof(peer));
            memcpy(peer.peer_addr, new_mac, 6U);
            peer.channel = 0;     // Follow current STA Wi-Fi channel
            peer.ifidx   = WIFI_IF_STA;
            peer.encrypt = false; // Future: configure unicast LMK encryption

            esp_err_t add_ret = esp_now_add_peer(&peer);
            if (add_ret != ESP_OK) {
                ESP_LOGE(TAG, "[ESPNOW_ERR_008] Failed to add new peer: %s", esp_err_to_name(add_ret));
                // Attempt to restore previous peer
                esp_now_peer_info_t restore;
                memset(&restore, 0, sizeof(restore));
                memcpy(restore.peer_addr, old_mac, 6U);
                restore.channel = 0;
                restore.ifidx   = WIFI_IF_STA;
                restore.encrypt = false;
                (void)esp_now_add_peer(&restore);
                xSemaphoreGive(s_peer_mutex);
                return add_ret;
            }
        }

        memcpy(s_peer_mac, new_mac, 6U);
        s_is_unicast = true;
        changed = true;
    }

    uint8_t mac_to_save[6];
    memcpy(mac_to_save, s_peer_mac, 6U);
    xSemaphoreGive(s_peer_mutex);

    if (!changed) {
        return ESP_OK;
    }

    esp_err_t nvs_ret = crycare_nvs_save_peer_mac(mac_to_save);
    if (nvs_ret != ESP_OK) {
        ESP_LOGW(TAG, "[ESPNOW_WARN_009] Peer updated in RAM but NVS save failed: %s",
                 esp_err_to_name(nvs_ret));
    } else {
        ESP_LOGI(TAG, "[ESPNOW_INFO_004] Paired unicast C3 peer MAC saved: %02X:%02X:%02X:%02X:%02X:%02X",
                 mac_to_save[0], mac_to_save[1], mac_to_save[2],
                 mac_to_save[3], mac_to_save[4], mac_to_save[5]);
    }

    return nvs_ret;
}

bool espnow_trans_is_unicast(void) {
    return s_is_unicast;
}

uint32_t espnow_trans_get_consec_fail_count(void) {
    return s_consec_tx_fail;
}
