#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <esp_err.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include "crycare_protocols.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    crycare_packet_t pkt;
    uint8_t          src_mac[6];
} espnow_rx_msg_t;

esp_err_t espnow_trans_init(QueueHandle_t rx_event_queue);

esp_err_t espnow_trans_send(uint8_t conf, int8_t dbfs, uint16_t f0_hz, uint8_t duty_cycle);

esp_err_t espnow_trans_send_event(event_enum event_type);

esp_err_t espnow_trans_send_pong(uint32_t ping_seq_id);

esp_err_t espnow_trans_update_peer_mac(const uint8_t new_mac[6]);

bool espnow_trans_is_unicast(void);

uint32_t espnow_trans_get_consec_fail_count(void);

#ifdef __cplusplus
}
#endif
