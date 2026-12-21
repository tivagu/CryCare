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

esp_err_t receive_from_s3_init(QueueHandle_t queue);

// Pack and send an event (ACK_PRESS, CARE_FEED, CARE_DIAPER, PAIR_REQ) to S3 via ESP-NOW
esp_err_t c3_espnow_send_event(event_enum event_type);

// Persist & apply any newly received PAIR_ACK S3 MAC address outside the Wi-Fi RX callback
esp_err_t c3_espnow_commit_pending_pair(void);

// Copy the active S3 peer MAC (or broadcast FF:FF:FF:FF:FF:FF if unpaired)
void c3_espnow_get_peer_mac(uint8_t mac_out[6]);

// Return true if C3 has a paired unicast S3 MAC (not broadcast)
bool c3_espnow_is_unicast(void);

// Sweep Wi-Fi channels 1..13 sending unicast PING_CHAN to S3 until matching PONG_CHAN is received.
// Returns true and outputs locked_ch_out when S3 is found.
bool c3_espnow_sweep_channel(uint8_t *locked_ch_out, bool wdt_subscribed);

#ifdef __cplusplus
}
#endif
