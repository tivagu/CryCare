#pragma once

#include <esp_err.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Initialize NVS, Netif, Event Loop, and non-blocking Wi-Fi STA (NVS credentials first, dev fallback second)
esp_err_t wifi_sta_init(const char *fallback_ssid, const char *fallback_password);

// Check whether the device currently holds a valid IPv4 address from the Wi-Fi AP
bool wifi_sta_is_connected(void);

// Return current AP RSSI in dBm when connected, or -127 when disconnected
int8_t wifi_sta_get_rssi(void);

// Return total number of STA disconnect/reconnect attempts since boot
uint32_t wifi_sta_get_reconnect_count(void);

// Return true if no valid Wi-Fi credentials exist or offline > CRYCARE_WIFI_PROVISION_DELAY_MS
bool wifi_sta_needs_provisioning(void);

// Return active primary Wi-Fi radio channel (1..14), or 0 if unavailable
uint8_t wifi_sta_get_channel(void);

// Pause/resume background AP reconnect retries (used when C3 locks onto S3 channel directly)
void wifi_sta_pause_reconnect(bool pause);

#ifdef __cplusplus
}
#endif
