#pragma once

#include <esp_err.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CRYCARE_NVS_NAMESPACE "crycare"

esp_err_t crycare_nvs_init(void);

bool crycare_nvs_was_erased(void);

bool crycare_nvs_load_wifi(char *ssid_out, size_t ssid_len, char *pass_out, size_t pass_len);

esp_err_t crycare_nvs_save_wifi(const char *ssid, const char *pass);

bool crycare_nvs_load_peer_mac(uint8_t mac_out[6]);

esp_err_t crycare_nvs_save_peer_mac(const uint8_t mac[6]);

bool crycare_nvs_load_threshold(uint8_t *threshold_pct_out);

esp_err_t crycare_nvs_save_threshold(uint8_t threshold_pct);

uint32_t crycare_nvs_next_seq_base(void);

esp_err_t crycare_nvs_save_seq_epoch(uint32_t next_epoch);

#ifdef __cplusplus
}
#endif
