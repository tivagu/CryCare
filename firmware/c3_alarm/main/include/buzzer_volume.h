#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <esp_err.h>

#ifdef __cplusplus
extern "C" {
#endif

// Passive Piezo Buzzer PWM output GPIO on ESP32-C3 SuperMini
#ifndef C3_BUZZER_GPIO
#define C3_BUZZER_GPIO          4
#endif

#define C3_BUZZER_DEFAULT_HZ    2700U

esp_err_t buzzer_volume_init(void);

esp_err_t buzzer_volume_set(bool on);

// Volume scaling for 10-bit LEDC PWM:
//   0       -> duty 0   (silent)
//   1..60   -> duty 200 (SOFT 50%, noticeably gentler than full)
//   61..100 -> duty 512 (ESCALATED 100%, 50% square-wave max piezo efficiency)
esp_err_t buzzer_volume_set_level(uint8_t volume_pct);

esp_err_t buzzer_volume_set_freq(uint32_t freq_hz);

#ifdef __cplusplus
}
#endif
