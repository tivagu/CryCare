#pragma once

// ============================================================================
// CryCare C3 Audio Alert Backend Selector
// ============================================================================
// 0 = Còi Buzzer PWM (GPIO 4 - dùng demo hiện tại)
// 1 = Mạch khuếch đại MAX98357A I2S + Loa 4/8 Ohm 3W (BCLK=5, LRC=6, DIN=7, VIN=5V)
#ifndef C3_AUDIO_USE_MAX98357A
#define C3_AUDIO_USE_MAX98357A 1
#endif

// ============================================================================
// MAX98357A I2S Pinout (ESP32-C3 SuperMini)
// ============================================================================
// HARDWARE POWER WIRING NOTE (CRITICAL):
//   - Connect MAX98357A VIN directly to ESP32-C3 SuperMini 5V (USB VBUS) pin.
//   - Place a 100uF-470uF electrolytic capacitor across MAX98357A VIN and GND.
//   - NEVER power MAX98357A from the 3V3 pin, or ESCALATED 100% alarm peaks
//     will trigger an ESP32-C3 Brownout Reset!
// ============================================================================
#ifndef C3_I2S_BCLK_GPIO
#define C3_I2S_BCLK_GPIO 5
#endif

#ifndef C3_I2S_LRC_GPIO
#define C3_I2S_LRC_GPIO  6
#endif

#ifndef C3_I2S_DIN_GPIO
#define C3_I2S_DIN_GPIO  7
#endif

#include <stdbool.h>
#include <stdint.h>
#include <esp_err.h>

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t audio_alert_init(void);

// Silences buzzer or I2S speaker immediately
void audio_alert_stop(void);

// Plays a short confirmation beep (e.g. 60-80ms for ACK / FEED / DIAPER)
void audio_alert_play_beep(uint16_t freq_hz, uint16_t duration_ms, uint8_t volume_pct);

// Short-slice (<= 20-30ms) non-blocking alarm generator step driven by main FSM
void audio_alert_alarm_step(uint8_t volume_pct, bool escalated, uint32_t elapsed_ms);

#ifdef __cplusplus
}
#endif
