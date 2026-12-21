#pragma once

#include <stdbool.h>
#include <esp_err.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// ESP32-C3 SuperMini Caregiver Buttons & Illuminated ACK LED Pinout
// ============================================================================
// All 3 buttons are Active-Low with internal GPIO_PULLUP_ENABLE
// (connect tactile switch directly between GPIO pin and GND).
//
// NOTE: GPIO 9 is the ESP32-C3 SuperMini onboard BOOT button so you can test
// ACK immediately without external wiring. Change C3_BTN_ACK_GPIO to e.g. 0
// when mounting an external physical illuminated ACK button.
#ifndef C3_BTN_ACK_GPIO
#define C3_BTN_ACK_GPIO       9
#endif

// Nút "Cho bé ăn" (Feeding care log)
#ifndef C3_BTN_FEED_GPIO
#define C3_BTN_FEED_GPIO      1
#endif

// Nút "Thay tã" (Diaper change care log)
#ifndef C3_BTN_DIAPER_GPIO
#define C3_BTN_DIAPER_GPIO    3
#endif

// ACK Status LED: GPIO 8 is the ESP32-C3 SuperMini onboard blue LED (active-LOW).
// Set C3_LED_ACK_ACTIVE_LOW to 0 when wiring an external active-HIGH illuminated ACK button LED.
#ifndef C3_LED_ACK_GPIO
#define C3_LED_ACK_GPIO       8
#endif

#ifndef C3_LED_ACK_ACTIVE_LOW
#define C3_LED_ACK_ACTIVE_LOW 1
#endif

typedef enum {
    BTN_EVT_ACK_SHORT = 0, // Short press ACK -> silence alarm immediately & send ACK_PRESS to S3
    BTN_EVT_ACK_LONG,      // Long press (>= 2.5s) ACK -> self-test chime & send PAIR_REQ beacon
    BTN_EVT_FEED_SHORT,    // Short press Feed -> confirmation beep & send CARE_FEED to S3
    BTN_EVT_DIAPER_SHORT   // Short press Diaper -> confirmation beep & send CARE_DIAPER to S3
} c3_btn_event_t;

esp_err_t button_ctrl_init(QueueHandle_t btn_event_queue);

void button_ctrl_set_ack_led(bool on);

#ifdef __cplusplus
}
#endif
