#include "buzzer_volume.h"

#include <driver/ledc.h>

#define BUZZER_LEDC_MODE        LEDC_LOW_SPEED_MODE
#define BUZZER_LEDC_TIMER       LEDC_TIMER_0
#define BUZZER_LEDC_CHANNEL     LEDC_CHANNEL_0
#define BUZZER_LEDC_DUTY_RES    LEDC_TIMER_10_BIT

#define BUZZER_DUTY_OFF         0U
#define BUZZER_DUTY_SOFT        200U
#define BUZZER_DUTY_FULL        512U

#define BUZZER_MIN_FREQ_HZ      200U
#define BUZZER_MAX_FREQ_HZ      8000U

static bool     s_initialized  = false;
static uint32_t s_current_duty = BUZZER_DUTY_OFF;
static uint32_t s_current_freq = C3_BUZZER_DEFAULT_HZ;

esp_err_t buzzer_volume_init(void) {
    if (s_initialized) {
        return ESP_OK;
    }

    ledc_timer_config_t ledc_cfg = {
        .speed_mode      = BUZZER_LEDC_MODE,
        .duty_resolution = BUZZER_LEDC_DUTY_RES,
        .timer_num       = BUZZER_LEDC_TIMER,
        .freq_hz         = C3_BUZZER_DEFAULT_HZ,
        .clk_cfg         = LEDC_AUTO_CLK,
        .deconfigure     = false
    };
    esp_err_t ret = ledc_timer_config(&ledc_cfg);
    if (ret != ESP_OK) {
        return ret;
    }

    ledc_channel_config_t channel_cfg = {
        .gpio_num    = C3_BUZZER_GPIO,
        .speed_mode  = BUZZER_LEDC_MODE,
        .channel     = BUZZER_LEDC_CHANNEL,
        .timer_sel   = BUZZER_LEDC_TIMER,
        .duty        = BUZZER_DUTY_OFF,
        .hpoint      = 0,
        .sleep_mode  = LEDC_SLEEP_MODE_NO_ALIVE_NO_PD,
        .flags       = { .output_invert = 0 },
        .deconfigure = false
    };
    ret = ledc_channel_config(&channel_cfg);
    if (ret != ESP_OK) {
        return ret;
    }

    s_current_duty = BUZZER_DUTY_OFF;
    s_current_freq = C3_BUZZER_DEFAULT_HZ;
    s_initialized  = true;
    return ESP_OK;
}

esp_err_t buzzer_volume_set_level(uint8_t volume_pct) {
    if (!s_initialized) {
        return ESP_ERR_INVALID_STATE;
    }

    uint32_t duty = BUZZER_DUTY_OFF;
    if (volume_pct == 0U) {
        duty = BUZZER_DUTY_OFF;
    } else if (volume_pct <= 60U) {
        duty = BUZZER_DUTY_SOFT;
    } else {
        duty = BUZZER_DUTY_FULL;
    }

    if (duty == s_current_duty) {
        return ESP_OK;
    }

    esp_err_t ret = ledc_set_duty(BUZZER_LEDC_MODE, BUZZER_LEDC_CHANNEL, duty);
    if (ret != ESP_OK) {
        return ret;
    }

    ret = ledc_update_duty(BUZZER_LEDC_MODE, BUZZER_LEDC_CHANNEL);
    if (ret != ESP_OK) {
        return ret;
    }

    s_current_duty = duty;
    return ESP_OK;
}

esp_err_t buzzer_volume_set(bool on) {
    return buzzer_volume_set_level(on ? 100U : 0U);
}

esp_err_t buzzer_volume_set_freq(uint32_t freq_hz) {
    if (!s_initialized) {
        return ESP_ERR_INVALID_STATE;
    }

    if (freq_hz < BUZZER_MIN_FREQ_HZ) {
        freq_hz = BUZZER_MIN_FREQ_HZ;
    } else if (freq_hz > BUZZER_MAX_FREQ_HZ) {
        freq_hz = BUZZER_MAX_FREQ_HZ;
    }

    if (freq_hz == s_current_freq) {
        return ESP_OK;
    }

    esp_err_t ret = ledc_set_freq(BUZZER_LEDC_MODE, BUZZER_LEDC_TIMER, freq_hz);
    if (ret != ESP_OK) {
        return ret;
    }

    s_current_freq = freq_hz;
    return ESP_OK;
}
