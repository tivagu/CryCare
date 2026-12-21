#include "audio_alert.h"

#include <esp_log.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#define TAG "C3_AUDIO"

#if C3_AUDIO_USE_MAX98357A == 0

// ============================================================================
// Backend 0: Passive Piezo Buzzer via LEDC PWM (GPIO 4)
// ============================================================================
#include "buzzer_volume.h"

esp_err_t audio_alert_init(void) {
    esp_err_t ret = buzzer_volume_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Buzzer LEDC init failed: %s", esp_err_to_name(ret));
        return ret;
    }
    ESP_LOGI(TAG, "Audio backend: BUZZER PWM (GPIO %d, %u Hz)",
             C3_BUZZER_GPIO, (unsigned)C3_BUZZER_DEFAULT_HZ);
    return ESP_OK;
}

void audio_alert_stop(void) {
    (void)buzzer_volume_set_level(0U);
    (void)buzzer_volume_set_freq(C3_BUZZER_DEFAULT_HZ);
}

void audio_alert_play_beep(uint16_t freq_hz, uint16_t duration_ms, uint8_t volume_pct) {
    if (duration_ms == 0U || volume_pct == 0U) {
        return;
    }
    if (duration_ms > 500U) {
        duration_ms = 500U;
    }

    (void)buzzer_volume_set_freq((uint32_t)freq_hz);
    (void)buzzer_volume_set_level(volume_pct);
    vTaskDelay(pdMS_TO_TICKS(duration_ms));
    (void)buzzer_volume_set_level(0U);
    (void)buzzer_volume_set_freq(C3_BUZZER_DEFAULT_HZ);
}

void audio_alert_alarm_step(uint8_t volume_pct, bool escalated, uint32_t elapsed_ms) {
    if (volume_pct == 0U) {
        audio_alert_stop();
        return;
    }

    (void)buzzer_volume_set_freq(C3_BUZZER_DEFAULT_HZ);

    // SOFT (50%): 200ms ON / 400ms OFF (600ms cycle)
    // ESCALATED (100%): 180ms ON / 120ms OFF (300ms cycle)
    const uint32_t on_ms    = escalated ? 180U : 200U;
    const uint32_t cycle_ms = escalated ? 300U : 600U;
    const bool tone_on      = ((elapsed_ms % cycle_ms) < on_ms);

    (void)buzzer_volume_set_level(tone_on ? volume_pct : 0U);
}

#else

// ============================================================================
// Backend 1: MAX98357A I2S Class-D Amplifier (16 kHz, 16-bit, Mono, Zero-Malloc)
// ============================================================================
#include <driver/i2s_std.h>
#include <math.h>
#include <string.h>

#define I2S_SAMPLE_RATE_HZ      16000U
#define I2S_CHUNK_MS            20U
#define I2S_CHUNK_SAMPLES       ((I2S_SAMPLE_RATE_HZ * I2S_CHUNK_MS) / 1000U) // 320 samples = 640 bytes
#define I2S_FADE_SAMPLES        80U   // 5ms linear fade-in/fade-out @ 16kHz (anti-pop / anti-brownout)
#define I2S_WRITE_TIMEOUT_MS    40U

#define SINE_LUT_SIZE           256U
#define CHIME_TONE_LOW_HZ       880U  // A5
#define CHIME_TONE_HIGH_HZ      1046U // C6

static i2s_chan_handle_t s_tx_handle = NULL;
static bool              s_i2s_ready = false;
static bool              s_is_sounding = false;

static int16_t  s_sine_lut[SINE_LUT_SIZE];
static int16_t  s_pcm_buf[I2S_CHUNK_SAMPLES];
static int16_t  s_silence_buf[I2S_CHUNK_SAMPLES];

static uint32_t s_phase_q24 = 0U;
static uint32_t s_env_pos   = 0U; // 0..I2S_FADE_SAMPLES smooth envelope

static int32_t volume_pct_to_peak_amp(uint8_t volume_pct) {
    if (volume_pct == 0U) {
        return 0;
    }
    if (volume_pct > 100U) {
        volume_pct = 100U;
    }
    // 50% (SOFT) -> 12000; 100% (ESCALATED) -> 28000 (loud & clean, no clipping)
    if (volume_pct <= 60U) {
        return (int32_t)volume_pct * 240;
    }
    return 14400 + ((int32_t)(volume_pct - 60U) * 340);
}

static void render_sine_chunk(uint16_t freq_hz, int32_t peak_amp, bool target_on) {
    const uint32_t phase_inc = (uint32_t)(((uint64_t)freq_hz << 24) / I2S_SAMPLE_RATE_HZ);

    for (uint32_t i = 0U; i < I2S_CHUNK_SAMPLES; i++) {
        if (target_on) {
            if (s_env_pos < I2S_FADE_SAMPLES) {
                s_env_pos++;
            }
        } else {
            if (s_env_pos > 0U) {
                s_env_pos--;
            }
        }

        if (s_env_pos == 0U || peak_amp <= 0) {
            s_pcm_buf[i] = 0;
        } else {
            uint32_t lut_idx = (s_phase_q24 >> 16) & (SINE_LUT_SIZE - 1U);
            int32_t  sample  = (int32_t)s_sine_lut[lut_idx];
            // Scale by peak_amp / 32767 and fade envelope / I2S_FADE_SAMPLES
            int32_t scaled = (sample * peak_amp) >> 15;
            scaled = (scaled * (int32_t)s_env_pos) / (int32_t)I2S_FADE_SAMPLES;
            if (scaled > 32767) {
                scaled = 32767;
            } else if (scaled < -32768) {
                scaled = -32768;
            }
            s_pcm_buf[i] = (int16_t)scaled;
            s_phase_q24 += phase_inc;
        }
    }
}

static void write_i2s_buffer(const int16_t *buf, size_t byte_len) {
    if (!s_i2s_ready || s_tx_handle == NULL) {
        return;
    }
    size_t bytes_written = 0U;
    (void)i2s_channel_write(s_tx_handle, buf, byte_len, &bytes_written, I2S_WRITE_TIMEOUT_MS);
}

esp_err_t audio_alert_init(void) {
    if (s_i2s_ready) {
        return ESP_OK;
    }

    // Precompute 256-entry static sine LUT once at init (ZERO runtime heap/sinf)
    const float two_pi = 6.28318530718f;
    for (uint32_t i = 0U; i < SINE_LUT_SIZE; i++) {
        float angle = (two_pi * (float)i) / (float)SINE_LUT_SIZE;
        float val   = sinf(angle) * 32767.0f;
        s_sine_lut[i] = (int16_t)val;
    }
    memset(s_silence_buf, 0, sizeof(s_silence_buf));
    memset(s_pcm_buf, 0, sizeof(s_pcm_buf));

    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num  = 4U;
    chan_cfg.dma_frame_num = I2S_CHUNK_SAMPLES;
    chan_cfg.auto_clear    = true;

    esp_err_t ret = i2s_new_channel(&chan_cfg, &s_tx_handle, NULL);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "i2s_new_channel failed: %s", esp_err_to_name(ret));
        return ret;
    }

    i2s_std_config_t std_cfg = {
        .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(I2S_SAMPLE_RATE_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = (gpio_num_t)C3_I2S_BCLK_GPIO,
            .ws   = (gpio_num_t)C3_I2S_LRC_GPIO,
            .dout = (gpio_num_t)C3_I2S_DIN_GPIO,
            .din  = I2S_GPIO_UNUSED,
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv   = false,
            },
        },
    };

    ret = i2s_channel_init_std_mode(s_tx_handle, &std_cfg);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "i2s_channel_init_std_mode failed: %s", esp_err_to_name(ret));
        (void)i2s_del_channel(s_tx_handle);
        s_tx_handle = NULL;
        return ret;
    }

    ret = i2s_channel_enable(s_tx_handle);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "i2s_channel_enable failed: %s", esp_err_to_name(ret));
        (void)i2s_del_channel(s_tx_handle);
        s_tx_handle = NULL;
        return ret;
    }

    s_phase_q24   = 0U;
    s_env_pos     = 0U;
    s_is_sounding = false;
    s_i2s_ready   = true;

    // Prime DMA with one silent frame so speaker stays pop-free
    write_i2s_buffer(s_silence_buf, sizeof(s_silence_buf));

    ESP_LOGI(TAG, "Audio backend: MAX98357A I2S (BCLK=%d, LRC=%d, DIN=%d, %uHz 16-bit Mono)",
             C3_I2S_BCLK_GPIO, C3_I2S_LRC_GPIO, C3_I2S_DIN_GPIO, (unsigned)I2S_SAMPLE_RATE_HZ);
    return ESP_OK;
}

void audio_alert_stop(void) {
    if (!s_i2s_ready) {
        return;
    }

    if (s_env_pos > 0U) {
        // Graceful 5ms fade-out into silence to prevent speaker pop
        render_sine_chunk(CHIME_TONE_LOW_HZ, 12000, false);
        write_i2s_buffer(s_pcm_buf, sizeof(s_pcm_buf));
    }

    if (s_is_sounding) {
        write_i2s_buffer(s_silence_buf, sizeof(s_silence_buf));
        s_is_sounding = false;
    }
    s_env_pos   = 0U;
    s_phase_q24 = 0U;
}

void audio_alert_play_beep(uint16_t freq_hz, uint16_t duration_ms, uint8_t volume_pct) {
    if (!s_i2s_ready || duration_ms == 0U || volume_pct == 0U) {
        return;
    }
    if (duration_ms > 500U) {
        duration_ms = 500U;
    }

    const int32_t  amp    = volume_pct_to_peak_amp(volume_pct);
    uint32_t       chunks = ((uint32_t)duration_ms + I2S_CHUNK_MS - 1U) / I2S_CHUNK_MS;
    if (chunks == 0U) {
        chunks = 1U;
    }

    s_env_pos   = 0U;
    s_phase_q24 = 0U;
    for (uint32_t c = 0U; c < chunks; c++) {
        const uint32_t phase_inc = (uint32_t)(((uint64_t)freq_hz << 24) / I2S_SAMPLE_RATE_HZ);
        const bool is_last_chunk = (c + 1U == chunks);

        for (uint32_t i = 0U; i < I2S_CHUNK_SAMPLES; i++) {
            bool fade_out = is_last_chunk && (i >= (I2S_CHUNK_SAMPLES - I2S_FADE_SAMPLES));
            if (fade_out) {
                if (s_env_pos > 0U) {
                    s_env_pos--;
                }
            } else if (s_env_pos < I2S_FADE_SAMPLES) {
                s_env_pos++;
            }

            uint32_t lut_idx = (s_phase_q24 >> 16) & (SINE_LUT_SIZE - 1U);
            int32_t  sample  = ((int32_t)s_sine_lut[lut_idx] * amp) >> 15;
            sample = (sample * (int32_t)s_env_pos) / (int32_t)I2S_FADE_SAMPLES;
            s_pcm_buf[i] = (int16_t)sample;
            s_phase_q24 += phase_inc;
        }
        write_i2s_buffer(s_pcm_buf, sizeof(s_pcm_buf));
    }

    s_env_pos = 0U;
    write_i2s_buffer(s_silence_buf, sizeof(s_silence_buf));
    s_is_sounding = false;
}

void audio_alert_alarm_step(uint8_t volume_pct, bool escalated, uint32_t elapsed_ms) {
    if (!s_i2s_ready) {
        return;
    }
    if (volume_pct == 0U) {
        audio_alert_stop();
        return;
    }

    // SOFT (50%):      300ms two-tone chime (880Hz/1046Hz) / 500ms pause (800ms cycle)
    // ESCALATED (100%): 200ms urgent chime  (880Hz/1046Hz) / 150ms pause (350ms cycle)
    const uint32_t chime_ms = escalated ? 200U : 300U;
    const uint32_t pause_ms = escalated ? 150U : 500U;
    const uint32_t cycle_ms = chime_ms + pause_ms;
    const uint32_t phase_ms = elapsed_ms % cycle_ms;

    const int32_t amp = volume_pct_to_peak_amp(volume_pct);

    if (phase_ms < chime_ms) {
        const uint16_t freq_hz = (phase_ms < (chime_ms / 2U))
                                     ? CHIME_TONE_LOW_HZ
                                     : CHIME_TONE_HIGH_HZ;
        // Start smooth fade-out in the final 20ms slice of the chime pulse
        const bool target_on = (phase_ms + I2S_CHUNK_MS <= chime_ms);
        render_sine_chunk(freq_hz, amp, target_on);
        write_i2s_buffer(s_pcm_buf, sizeof(s_pcm_buf));
        s_is_sounding = true;
    } else if (s_env_pos > 0U) {
        // Finish fading down to zero smoothly
        render_sine_chunk(CHIME_TONE_HIGH_HZ, amp, false);
        write_i2s_buffer(s_pcm_buf, sizeof(s_pcm_buf));
        s_is_sounding = true;
    } else {
        // Write 20ms zero-sample silence buffer so I2S never emits static noise
        write_i2s_buffer(s_silence_buf, sizeof(s_silence_buf));
        s_is_sounding = false;
    }
}

#endif
