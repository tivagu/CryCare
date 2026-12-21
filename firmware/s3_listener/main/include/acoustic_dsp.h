#pragma once
#include <stdint.h>
#include <stddef.h>
#include <esp_err.h>
#include<stddef.h>
typedef struct{
    int8_t dbfs;
    uint16_t f0_hz;
    uint8_t duty_cycle;
} acoustic_features_t;

esp_err_t acoustic_dsp_init();
void acoustic_dsp_compute_features(const int16_t *pcm, size_t n_samples, acoustic_features_t *out);
void acoustic_dsp_compute_log_mel(const int16_t *pcm, size_t n_samples, int8_t *mel_out);

