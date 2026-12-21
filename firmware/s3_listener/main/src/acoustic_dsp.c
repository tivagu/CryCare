#include"acoustic_dsp.h"
#include<esp_dsp.h>
#include <esp_attr.h>
#include <esp_log.h>
#include <math.h>
#include "cnn3_model_data.h"
// Per-frame active speech/cry threshold for 0.5m - 2.5m INMP441 sensitivity
#define ACOUSTIC_ACTIVE_FRAME_DBFS (-46.0f)
static float hann_win[512];
static float mel_fb[40][257];
static int mel_k_start[40];
static int mel_k_end[40];
static inline float HzToMel(float Hz){
    return 2595.0f * log10f(1.0f + Hz/700.0f);
}
static inline float MelToHz(float Mel){
    return 700.0f * (powf(10.0f, Mel /2595.0f) - 1.0f);
}
__attribute__((aligned(16))) static float fft_buf[512 * 2];
static float power[257];

esp_err_t acoustic_dsp_init(){
    esp_err_t dsp_init = dsps_fft2r_init_fc32(NULL, 512);
    if(dsp_init != ESP_OK) return dsp_init;
    dsps_wind_hann_f32(hann_win, 512);
    float hz_points[42] = {0};
    float mel_min = HzToMel(50.0f);
    float mel_max = HzToMel(7600.0f);
    for (int i = 0; i < 42; i++){
        float mel = mel_min + (mel_max - mel_min) * (float) i / 41.0f;
        hz_points[i] = MelToHz(mel);
    }
    for (int i = 0; i < 40; i++){
        float f_left = hz_points[i];
        float f_center = hz_points[i+1];
        float f_right = hz_points[i+2];
        float enorm = 2.0f / (f_right - f_left);
        int start_k = 257;
        int end_k = 0;

        for (int j = 0; j < 257; j++){
            float f_k = j * 31.25f;
            float w = 0.0f;
            if (f_k >= f_left && f_k <= f_center) w = (f_k - f_left) / (f_center - f_left);
            else if (f_k > f_center && f_k <= f_right) w = (f_right - f_k) / (f_right - f_center);
            mel_fb[i][j] = w * enorm;
            if (w > 0.0f) {
                if (j < start_k) start_k = j;
                if (j > end_k) end_k = j;
            }
        }
        if (start_k > end_k) {
            start_k = 0;
            end_k = 0;
        }
        mel_k_start[i] = start_k;
        mel_k_end[i] = end_k;
    }
    return ESP_OK;
}

void acoustic_dsp_compute_features(const int16_t *pcm, size_t n_samples, acoustic_features_t *out){
    if (!pcm || !out || n_samples < 512) {
        if (out) {
            out->dbfs = -90;
            out->duty_cycle = 0;
            out->f0_hz = 0;
        }
        return;
    }
    int total_frame = n_samples / 512;
    double total_sum_sq = 0.0;
    double max_frame_sq = 0.0;
    size_t best_frame_idx = 0;
    float best_frame_mean = 0.0f;
    size_t active_frame = 0;
    for (int i = 0; i < total_frame; i++){
        int64_t sum = 0;
        for (size_t _ = 0; _ < 512; _++){
            sum += pcm[i * 512 + _];
        }
        float frame_mean = (float)sum / 512.0f;

        double sum_sq = 0.0;
        for (size_t _ = 0; _ < 512; _++){
            double centered = (double)pcm[i * 512 + _] - (double)frame_mean;
            sum_sq += centered * centered;
        }
        if (sum_sq > max_frame_sq){
            max_frame_sq = sum_sq;
            best_frame_idx = i;
            best_frame_mean = frame_mean;
        }
        float rms = sqrtf((float)(sum_sq / 512.0));
        float frame_dbfs = 20.0f * log10f(fmaxf(rms, 1.0f) / 32768.0f);
        if (frame_dbfs > ACOUSTIC_ACTIVE_FRAME_DBFS) active_frame++;
        total_sum_sq += sum_sq;
    }
    float total_rms = sqrtf((float)(total_sum_sq / (double)(total_frame * 512)));
    out->dbfs = (int8_t)(20.0f * log10f(fmaxf(total_rms, 1.0f) / 32768.0f));
    out->duty_cycle = (uint8_t)((active_frame * 100) / total_frame);
    out->f0_hz = 0;
    if (active_frame > 0){
        const int16_t *f = &pcm[best_frame_idx * 512];
        float max_r = 0.0f;
        int best_lag = 0;
        for (int lag = 20; lag <= 80; lag++){
            double num = 0.0;
            double e1 = 0.0;
            double e2 = 0.0;
            for (int n = 0; n < 512 - lag; n++){
                double a = (double)f[n] - (double)best_frame_mean;
                double b = (double)f[n + lag] - (double)best_frame_mean;
                num += a * b;
                e1 += a * a;
                e2 += b * b;
            }
            if (e1 > 0.0 && e2 > 0.0){
                float r = (float)(num / sqrt(e1 * e2));
                if (r > max_r){
                    max_r = r;
                    best_lag = lag;
                }
            }
        }
        if (max_r > 0.3f && best_lag > 0){
            out->f0_hz = (uint16_t)(16000 / best_lag);
        }
    }
}

void acoustic_dsp_compute_log_mel(const int16_t *pcm, size_t samples, int8_t *mel_out){
    if (!pcm || !mel_out || samples == 0) {
        return;
    }
    double sum = 0.0;
    for (size_t i = 0; i < samples; i++){
        sum += (double)pcm[i];
    }
    float mean = (samples > 0) ? (float)(sum / (double)samples) : 0.0f;

    float max_abs = 0.0f;
    for (size_t i = 0; i < samples; i++){
        float abs_val = fabsf((float)pcm[i] - mean);
        if (abs_val > max_abs) max_abs = abs_val;
    }
    float scale = (max_abs > 1e-6f) ? (0.95f / max_abs) : 0.0f;

    for(int t = 0; t < 201; t++){
        float sample = 0.0f;
        for (int i = 0; i < 512; i++){
            int idx = t * 160 - 256 + i;
            if (idx < 0 || idx >= (int)samples) sample = 0.0f;
            else sample = (((float)pcm[idx] - mean) * scale) * hann_win[i];
            fft_buf[2 * i] = sample;
            fft_buf[2 * i + 1] = 0.0f;
        }
        dsps_fft2r_fc32(fft_buf, 512);
        dsps_bit_rev_fc32(fft_buf, 512);
        for (int k = 0; k < 257; k++){
            float re = fft_buf[2 * k];
            float im = fft_buf[2*k+1];
            power[k] = re * re + im * im;
        }
        for (int m = 0; m < 40; m++){
            float mel_power = 0.0f;
            int k_end = mel_k_end[m];
            for(int k = mel_k_start[m]; k <= k_end; k++){
                mel_power += mel_fb[m][k] * power[k];
            }
            float log_mel = 10.0f * log10f(fmaxf(mel_power, 1e-6f));
            float x_norm = (log_mel - ESP32_MEL_MEAN) / ESP32_MEL_STD;
            mel_out[m * 201 + t] = cnn3_quantize_input(x_norm);
        }
    }
}
