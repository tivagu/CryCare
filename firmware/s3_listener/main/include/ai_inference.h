#pragma once

#include <stddef.h>
#include <stdint.h>
#include <esp_err.h>

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t ai_inference_init(void);
float ai_inference_run(const int8_t *mel_quantized);
size_t ai_inference_get_arena_used_bytes(void);

#ifdef __cplusplus
}
#endif
