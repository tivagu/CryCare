#pragma once
#include <esp_err.h>
#ifdef __cplusplus // c++ mặc định có cplusplus, và cpp khác c ở điểm đọc hàm, nên dùng cách này để compile của C++ không lỗi
extern "C" {
#endif
esp_err_t ai_inference_init(void);
float ai_inference_run(const int8_t *mel_quantized);
#ifdef __cplusplus
}
#endif