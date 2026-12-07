#include <stdio.h>
#include <esp_log.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include "crycare_protocols.h"
#include<freertos/queue.h>
#include<math.h>
#include "i2s_mic.h"
#include "espnow_trans.h"
#include "ai_inference.h"
#include"acoustic_dsp.h"
#include"esp_attr.h"
#include<string.h>
static QueueHandle_t audio_queue = NULL;
static const char *TAG = "S3";
static TickType_t cooldown_time = pdMS_TO_TICKS(0);
static bool is_cooldown = false;
static EXT_RAM_BSS_ATTR int16_t ring_buf[32000];
static EXT_RAM_BSS_ATTR int16_t linear_buf[32000];
static EXT_RAM_BSS_ATTR int8_t mel_input[40 *201];



typedef struct{
    int16_t sample[I2S_READ_CHUNK_MAX];
    size_t size;
} audio_chunk_t;

static void produce_task(void *Parameter){
    audio_chunk_t box;
    while(1){
        esp_err_t ret_read = i2s_mic_read(box.sample, I2S_READ_CHUNK_MAX, &box.size);
        if (ret_read != ESP_OK || box.size == 0){
            ESP_LOGE(TAG, "CANNOT READ AUDIO, TRY AGAIN AFTER 32ms");
            vTaskDelay(pdMS_TO_TICKS(32));
            continue;
        }
        xQueueSend(audio_queue, &box, pdMS_TO_TICKS(10));
    }
}
static void consume_task(void *Parameter) {
    audio_chunk_t box;                              // Hộp tạm nhận 512 mẫu (32ms) từ Core 0
    size_t write_idx = 0;                           // Vị trí ghi tiếp theo trong vòng tròn ring_buf (0..31999)
    size_t total_filled = 0;                        // Đếm số mẫu đã nạp lúc mới khởi động (chờ đủ 32,000 mẫu = 2s)
    size_t hop_counter = 0;                         // Đếm số mẫu mới nhận thêm (đủ 16,000 = 1s thì chạy AI 1 lần)
    acoustic_features_t feat = {0};                 // Struct chứa kết quả DSP: dbfs, f0_hz, duty_cycle
    cooldown_time = xTaskGetTickCount();            // Lấy mốc thời gian ban đầu

    while (1) {
        // Chờ nhận gói 512 mẫu từ queue (ngủ không tốn CPU nếu chưa có dữ liệu)
        if (xQueueReceive(audio_queue, &box, portMAX_DELAY) != pdTRUE) {
            continue;
        }

        // 1. Đẩy từng mẫu vừa thu được vào bộ đệm vòng 2 giây (ring_buf)
        for (size_t i = 0; i < box.size; i++) {
            ring_buf[write_idx] = box.sample[i];    // Ghi mẫu mới đè lên mẫu cũ nhất
            write_idx = (write_idx + 1) % 32000;    // Quay vòng về 0 khi chạm 32,000
        }

        // 2. Cập nhật bộ đếm số mẫu đã tích lũy
        if (total_filled < 32000) {
            total_filled += box.size;               // Tích lũy cho đủ 2 giây đầu tiên
        }
        hop_counter += box.size;                    // Cộng dồn bước nhảy (mỗi chunk +512 mẫu)

        // 3. Chưa đủ 2 giây đầu hoặc chưa nhảy đủ 1 giây mới -> quay lại nhận tiếp
        if (total_filled < 32000 || hop_counter < 16000) {
            continue;
        }
        hop_counter = 0;                            // Reset bộ đếm bước nhảy để chờ 1 giây tiếp theo

        // 4. Trải thẳng ring_buf (vòng tròn) sang linear_buf (đúng thứ tự cũ -> mới)
        size_t tail_len = 32000 - write_idx;        // Đoạn từ write_idx đến cuối mảng là dữ liệu cũ hơn
        memcpy(linear_buf, &ring_buf[write_idx], tail_len * sizeof(int16_t));
        if (write_idx > 0) {                        // Đoạn từ 0 đến write_idx-1 là dữ liệu mới hơn, nối vào sau
            memcpy(&linear_buf[tail_len], ring_buf, write_idx * sizeof(int16_t));
        }

        // 5. Tính nhanh dbfs, f0_hz, duty_cycle bằng DSP
        acoustic_dsp_compute_features(linear_buf, 32000, &feat);

        // 6. Energy Gate: Phòng quá yên tĩnh (< -45 dBFS) thì bỏ qua, không chạy AI cho đỡ tốn CPU
        if (feat.dbfs < -35) {
            continue;
        }

        // 7. Tính ảnh phổ Log-Mel (40x201 INT8) rồi chạy mô hình CNN3 lấy xác suất
        acoustic_dsp_compute_log_mel(linear_buf, 32000, mel_input);

        // [DEBUG] Kiểm tra dải giá trị mel_input (8040 bytes) để xem DSP có tạo phổ đúng không
        int8_t q_min = 127;                         // Giá trị nhỏ nhất trong mảng quantized
        int8_t q_max = -128;                        // Giá trị lớn nhất trong mảng quantized
        int32_t q_sum = 0;                          // Tổng dùng để tính giá trị trung bình
        for (int i = 0; i < 40 * 201; i++) {
            if (mel_input[i] < q_min) q_min = mel_input[i];
            if (mel_input[i] > q_max) q_max = mel_input[i];
            q_sum += mel_input[i];
        }
        ESP_LOGI(TAG, "mel_q: min=%d max=%d avg=%ld", q_min, q_max, (long)(q_sum / (40 * 201)));

        float conf = ai_inference_run(mel_input);

        // In toàn bộ thông số ra Monitor để bạn theo dõi và tinh chỉnh ngưỡng thực tế
        ESP_LOGI(TAG, "conf=%.2f | dbfs=%d | f0=%u Hz | duty=%u%%",
                 conf, feat.dbfs, feat.f0_hz, feat.duty_cycle);

        // 8. Kiểm tra hết cooldown 3 giây chưa (không dùng vTaskDelay để queue không bị nghẽn)
        TickType_t now = xTaskGetTickCount();
        if (is_cooldown && (now - cooldown_time < pdMS_TO_TICKS(3000))) {
            continue;                               // Vẫn đang trong 3s nghỉ -> bỏ qua không gửi ESP-NOW
        }
        is_cooldown = false;                        // Đã hết 3s nghỉ -> mở khóa gửi

        // 9. Nếu AI chắc chắn >= 70% (0.70f) là tiếng khóc -> Bắn gói tin sang C3
        if (conf >= 0.70f) {
            uint8_t conf_pct = (uint8_t)(conf * 100.0f); // Đổi 0.70 -> 70 (%) khớp kiểu uint8_t của protocol
            ESP_LOGW(TAG, "CRY_ALERT | conf=%u%% dbfs=%d f0=%uHz duty=%u%%",
                     conf_pct, feat.dbfs, feat.f0_hz, feat.duty_cycle);

            esp_err_t check_send = espnow_trans_send(conf_pct, feat.dbfs, feat.f0_hz, feat.duty_cycle);
            if (check_send != ESP_OK) {
                ESP_LOGE(TAG, "CANNOT SEND TO C3, please try again");
            } else {
                cooldown_time = xTaskGetTickCount(); // Bắt đầu đếm lại 3s nghỉ sau khi gửi thành công
                is_cooldown = true;
            }
        }
    }
}
void app_main(void){
    bool is_mic_ok = false;
    while(!is_mic_ok){
        esp_err_t ret_init = i2s_mic_init();
        if (ret_init != ESP_OK){
            ESP_LOGE(TAG, "Cannot init audio, please try again");
            vTaskDelay(pdMS_TO_TICKS(500));
            // question: how will we init and try to init the code again? using for or while?
        }
        else {
            is_mic_ok = true;
        }
    }
    
    while(1){   
        esp_err_t check_init = espnow_trans_init();
        esp_err_t dsp = acoustic_dsp_init();
        esp_err_t ai = ai_inference_init();
        if (check_init != ESP_OK){
            ESP_LOGE(TAG, "Error, cannot init espnow, please try again");
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        if (dsp != ESP_OK){
            ESP_LOGE(TAG, "ERROR, CANNOT INIT DSP, PLEASE TRY AGAIN");
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        if (ai != ESP_OK){
            ESP_LOGE(TAG, "ERROR, CANNOT INIT AI, PLEASE TRY AGAIN");
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        break;
    }
    audio_queue = xQueueCreate(4, sizeof(audio_chunk_t));
    xTaskCreatePinnedToCore(produce_task, "produce", 4096, NULL, 5, NULL, 0); // 0 mean CORE 0 - 5 mean highest priority
    xTaskCreatePinnedToCore(consume_task, "consume", 8192, NULL, 4, NULL, 1); // 1 mean CORE 1 - 4 mean nearly highest priority
}


        

