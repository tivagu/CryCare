/*
 * MEMORY_STRATEGY: tensor_arena (256KB) static in PSRAM (EXT_RAM_BSS_ATTR alignas(16));
 *                  interpreter/tensor pointers & small locals in internal SRAM.
 * MEMORY_BUDGET: SRAM used <= 180/390KB | PSRAM used ~392KB/8MB (tensor_arena 256KB + audio buffers 136KB)
 * STACK_BUDGET: produce_task: 4096B | consume_task: 8192B | control_task: 4096B
 * POWER_STRATEGY: Continuous listening on AC USB-C with FreeRTOS blocked queues + vTaskDelay(20ms) yield;
 *                 Energy Gate skips Mel+CNN3 when dbfs < -40; Light Sleep optional when idle > 5 min.
 * ALLOCATION_POLICY: All allocations static at init only. Zero dynamic allocations in loop/ISR.
 */

#include "ai_inference.h"
#define CRYCARE_DEFINE_MODEL_DATA
#include "cnn3_model_data.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "esp_attr.h"
#include "esp_log.h"
#include <string.h>

static const char *TAG = "AI";

EXT_RAM_BSS_ATTR alignas(16) static uint8_t tensor_arena[256 * 1024];
static tflite::MicroInterpreter *interpreter = nullptr;
static TfLiteTensor *input = nullptr;
static TfLiteTensor *output = nullptr;

esp_err_t ai_inference_init(void) {
    const tflite::Model *model = tflite::GetModel(g_cnn3_model_data);
    if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "[AI_ERR_001] Model schema mismatch: got %lu, expected %d",
                 model ? (unsigned long)model->version() : 0UL,
                 (int)TFLITE_SCHEMA_VERSION);
        return ESP_FAIL;
    }

    static tflite::MicroMutableOpResolver<6> resolver;
    if (resolver.AddConv2D() != kTfLiteOk ||
        resolver.AddDepthwiseConv2D() != kTfLiteOk ||
        resolver.AddMean() != kTfLiteOk ||
        resolver.AddFullyConnected() != kTfLiteOk ||
        resolver.AddLogistic() != kTfLiteOk) {
        ESP_LOGE(TAG, "[AI_ERR_001] Failed to register required TFLM ops");
        return ESP_FAIL;
    }

    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, sizeof(tensor_arena));
    interpreter = &static_interpreter;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "[AI_ERR_001] AllocateTensors failed (arena=%zu bytes)",
                 sizeof(tensor_arena));
        interpreter = nullptr;
        return ESP_FAIL;
    }

    input = interpreter->input(0);
    output = interpreter->output(0);
    if (input == nullptr || output == nullptr || input->bytes != CNN3_INPUT_SIZE) {
        ESP_LOGE(TAG, "[AI_ERR_001] Input tensor mismatch: got %zu, expected %u",
                 input ? input->bytes : (size_t)0, (unsigned)CNN3_INPUT_SIZE);
        interpreter = nullptr;
        input = nullptr;
        output = nullptr;
        return ESP_FAIL;
    }

    ESP_LOGI(TAG, "[AI_INFO_001] TFLM ready | output_bytes=%zu arena_used=%zu/%zu",
             output->bytes, interpreter->arena_used_bytes(), sizeof(tensor_arena));
    return ESP_OK;
}

float ai_inference_run(const int8_t *mel_quantized) {
    if (interpreter == nullptr || input == nullptr || output == nullptr || mel_quantized == nullptr) {
        return -1.0f;
    }
    memcpy(input->data.int8, mel_quantized, CNN3_INPUT_SIZE);
    if (interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "[AI_ERR_001] TFLM Invoke failed");
        return -1.0f;
    }
    if (output->bytes == 1) {
        return cnn3_dequantize_output(output->data.int8[0]);
    }
    if (output->bytes == 2) {
        return cnn3_dequantize_output(output->data.int8[1]);
    }
    return -1.0f;
}

size_t ai_inference_get_arena_used_bytes(void) {
    if (interpreter == nullptr) {
        return 0U;
    }
    return interpreter->arena_used_bytes();
}
