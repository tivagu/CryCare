#include "ai_inference.h"
#include "cnn3_model_data.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include"tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "esp_attr.h"
#include "esp_log.h"
#include<string.h>
static const char* TAG = "AI";
EXT_RAM_BSS_ATTR alignas(16) static uint8_t tensor_arena[256 * 1024];
static tflite::MicroInterpreter *interpreter = nullptr;
static TfLiteTensor *input = nullptr;
static TfLiteTensor *output = nullptr;


esp_err_t ai_inference_init(){
    const tflite::Model *model = tflite::GetModel(g_cnn3_model_data);
    if(model->version() != TFLITE_SCHEMA_VERSION){
        ESP_LOGE(TAG, "Cannot init and run AI!");
        return ESP_FAIL;
    }
    static tflite::MicroMutableOpResolver<10> resolver;
    resolver.AddConv2D();
    resolver.AddMaxPool2D();
    resolver.AddAveragePool2D();
    resolver.AddShape();
    resolver.AddStridedSlice();
    resolver.AddPack();
    resolver.AddReshape();
    resolver.AddFullyConnected();
    resolver.AddLogistic();
    static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, sizeof(tensor_arena));
    interpreter = &static_interpreter;
    if (interpreter->AllocateTensors() != kTfLiteOk){
        ESP_LOGE(TAG, "fail to init AI");
        return ESP_FAIL;
    }
    input = interpreter->input(0);
    output = interpreter->output(0);
    if(input->bytes != CNN3_INPUT_SIZE){
        ESP_LOGE(TAG, "cannot match DS-CNN size");
        return ESP_FAIL;
    }
    ESP_LOGI(TAG, "AI BYTES: %d AND %d", output->bytes, interpreter->arena_used_bytes());
    return ESP_OK;
}

float ai_inference_run(const int8_t *mel_quantized){
    if (!interpreter || !input || !output || !mel_quantized) return -1.0f;
    memcpy(input->data.int8, mel_quantized, CNN3_INPUT_SIZE);
    if(interpreter->Invoke() != kTfLiteOk) return -1.0f;
    if(output->bytes == 1) return cnn3_dequantize_output(output->data.int8[0]);
    if(output->bytes == 2) return cnn3_dequantize_output(output->data.int8[1]);
    return -1.0f;
}
