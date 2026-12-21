#include "button_ctrl.h"

#include <driver/gpio.h>
#include <esp_log.h>
#include <esp_task_wdt.h>
#include <freertos/task.h>
#include <stdint.h>

#define TAG "C3_BTN"

#define BTN_POLL_MS             20U
#define BTN_DEBOUNCE_TICKS      2U   // 2 * 20ms = 40ms debounce
#define BTN_ACK_LONG_TICKS      125U // 125 * 20ms = 2500ms long press

#define BTN_TASK_STACK_BYTES    3072U
#define BTN_TASK_PRIORITY       4U

typedef struct {
    gpio_num_t gpio;
    bool       stable_pressed;
    uint8_t    debounce_cnt;
    uint16_t   held_ticks;
    bool       long_fired;
} btn_state_t;

static QueueHandle_t s_btn_queue = NULL;
static bool          s_initialized = false;
static bool          s_led_state   = false;

// Static FreeRTOS task storage (ZERO heap allocation)
static StackType_t  s_btn_task_stack[BTN_TASK_STACK_BYTES] __attribute__((aligned(16)));
static StaticTask_t s_btn_task_tcb;

static void post_btn_event(c3_btn_event_t evt) {
    if (s_btn_queue == NULL) {
        return;
    }
    if (xQueueSend(s_btn_queue, &evt, 0) != pdTRUE) {
        ESP_LOGW(TAG, "Button event queue full, dropped evt=%d", (int)evt);
    }
}

static bool debounce_update(btn_state_t *btn, bool *pressed_edge, bool *released_edge) {
    *pressed_edge  = false;
    *released_edge = false;

    // Active-Low button: level 0 means pressed
    bool raw_pressed = (gpio_get_level(btn->gpio) == 0);

    if (raw_pressed != btn->stable_pressed) {
        btn->debounce_cnt++;
        if (btn->debounce_cnt >= BTN_DEBOUNCE_TICKS) {
            btn->stable_pressed = raw_pressed;
            btn->debounce_cnt   = 0U;
            if (raw_pressed) {
                btn->held_ticks = 0U;
                btn->long_fired = false;
                *pressed_edge   = true;
            } else {
                *released_edge = true;
            }
        }
    } else {
        btn->debounce_cnt = 0U;
        if (btn->stable_pressed && btn->held_ticks < 60000U) {
            btn->held_ticks++;
        }
    }

    return btn->stable_pressed;
}

static void button_task(void *arg) {
    (void)arg;

    btn_state_t btn_ack = {
        .gpio           = (gpio_num_t)C3_BTN_ACK_GPIO,
        .stable_pressed = false,
        .debounce_cnt   = 0U,
        .held_ticks     = 0U,
        .long_fired     = false
    };
    btn_state_t btn_feed = {
        .gpio           = (gpio_num_t)C3_BTN_FEED_GPIO,
        .stable_pressed = false,
        .debounce_cnt   = 0U,
        .held_ticks     = 0U,
        .long_fired     = false
    };
    btn_state_t btn_diaper = {
        .gpio           = (gpio_num_t)C3_BTN_DIAPER_GPIO,
        .stable_pressed = false,
        .debounce_cnt   = 0U,
        .held_ticks     = 0U,
        .long_fired     = false
    };

    bool wdt_subscribed = false;
    esp_err_t wdt_status = esp_task_wdt_status(NULL);
    if (wdt_status == ESP_OK) {
        wdt_subscribed = true;
    } else if (wdt_status == ESP_ERR_NOT_FOUND) {
        esp_err_t wdt_ret = esp_task_wdt_add(NULL);
        wdt_subscribed = (wdt_ret == ESP_OK);
        if (!wdt_subscribed) {
            ESP_LOGW(TAG, "TWDT subscribe skipped for button_task: %s", esp_err_to_name(wdt_ret));
        }
    } else {
        ESP_LOGW(TAG, "TWDT unavailable for button_task: %s", esp_err_to_name(wdt_status));
    }

    while (1) {
        if (wdt_subscribed) {
            (void)esp_task_wdt_reset();
        }

        // 1. ACK button: short press (< 2.5s on release) vs long press (>= 2.5s held)
        bool ack_pressed_edge  = false;
        bool ack_released_edge = false;
        bool ack_held = debounce_update(&btn_ack, &ack_pressed_edge, &ack_released_edge);
        (void)ack_pressed_edge;
        if (ack_held && !btn_ack.long_fired && btn_ack.held_ticks >= BTN_ACK_LONG_TICKS) {
            btn_ack.long_fired = true;
            post_btn_event(BTN_EVT_ACK_LONG);
        } else if (ack_released_edge && !btn_ack.long_fired) {
            post_btn_event(BTN_EVT_ACK_SHORT);
        }

        // 2. FEED button: immediate trigger on debounced press edge
        bool feed_pressed_edge  = false;
        bool feed_released_edge = false;
        (void)debounce_update(&btn_feed, &feed_pressed_edge, &feed_released_edge);
        (void)feed_released_edge;
        if (feed_pressed_edge) {
            post_btn_event(BTN_EVT_FEED_SHORT);
        }

        // 3. DIAPER button: immediate trigger on debounced press edge
        bool diaper_pressed_edge  = false;
        bool diaper_released_edge = false;
        (void)debounce_update(&btn_diaper, &diaper_pressed_edge, &diaper_released_edge);
        (void)diaper_released_edge;
        if (diaper_pressed_edge) {
            post_btn_event(BTN_EVT_DIAPER_SHORT);
        }

        vTaskDelay(pdMS_TO_TICKS(BTN_POLL_MS));
    }
}

void button_ctrl_set_ack_led(bool on) {
    if (!s_initialized) {
        return;
    }
    if (on == s_led_state) {
        return;
    }
    s_led_state = on;
    int level = C3_LED_ACK_ACTIVE_LOW ? (on ? 0 : 1) : (on ? 1 : 0);
    (void)gpio_set_level((gpio_num_t)C3_LED_ACK_GPIO, level);
}

esp_err_t button_ctrl_init(QueueHandle_t btn_event_queue) {
    if (btn_event_queue == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    if (s_initialized) {
        return ESP_OK;
    }

    s_btn_queue = btn_event_queue;

    const gpio_config_t btn_cfg = {
        .pin_bit_mask = (1ULL << C3_BTN_ACK_GPIO) |
                        (1ULL << C3_BTN_FEED_GPIO) |
                        (1ULL << C3_BTN_DIAPER_GPIO),
        .mode         = GPIO_MODE_INPUT,
        .pull_up_en   = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type    = GPIO_INTR_DISABLE
    };
    esp_err_t ret = gpio_config(&btn_cfg);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Button GPIO config failed: %s", esp_err_to_name(ret));
        return ret;
    }

    const gpio_config_t led_cfg = {
        .pin_bit_mask = (1ULL << C3_LED_ACK_GPIO),
        .mode         = GPIO_MODE_OUTPUT,
        .pull_up_en   = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type    = GPIO_INTR_DISABLE
    };
    ret = gpio_config(&led_cfg);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "ACK LED GPIO config failed: %s", esp_err_to_name(ret));
        return ret;
    }

    // Drive LED off initially
    s_led_state = true; // force write on next call
    s_initialized = true;
    button_ctrl_set_ack_led(false);

    TaskHandle_t task_handle = xTaskCreateStatic(
        button_task,
        "button_task",
        BTN_TASK_STACK_BYTES,
        NULL,
        BTN_TASK_PRIORITY,
        s_btn_task_stack,
        &s_btn_task_tcb
    );
    if (task_handle == NULL) {
        s_initialized = false;
        ESP_LOGE(TAG, "Failed to create static button_task");
        return ESP_ERR_NO_MEM;
    }

    ESP_LOGI(TAG, "Buttons initialized: ACK=GPIO%d, FEED=GPIO%d, DIAPER=GPIO%d, LED=GPIO%d (active_%s)",
             C3_BTN_ACK_GPIO, C3_BTN_FEED_GPIO, C3_BTN_DIAPER_GPIO, C3_LED_ACK_GPIO,
             C3_LED_ACK_ACTIVE_LOW ? "LOW" : "HIGH");
    return ESP_OK;
}
