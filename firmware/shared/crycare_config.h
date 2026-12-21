#pragma once

// ============================================================================
// CryCare Shared Configuration (ESP32-S3 & ESP32-C3)
// ============================================================================
// NOTE:
// - NEVER commit real Wi-Fi or MQTT passwords into this header.
// - Production credentials are stored in NVS (namespace "crycare") via
//   crycare_nvs.h / BLE Provisioning. Values below are dev placeholders ONLY.
// ============================================================================

#define CRYCARE_FW_VERSION              "1.1.0"

// Dev fallback placeholders ONLY (ESP32 supports 2.4 GHz Wi-Fi only)
#define CRYCARE_WIFI_SSID               "YOUR_WIFI_SSID"
#define CRYCARE_WIFI_PASS               "YOUR_WIFI_PASSWORD"

// EMQX Cloud Serverless (Port 8883 TLS mqtts://)
#define CRYCARE_MQTT_URI                "mqtts://sfa41184.ala.asia-southeast1.emqxsl.com:8883"
#define CRYCARE_MQTT_CLIENT_ID          "crycare_s3_1"
#define CRYCARE_MQTT_USER               "crycare_s3_1"
#define CRYCARE_MQTT_PASS               "YOUR_MQTT_PASSWORD"

// MQTT Topics
#define CRYCARE_MQTT_TOPIC_ALERT        "crycare/s3/alert"
#define CRYCARE_MQTT_TOPIC_STATUS       "crycare/s3/status"
#define CRYCARE_MQTT_TOPIC_CMD          "crycare/s3/cmd"
#define CRYCARE_MQTT_TOPIC_CARE         "crycare/c3/care"
#define CRYCARE_MQTT_TOPIC_HEALTH       "crycare/s3/health"

// Shared Timing & Threshold Constants
#define CRYCARE_COOLDOWN_MS             3000U
#define CRYCARE_ACK_SILENCE_MS          120000U // 2 min silence after caregiver ACK
#define CRYCARE_ALARM_ESCALATION_MS     60000U  // 60s SOFT (50%) -> ESCALATED (100%)
#define CRYCARE_ALARM_AUTO_TIMEOUT_MS   180000U // 3 min max continuous ring safety cap
#define CRYCARE_HEALTH_INTERVAL_MS      300000U // 5 min health metrics interval
#define CRYCARE_WIFI_PROVISION_DELAY_MS 45000U  // Auto-flag provisioning after 45s offline
