#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// A. Anti-False-Positive Cry Detector
// ============================================================================

// Energy gate shared across S3 capture loop and cry_detector_update().
// Calibrated for INMP441 (>> 16) at 0.5m - 2.5m room distances.
#define CRYCARE_DETECTOR_MIN_DBFS (-52)

typedef struct {
    float    base_threshold;
    float    high_conf_threshold;
    uint8_t  min_duty_base;
    uint8_t  min_duty_high;
    uint8_t  consec_hits;
    uint8_t  required_consec_hits;
    uint16_t min_f0_hz;
    uint16_t max_f0_hz;
    uint32_t cooldown_ms;
    uint32_t last_alert_ms;
    bool     has_alerted;
    uint32_t silence_until_ms;
    bool     is_silenced;
} cry_detector_t;

typedef enum {
    CRY_DECISION_NONE = 0,
    CRY_DECISION_PENDING,
    CRY_DECISION_SILENCED_ACK,
    CRY_DECISION_COOLDOWN,
    CRY_DECISION_ALERT
} cry_decision_t;

void cry_detector_init(cry_detector_t *det, float base_threshold);

bool cry_detector_set_threshold(cry_detector_t *det, uint8_t threshold_pct);

bool cry_detector_set_required_consec_hits(cry_detector_t *det, uint8_t hits);

bool cry_detector_set_f0_range(cry_detector_t *det, uint16_t min_hz, uint16_t max_hz);

void cry_detector_trigger_ack_silence(cry_detector_t *det, uint32_t now_ms, uint32_t silence_ms);

cry_decision_t cry_detector_update(cry_detector_t *det,
                                   float conf,
                                   int8_t dbfs,
                                   uint16_t f0_hz,
                                   uint8_t duty_cycle,
                                   uint32_t now_ms);

void cry_detector_mark_alert_sent(cry_detector_t *det, uint32_t now_ms);

// ============================================================================
// B. C3 Escalating Alarm State Machine
// ============================================================================

typedef enum {
    ALARM_STATE_IDLE = 0,
    ALARM_STATE_SOFT,
    ALARM_STATE_ESCALATED
} alarm_state_t;

typedef struct {
    alarm_state_t state;
    uint32_t      start_ms;
    uint32_t      escalation_ms;
    uint32_t      auto_timeout_ms;
} alarm_fsm_t;

void alarm_fsm_init(alarm_fsm_t *fsm, uint32_t escalation_ms, uint32_t auto_timeout_ms);

alarm_state_t alarm_fsm_on_cry(alarm_fsm_t *fsm, uint32_t now_ms);

alarm_state_t alarm_fsm_on_ack(alarm_fsm_t *fsm);

alarm_state_t alarm_fsm_tick(alarm_fsm_t *fsm, uint32_t now_ms);

uint8_t alarm_fsm_get_volume_pct(const alarm_fsm_t *fsm);

// ============================================================================
// C. Safe Zero-Malloc MQTT Command JSON Parser
// ============================================================================

#define CRYCARE_CMD_MAX_PAYLOAD_LEN 256U

typedef enum {
    CRYCARE_CMD_INVALID = 0,
    CRYCARE_CMD_ACK,
    CRYCARE_CMD_SET_THRESHOLD,
    CRYCARE_CMD_PAIR_C3
} crycare_cmd_type_t;

typedef struct {
    crycare_cmd_type_t type;
    uint8_t            threshold_pct;
    uint8_t            peer_mac[6];
} crycare_cmd_t;

bool crycare_parse_mac_str(const char *str, uint8_t mac_out[6]);

bool crycare_parse_cmd_json(const char *payload, size_t len, crycare_cmd_t *out);

// ============================================================================
// D. ESP-NOW Anti-Replay Sliding Window & Sequence Epoch
// ============================================================================

#define CRYCARE_REPLAY_WINDOW_SIZE 32U
#define CRYCARE_SEQ_EPOCH_STRIDE   (1U << 20)

typedef struct {
    bool     initialized;
    uint32_t highest_seq;
    uint32_t window_mask; // bit 0 = highest_seq seen; bit k = (highest_seq - k) seen
} crycare_replay_state_t;

void crycare_replay_init(crycare_replay_state_t *state);

void crycare_replay_reset(crycare_replay_state_t *state);

bool crycare_replay_accept(crycare_replay_state_t *state, uint32_t new_seq);

// ============================================================================
// E. Audio Hop Cadence State Machine (consume_task)
// ============================================================================

typedef struct {
    size_t window_samples;
    size_t hop_samples;
    size_t total_filled;
    size_t hop_counter;
    bool   window_primed;
} crycare_hop_cadence_t;

void crycare_hop_cadence_init(crycare_hop_cadence_t *st, size_t window_samples, size_t hop_samples);

bool crycare_hop_cadence_on_chunk(crycare_hop_cadence_t *st, size_t chunk_samples);

// ============================================================================
// F. Non-Blocking MQTT Alert Queue Contract
// ============================================================================

#define CRYCARE_MQTT_ALERT_QUEUE_DEPTH 4U

typedef struct {
    uint8_t  conf_pct;
    int8_t   dbfs;
    uint16_t f0_hz;
    uint8_t  duty_cycle;
} mqtt_alert_msg_t;

#ifdef __cplusplus
}
#endif
