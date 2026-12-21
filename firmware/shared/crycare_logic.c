#include "crycare_logic.h"

#include <ctype.h>
#include <string.h>

// ============================================================================
// Internal Helpers
// ============================================================================

static bool is_nan_f32(float x) {
    return (x != x);
}

static float compute_high_conf_threshold(float base_threshold) {
    float hc = base_threshold + 0.12f;
    if (hc < 0.85f) {
        hc = 0.85f;
    }
    if (hc > 0.95f) {
        hc = 0.95f;
    }
    return hc;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return (int)(c - '0');
    }
    if (c >= 'a' && c <= 'f') {
        return (int)(c - 'a') + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return (int)(c - 'A') + 10;
    }
    return -1;
}

static const char *skip_ws(const char *p) {
    while (*p != '\0' && isspace((unsigned char)*p)) {
        p++;
    }
    return p;
}

static const char *skip_json_string(const char *p) {
    if (*p != '"') {
        return NULL;
    }
    p++;
    while (*p != '\0') {
        if (*p == '\\') {
            p++;
            if (*p == '\0') {
                return NULL;
            }
            p++;
            continue;
        }
        if (*p == '"') {
            return p + 1;
        }
        p++;
    }
    return NULL;
}

static const char *skip_json_value(const char *p) {
    p = skip_ws(p);
    if (*p == '"') {
        return skip_json_string(p);
    }
    if (*p == '{' || *p == '[') {
        int depth = 0;
        while (*p != '\0') {
            if (*p == '"') {
                p = skip_json_string(p);
                if (p == NULL) {
                    return NULL;
                }
                continue;
            }
            if (*p == '{' || *p == '[') {
                depth++;
            } else if (*p == '}' || *p == ']') {
                depth--;
                if (depth == 0) {
                    return p + 1;
                }
            }
            p++;
        }
        return NULL;
    }
    while (*p != '\0' && *p != ',' && *p != '}' && *p != ']') {
        p++;
    }
    return p;
}

static const char *json_find_top_level_key(const char *json, const char *key) {
    size_t key_len = strlen(key);
    const char *p = skip_ws(json);
    if (*p != '{') {
        return NULL;
    }
    p++;

    while (*p != '\0') {
        p = skip_ws(p);
        if (*p == '}') {
            return NULL;
        }
        if (*p != '"') {
            return NULL;
        }

        const char *kstart = p + 1;
        const char *kend = skip_json_string(p);
        if (kend == NULL) {
            return NULL;
        }
        size_t cur_klen = (size_t)((kend - 1) - kstart);
        p = skip_ws(kend);
        if (*p != ':') {
            return NULL;
        }
        p = skip_ws(p + 1);

        if (cur_klen == key_len && memcmp(kstart, key, key_len) == 0) {
            return p;
        }

        p = skip_json_value(p);
        if (p == NULL) {
            return NULL;
        }
        p = skip_ws(p);
        if (*p == ',') {
            p++;
        } else if (*p == '}') {
            return NULL;
        } else {
            return NULL;
        }
    }

    return NULL;
}

static bool json_extract_string(const char *val_start, char *out_str, size_t out_size) {
    if (val_start == NULL || out_str == NULL || out_size < 2U) {
        return false;
    }
    const char *p = skip_ws(val_start);
    if (*p != '"') {
        return false;
    }
    p++;

    size_t idx = 0U;
    while (*p != '\0' && *p != '"') {
        if ((unsigned char)*p < 0x20U || *p == '\\') {
            return false;
        }
        if (idx + 1U >= out_size) {
            return false;
        }
        out_str[idx++] = *p++;
    }

    if (*p != '"') {
        return false;
    }
    out_str[idx] = '\0';

    p = skip_ws(p + 1);
    return (*p == ',' || *p == '}');
}

static bool json_extract_uint(const char *val_start, uint32_t *val_out) {
    if (val_start == NULL || val_out == NULL) {
        return false;
    }
    const char *p = skip_ws(val_start);
    if (!isdigit((unsigned char)*p)) {
        return false;
    }

    uint32_t val = 0U;
    while (isdigit((unsigned char)*p)) {
        if (val > 1000000U) {
            return false;
        }
        val = (val * 10U) + (uint32_t)(*p - '0');
        p++;
    }

    p = skip_ws(p);
    if (*p != ',' && *p != '}') {
        return false;
    }

    *val_out = val;
    return true;
}

// ============================================================================
// A. Anti-False-Positive Cry Detector
// ============================================================================

void cry_detector_init(cry_detector_t *det, float base_threshold) {
    if (det == NULL) {
        return;
    }

    float base = base_threshold;
    if (is_nan_f32(base) || base < 0.50f || base > 0.95f) {
        base = 0.72f;
    }

    det->base_threshold       = base;
    det->high_conf_threshold  = compute_high_conf_threshold(base);
    det->min_duty_base        = 12U;
    det->min_duty_high        = 15U;
    det->consec_hits          = 0U;
    det->required_consec_hits = 3U;
    det->min_f0_hz            = 200U;
    det->max_f0_hz            = 800U;
    det->cooldown_ms          = 3000U;
    det->last_alert_ms        = 0U;
    det->has_alerted          = false;
    det->silence_until_ms     = 0U;
    det->is_silenced          = false;
}

bool cry_detector_set_threshold(cry_detector_t *det, uint8_t threshold_pct) {
    if (det == NULL || threshold_pct < 50U || threshold_pct > 95U) {
        return false;
    }

    det->base_threshold      = (float)threshold_pct / 100.0f;
    det->high_conf_threshold = compute_high_conf_threshold(det->base_threshold);
    return true;
}

bool cry_detector_set_required_consec_hits(cry_detector_t *det, uint8_t hits) {
    if (det == NULL || hits < 2U || hits > 10U) {
        return false;
    }

    det->required_consec_hits = hits;
    return true;
}

bool cry_detector_set_f0_range(cry_detector_t *det, uint16_t min_hz, uint16_t max_hz) {
    if (det == NULL || min_hz < 80U || max_hz > 2000U || min_hz >= max_hz) {
        return false;
    }

    det->min_f0_hz = min_hz;
    det->max_f0_hz = max_hz;
    return true;
}

void cry_detector_trigger_ack_silence(cry_detector_t *det, uint32_t now_ms, uint32_t silence_ms) {
    if (det == NULL) {
        return;
    }

    det->consec_hits = 0U;
    if (silence_ms == 0U) {
        det->silence_until_ms = now_ms;
        det->is_silenced      = false;
        return;
    }

    det->silence_until_ms = now_ms + silence_ms;
    det->is_silenced      = true;
}

cry_decision_t cry_detector_update(cry_detector_t *det,
                                   float conf,
                                   int8_t dbfs,
                                   uint16_t f0_hz,
                                   uint8_t duty_cycle,
                                   uint32_t now_ms) {
    if (det == NULL) {
        return CRY_DECISION_NONE;
    }

    // 1. Check caregiver ACK silence window first (wrap-safe signed delta)
    if (det->is_silenced) {
        if ((int32_t)(det->silence_until_ms - now_ms) > 0) {
            det->consec_hits = 0U;
            return CRY_DECISION_SILENCED_ACK;
        }
        det->is_silenced = false;
    }

    // 2. Energy & validity gate (reject quiet frames, NaN, negative, +INF, or > 1.0)
    if (dbfs < CRYCARE_DETECTOR_MIN_DBFS || is_nan_f32(conf) || conf < 0.0f || conf > 1.0f) {
        det->consec_hits = 0U;
        return CRY_DECISION_NONE;
    }

    // 3. Multi-window confirmation with unconditional F0 and duty-cycle gating:
    //    - High-conf (>= high_conf_threshold, duty >= 15%, valid f0) triggers in 2 windows (fast response)
    //    - Moderate-conf (>= base_threshold, duty >= 12%, valid f0) triggers in required_consec_hits (default 3)
    //    - Single-window bursts are ALWAYS blocked (no 1-hit bypass).
    bool is_candidate = false;
    bool f0_valid = (f0_hz >= det->min_f0_hz && f0_hz <= det->max_f0_hz);
    if (conf >= det->base_threshold && duty_cycle >= det->min_duty_base && f0_valid) {
        if (det->consec_hits < 255U) {
            det->consec_hits++;
        }
        bool high_conf_hit = (conf >= det->high_conf_threshold && duty_cycle >= det->min_duty_high);
        uint8_t needed = (high_conf_hit && det->required_consec_hits > 2U)
                             ? 2U
                             : det->required_consec_hits;
        if (det->consec_hits >= needed) {
            is_candidate = true;
        } else {
            return CRY_DECISION_PENDING;
        }
    } else {
        det->consec_hits = 0U;
        return CRY_DECISION_NONE;
    }

    // 4. Cooldown gate (wrap-safe unsigned delta)
    if (is_candidate) {
        if (det->has_alerted && (uint32_t)(now_ms - det->last_alert_ms) < det->cooldown_ms) {
            return CRY_DECISION_COOLDOWN;
        }
        return CRY_DECISION_ALERT;
    }

    return CRY_DECISION_NONE;
}

void cry_detector_mark_alert_sent(cry_detector_t *det, uint32_t now_ms) {
    if (det == NULL) {
        return;
    }

    det->has_alerted   = true;
    det->last_alert_ms = now_ms;
    det->consec_hits   = 0U;
}

// ============================================================================
// B. C3 Escalating Alarm State Machine
// ============================================================================

void alarm_fsm_init(alarm_fsm_t *fsm, uint32_t escalation_ms, uint32_t auto_timeout_ms) {
    if (fsm == NULL) {
        return;
    }

    fsm->state           = ALARM_STATE_IDLE;
    fsm->start_ms        = 0U;
    fsm->escalation_ms   = (escalation_ms > 0U) ? escalation_ms : 60000U;
    fsm->auto_timeout_ms = (auto_timeout_ms > 0U) ? auto_timeout_ms : 180000U;
}

alarm_state_t alarm_fsm_on_cry(alarm_fsm_t *fsm, uint32_t now_ms) {
    if (fsm == NULL) {
        return ALARM_STATE_IDLE;
    }

    if (fsm->state == ALARM_STATE_IDLE) {
        fsm->state    = ALARM_STATE_SOFT;
        fsm->start_ms = now_ms;
    }
    return fsm->state;
}

alarm_state_t alarm_fsm_on_ack(alarm_fsm_t *fsm) {
    if (fsm == NULL) {
        return ALARM_STATE_IDLE;
    }

    fsm->state    = ALARM_STATE_IDLE;
    fsm->start_ms = 0U;
    return fsm->state;
}

alarm_state_t alarm_fsm_tick(alarm_fsm_t *fsm, uint32_t now_ms) {
    if (fsm == NULL) {
        return ALARM_STATE_IDLE;
    }

    if (fsm->state == ALARM_STATE_IDLE) {
        return ALARM_STATE_IDLE;
    }

    uint32_t elapsed_ms = (uint32_t)(now_ms - fsm->start_ms);
    if (elapsed_ms >= fsm->auto_timeout_ms) {
        fsm->state    = ALARM_STATE_IDLE;
        fsm->start_ms = 0U;
    } else if (fsm->state == ALARM_STATE_SOFT && elapsed_ms >= fsm->escalation_ms) {
        fsm->state = ALARM_STATE_ESCALATED;
    }

    return fsm->state;
}

uint8_t alarm_fsm_get_volume_pct(const alarm_fsm_t *fsm) {
    if (fsm == NULL) {
        return 0U;
    }

    switch (fsm->state) {
        case ALARM_STATE_SOFT:
            return 50U;
        case ALARM_STATE_ESCALATED:
            return 100U;
        case ALARM_STATE_IDLE:
        default:
            return 0U;
    }
}

// ============================================================================
// C. Safe Zero-Malloc MQTT Command JSON Parser
// ============================================================================

bool crycare_parse_mac_str(const char *str, uint8_t mac_out[6]) {
    if (str == NULL || mac_out == NULL) {
        return false;
    }

    // Strictly 17-character "AA:BB:CC:DD:EE:FF" format
    for (size_t i = 0U; i < 17U; i++) {
        if (str[i] == '\0') {
            return false;
        }
    }
    if (str[17] != '\0') {
        return false;
    }

    uint8_t tmp[6] = {0};
    for (size_t i = 0U; i < 6U; i++) {
        size_t pos = i * 3U;
        int hi = hex_nibble(str[pos]);
        int lo = hex_nibble(str[pos + 1U]);
        if (hi < 0 || lo < 0) {
            return false;
        }
        if (i < 5U && str[pos + 2U] != ':') {
            return false;
        }
        tmp[i] = (uint8_t)((hi << 4) | lo);
    }

    memcpy(mac_out, tmp, sizeof(tmp));
    return true;
}

bool crycare_parse_cmd_json(const char *payload, size_t len, crycare_cmd_t *out) {
    if (payload == NULL || out == NULL || len == 0U || len > CRYCARE_CMD_MAX_PAYLOAD_LEN) {
        return false;
    }

    memset(out, 0, sizeof(*out));
    out->type = CRYCARE_CMD_INVALID;

    if (memchr(payload, '\0', len) != NULL) {
        return false;
    }

    char buf[CRYCARE_CMD_MAX_PAYLOAD_LEN + 1U];
    memcpy(buf, payload, len);
    buf[len] = '\0';

    // Validate outer JSON object delimiters
    const char *start = skip_ws(buf);
    if (*start != '{') {
        return false;
    }
    size_t end_idx = len;
    while (end_idx > 0U && isspace((unsigned char)buf[end_idx - 1U])) {
        end_idx--;
    }
    if (end_idx == 0U || buf[end_idx - 1U] != '}') {
        return false;
    }

    const char *cmd_val = json_find_top_level_key(start, "cmd");
    if (cmd_val == NULL) {
        return false;
    }

    char cmd_str[32];
    if (!json_extract_string(cmd_val, cmd_str, sizeof(cmd_str))) {
        return false;
    }

    if (strcmp(cmd_str, "ACK") == 0 || strcmp(cmd_str, "OFF_ACK") == 0) {
        out->type = CRYCARE_CMD_ACK;
        return true;
    }

    if (strcmp(cmd_str, "THRESHOLD") == 0) {
        const char *val_ptr = json_find_top_level_key(start, "val");
        if (val_ptr == NULL) {
            val_ptr = json_find_top_level_key(start, "value");
        }
        uint32_t parsed_val = 0U;
        if (val_ptr == NULL || !json_extract_uint(val_ptr, &parsed_val)) {
            return false;
        }
        if (parsed_val < 50U || parsed_val > 95U) {
            return false;
        }
        out->type          = CRYCARE_CMD_SET_THRESHOLD;
        out->threshold_pct = (uint8_t)parsed_val;
        return true;
    }

    if (strcmp(cmd_str, "PAIR_C3") == 0) {
        const char *mac_ptr = json_find_top_level_key(start, "mac");
        char mac_str[24];
        if (mac_ptr == NULL || !json_extract_string(mac_ptr, mac_str, sizeof(mac_str))) {
            return false;
        }
        if (!crycare_parse_mac_str(mac_str, out->peer_mac)) {
            return false;
        }
        out->type = CRYCARE_CMD_PAIR_C3;
        return true;
    }

    return false;
}

// ============================================================================
// D. ESP-NOW Anti-Replay Sliding Window
// ============================================================================

void crycare_replay_init(crycare_replay_state_t *state) {
    crycare_replay_reset(state);
}

void crycare_replay_reset(crycare_replay_state_t *state) {
    if (state == NULL) {
        return;
    }

    state->initialized = false;
    state->highest_seq = 0U;
    state->window_mask = 0U;
}

bool crycare_replay_accept(crycare_replay_state_t *state, uint32_t new_seq) {
    if (state == NULL) {
        return false;
    }

    if (!state->initialized) {
        state->initialized = true;
        state->highest_seq = new_seq;
        state->window_mask = 1U;
        return true;
    }

    uint32_t delta = new_seq - state->highest_seq;
    if (delta == 0U) {
        return false;
    }

    if (delta < 0x80000000U) {
        uint32_t fwd = delta;
        if (fwd >= CRYCARE_REPLAY_WINDOW_SIZE) {
            state->window_mask = 1U;
        } else {
            state->window_mask = (state->window_mask << fwd) | 1U;
        }
        state->highest_seq = new_seq;
        return true;
    }

    uint32_t back = state->highest_seq - new_seq;
    if (back >= CRYCARE_REPLAY_WINDOW_SIZE) {
        return false;
    }

    uint32_t bit = 1U << back;
    if ((state->window_mask & bit) != 0U) {
        return false;
    }

    state->window_mask |= bit;
    return true;
}

// ============================================================================
// E. Audio Hop Cadence State Machine (consume_task)
// ============================================================================

void crycare_hop_cadence_init(crycare_hop_cadence_t *st, size_t window_samples, size_t hop_samples) {
    if (st == NULL) {
        return;
    }

    st->window_samples = window_samples;
    st->hop_samples    = hop_samples;
    st->total_filled   = 0U;
    st->hop_counter    = 0U;
    st->window_primed  = false;
}

bool crycare_hop_cadence_on_chunk(crycare_hop_cadence_t *st, size_t chunk_samples) {
    if (st == NULL || st->window_samples == 0U || st->hop_samples == 0U || chunk_samples == 0U) {
        return false;
    }

    if (!st->window_primed) {
        if (st->total_filled >= st->window_samples) {
            st->total_filled  = st->window_samples;
            st->window_primed = true;
            st->hop_counter   = 0U;
            return true;
        }

        size_t needed = st->window_samples - st->total_filled;
        if (chunk_samples >= needed) {
            st->total_filled  = st->window_samples;
            st->window_primed = true;
            st->hop_counter   = 0U;
            return true;
        }

        st->total_filled += chunk_samples;
        return false;
    }

    if (st->hop_counter >= st->hop_samples) {
        st->hop_counter -= st->hop_samples;
        if (chunk_samples <= SIZE_MAX - st->hop_counter) {
            st->hop_counter += chunk_samples;
        } else {
            st->hop_counter = SIZE_MAX;
        }
        return true;
    }

    size_t rem = st->hop_samples - st->hop_counter;
    if (chunk_samples >= rem) {
        st->hop_counter = chunk_samples - rem;
        return true;
    }

    st->hop_counter += chunk_samples;
    return false;
}
