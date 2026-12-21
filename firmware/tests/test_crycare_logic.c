#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "crycare_logic.h"
#include "crycare_protocols.h"

// ============================================================================
// Minimal Zero-Dependency C11 Test Harness
// ============================================================================

static int s_tests_run    = 0;
static int s_tests_failed = 0;

#define TEST_ASSERT(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            fprintf(stderr, "  [FAIL] %s:%d: assertion failed: %s\n",                  \
                    __func__, __LINE__, #cond);                                        \
            return false;                                                              \
        }                                                                              \
    } while (0)

#define RUN_TEST(fn)                                                                   \
    do {                                                                               \
        s_tests_run++;                                                                 \
        if (fn()) {                                                                    \
            printf("  [PASS] %s\n", #fn);                                              \
        } else {                                                                       \
            s_tests_failed++;                                                          \
            printf("  [FAIL] %s\n", #fn);                                              \
        }                                                                              \
    } while (0)

static crycare_packet_t make_valid_packet(event_enum evt, uint32_t seq_id) {
    crycare_packet_t pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.magic_byte = CRYCARE_MAGIC_BYTE;
    pkt.event_type = (uint8_t)evt;
    pkt.conf       = 84U;
    pkt.f0_hz      = 432U;
    pkt.dbfs       = -18;
    pkt.duty_cycle = 35U;
    pkt.seq_id     = seq_id;
    pkt.back_up[0] = 0x11U;
    pkt.back_up[1] = 0x22U;
    pkt.back_up[2] = 0x33U;
    pkt.back_up[3] = 0x44U;
    pkt.check      = checksum_xor(&pkt);
    return pkt;
}

// ============================================================================
// Group 1: Protocol & Checksum (crycare_protocols.c)
// ============================================================================

static bool test_packet_size_16(void) {
    TEST_ASSERT(sizeof(crycare_packet_t) == 16U);
    return true;
}

static bool test_packet_valid_all_events(void) {
    const event_enum events[] = {
        CRY, ACK_PRESS, OFF_ACK, SENSITIVITY, CARE_FEED, CARE_DIAPER, PAIR_REQ, PAIR_ACK,
        HEARTBEAT, PING_CHAN, PONG_CHAN
    };
    const size_t count = sizeof(events) / sizeof(events[0]);

    for (size_t i = 0U; i < count; i++) {
        crycare_packet_t src = make_valid_packet(events[i], (uint32_t)(100U + i));
        crycare_packet_t dst;
        memset(&dst, 0, sizeof(dst));
        TEST_ASSERT(crycare_packet_validate((const uint8_t *)&src, sizeof(src), &dst));
        TEST_ASSERT(dst.magic_byte == CRYCARE_MAGIC_BYTE);
        TEST_ASSERT(dst.event_type == (uint8_t)events[i]);
        TEST_ASSERT(dst.seq_id == (uint32_t)(100U + i));
    }
    return true;
}

static bool test_packet_pong_chan_and_aux_u32(void) {
    TEST_ASSERT(HEARTBEAT == 0x08);
    TEST_ASSERT(PING_CHAN == 0x09);
    TEST_ASSERT(PONG_CHAN == 0x0A);

    // Reject event_type >= 0x0B even with valid magic and checksum
    const uint8_t bad_events[] = {0x0BU, 0x0FU, 0xFFU};
    for (size_t i = 0U; i < sizeof(bad_events); i++) {
        crycare_packet_t bad = make_valid_packet(CRY, 55U);
        bad.event_type = bad_events[i];
        bad.check      = checksum_xor(&bad);
        crycare_packet_t out;
        TEST_ASSERT(!crycare_packet_validate((const uint8_t *)&bad, sizeof(bad), &out));
    }

    // Little-endian aux u32 round-trip while keeping pkt.seq_id independent
    const uint32_t aux_cases[] = {0x00000000U, 0x12345678U, 0xDEADBEEFU, 0xFFFFFFFFU};
    for (size_t i = 0U; i < sizeof(aux_cases) / sizeof(aux_cases[0]); i++) {
        crycare_packet_t pong = make_valid_packet(PONG_CHAN, 700U + (uint32_t)i);
        crycare_packet_set_u32_aux(&pong, aux_cases[i]);
        pong.check = checksum_xor(&pong);

        TEST_ASSERT(pong.back_up[0] == (uint8_t)(aux_cases[i] & 0xFFU));
        TEST_ASSERT(pong.back_up[1] == (uint8_t)((aux_cases[i] >> 8) & 0xFFU));
        TEST_ASSERT(pong.back_up[2] == (uint8_t)((aux_cases[i] >> 16) & 0xFFU));
        TEST_ASSERT(pong.back_up[3] == (uint8_t)((aux_cases[i] >> 24) & 0xFFU));

        crycare_packet_t rx;
        TEST_ASSERT(crycare_packet_validate((const uint8_t *)&pong, sizeof(pong), &rx));
        TEST_ASSERT(rx.event_type == (uint8_t)PONG_CHAN);
        TEST_ASSERT(rx.seq_id == (700U + (uint32_t)i));
        TEST_ASSERT(crycare_packet_get_u32_aux(&rx) == aux_cases[i]);
    }

    // NULL pointer safety on aux helpers
    crycare_packet_set_u32_aux(NULL, 0x12345678U);
    TEST_ASSERT(crycare_packet_get_u32_aux(NULL) == 0U);
    return true;
}

static bool test_packet_single_bit_flip_rejected(void) {
    crycare_packet_t src = make_valid_packet(CRY, 0x12345678U);
    uint8_t raw[sizeof(crycare_packet_t)];
    memcpy(raw, &src, sizeof(raw));

    for (size_t byte_idx = 0U; byte_idx < sizeof(raw); byte_idx++) {
        for (uint8_t bit = 0U; bit < 8U; bit++) {
            uint8_t corrupted[sizeof(raw)];
            memcpy(corrupted, raw, sizeof(raw));
            corrupted[byte_idx] ^= (uint8_t)(1U << bit);

            crycare_packet_t out;
            TEST_ASSERT(!crycare_packet_validate(corrupted, sizeof(corrupted), &out));
        }
    }
    return true;
}

static bool test_packet_wrong_magic_rejected(void) {
    const uint8_t bad_magics[] = {0x00U, 0xCDU, 0xFFU, 0xAAU};
    for (size_t i = 0U; i < sizeof(bad_magics); i++) {
        crycare_packet_t pkt = make_valid_packet(CRY, 1U);
        pkt.magic_byte = bad_magics[i];
        pkt.check      = checksum_xor(&pkt); // Valid XOR, wrong magic!
        crycare_packet_t out;
        TEST_ASSERT(!crycare_packet_validate((const uint8_t *)&pkt, sizeof(pkt), &out));
    }
    return true;
}

static bool test_packet_wrong_length_rejected(void) {
    crycare_packet_t pkt = make_valid_packet(CRY, 7U);
    uint8_t padded[20];
    memset(padded, 0, sizeof(padded));
    memcpy(padded, &pkt, sizeof(pkt));

    crycare_packet_t out;
    TEST_ASSERT(!crycare_packet_validate(padded, 0U, &out));
    TEST_ASSERT(!crycare_packet_validate(padded, 1U, &out));
    TEST_ASSERT(!crycare_packet_validate(padded, 15U, &out));
    TEST_ASSERT(!crycare_packet_validate(padded, 17U, &out));
    TEST_ASSERT(!crycare_packet_validate(padded, 20U, &out));
    return true;
}

static bool test_packet_null_pointers_rejected(void) {
    crycare_packet_t pkt = make_valid_packet(ACK_PRESS, 2U);
    crycare_packet_t out;

    TEST_ASSERT(checksum_xor(NULL) == 0U);
    TEST_ASSERT(!crycare_packet_validate(NULL, sizeof(pkt), &out));
    TEST_ASSERT(!crycare_packet_validate((const uint8_t *)&pkt, sizeof(pkt), NULL));
    TEST_ASSERT(!crycare_packet_validate(NULL, 0U, NULL));
    return true;
}

static bool test_packet_payload_fields_preserved(void) {
    crycare_packet_t src = make_valid_packet(CRY, 0xDEADBEEFU);
    crycare_packet_t dst;
    memset(&dst, 0, sizeof(dst));

    TEST_ASSERT(crycare_packet_validate((const uint8_t *)&src, sizeof(src), &dst));
    TEST_ASSERT(dst.conf == 84U);
    TEST_ASSERT(dst.f0_hz == 432U);
    TEST_ASSERT(dst.dbfs == -18);
    TEST_ASSERT(dst.duty_cycle == 35U);
    TEST_ASSERT(dst.seq_id == 0xDEADBEEFU);
    TEST_ASSERT(dst.back_up[0] == 0x11U && dst.back_up[3] == 0x44U);
    return true;
}

// ============================================================================
// Group 2: Anti-False-Positive Cry Detector (cry_detector_t)
// ============================================================================

static bool test_detector_energy_gate_resets_consec(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    // First valid candidate builds consec_hits = 1
    TEST_ASSERT(cry_detector_update(&det, 0.75f, -25, 420U, 20U, 1000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(det.consec_hits == 1U);

    // Energy gate (below CRYCARE_DETECTOR_MIN_DBFS) rejects and resets consec_hits to 0
    TEST_ASSERT(cry_detector_update(&det, 0.95f, (int8_t)(CRYCARE_DETECTOR_MIN_DBFS - 1), 420U, 50U, 2000U) == CRY_DECISION_NONE);
    TEST_ASSERT(det.consec_hits == 0U);

    // Exact boundary dbfs == CRYCARE_DETECTOR_MIN_DBFS (-52) and far cry (-48 dBFS) pass energy gate
    TEST_ASSERT(cry_detector_update(&det, 0.75f, (int8_t)CRYCARE_DETECTOR_MIN_DBFS, 420U, 20U, 3000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(det.consec_hits == 1U);
    TEST_ASSERT(cry_detector_update(&det, 0.75f, -48, 420U, 20U, 4000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(det.consec_hits == 2U);
    return true;
}

static bool test_detector_invalid_conf_rejected(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    TEST_ASSERT(cry_detector_update(&det, 0.75f, -20, 420U, 20U, 1000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, -1.0f, -20, 420U, 20U, 2000U) == CRY_DECISION_NONE);
    TEST_ASSERT(det.consec_hits == 0U);

    TEST_ASSERT(cry_detector_update(&det, 0.75f, -20, 420U, 20U, 3000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, NAN, -20, 420U, 20U, 4000U) == CRY_DECISION_NONE);
    TEST_ASSERT(det.consec_hits == 0U);

    // Regression test: +INFINITY and > 1.0f must NEVER trigger false alert
    TEST_ASSERT(cry_detector_update(&det, INFINITY, -20, 420U, 50U, 5000U) == CRY_DECISION_NONE);
    TEST_ASSERT(cry_detector_update(&det, 1.05f, -20, 420U, 50U, 6000U) == CRY_DECISION_NONE);
    TEST_ASSERT(det.consec_hits == 0U);
    return true;
}

static bool test_detector_single_transient_fp_prevented(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    // Single transient false positive must return PENDING (not ALERT)
    TEST_ASSERT(cry_detector_update(&det, 0.78f, -22, 400U, 20U, 1000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(det.consec_hits == 1U);

    // Followed by quiet/non-cry frame -> resets consec_hits to 0
    TEST_ASSERT(cry_detector_update(&det, 0.15f, -30, 400U, 15U, 2000U) == CRY_DECISION_NONE);
    TEST_ASSERT(det.consec_hits == 0U);
    return true;
}

static bool test_detector_three_consecutive_windows_default_alert(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    TEST_ASSERT(det.required_consec_hits == 3U);
    TEST_ASSERT(det.min_f0_hz == 200U);
    TEST_ASSERT(det.max_f0_hz == 800U);

    TEST_ASSERT(cry_detector_update(&det, 0.72f, -20, 440U, 12U, 1000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(det.consec_hits == 1U);
    TEST_ASSERT(cry_detector_update(&det, 0.72f, -20, 440U, 12U, 2000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(det.consec_hits == 2U);
    TEST_ASSERT(cry_detector_update(&det, 0.72f, -20, 440U, 12U, 3000U) == CRY_DECISION_ALERT);
    TEST_ASSERT(det.consec_hits == 3U);

    cry_detector_mark_alert_sent(&det, 3000U);
    TEST_ASSERT(det.consec_hits == 0U);
    TEST_ASSERT(det.has_alerted);
    TEST_ASSERT(det.last_alert_ms == 3000U);
    return true;
}

static bool test_detector_single_window_bypass_removed(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    // Even very high confidence (0.99f) and duty (90%) MUST NOT alert on hit 1;
    // Fast 2-hit high-confidence triggers on hit 2 (>= 0.85f, duty >= 15%, valid f0)
    TEST_ASSERT(cry_detector_update(&det, 0.99f, -10, 440U, 90U, 1000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(det.consec_hits == 1U);
    TEST_ASSERT(cry_detector_update(&det, 0.99f, -10, 440U, 90U, 2000U) == CRY_DECISION_ALERT);
    TEST_ASSERT(det.consec_hits == 2U);

    // Legacy 0.85f with f0=0U must be rejected unconditionally
    cry_detector_init(&det, 0.72f);
    TEST_ASSERT(cry_detector_update(&det, 0.85f, -18, 0U, 15U, 4000U) == CRY_DECISION_NONE);
    TEST_ASSERT(det.consec_hits == 0U);
    return true;
}

static bool test_detector_low_duty_impulse_rejected(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    // Loud short clap/slam (duty_cycle = 5%) must be rejected even at conf = 0.90f
    TEST_ASSERT(cry_detector_update(&det, 0.90f, -12, 440U, 5U, 1000U) == CRY_DECISION_NONE);
    TEST_ASSERT(det.consec_hits == 0U);
    return true;
}

static bool test_detector_f0_range_gating_unconditional(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    // Build 2 valid PENDING hits (moderate conf 0.78f), then reject out-of-range f0 (150Hz) even at conf=0.95f
    TEST_ASSERT(cry_detector_update(&det, 0.78f, -20, 440U, 30U, 1000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.78f, -20, 440U, 30U, 2000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(det.consec_hits == 2U);
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -20, 150U, 30U, 3000U) == CRY_DECISION_NONE);
    TEST_ASSERT(det.consec_hits == 0U);

    // Rebuild 2 valid PENDING hits, then reject out-of-range f0 (900Hz) even at conf=0.95f
    TEST_ASSERT(cry_detector_update(&det, 0.78f, -20, 440U, 30U, 4000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.78f, -20, 440U, 30U, 5000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(det.consec_hits == 2U);
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -20, 900U, 30U, 6000U) == CRY_DECISION_NONE);
    TEST_ASSERT(det.consec_hits == 0U);

    // Out-of-range f0=0Hz at conf=0.95f must also be rejected
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -20, 0U, 30U, 7000U) == CRY_DECISION_NONE);
    TEST_ASSERT(det.consec_hits == 0U);

    // Verify exact default f0 boundaries (200Hz and 800Hz) across 3 consecutive windows
    cry_detector_init(&det, 0.72f);
    TEST_ASSERT(cry_detector_update(&det, 0.75f, -20, 200U, 20U, 8000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.75f, -20, 800U, 20U, 9000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.75f, -20, 200U, 20U, 10000U) == CRY_DECISION_ALERT);
    return true;
}

static bool test_detector_set_required_consec_hits_and_tuning(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    // Invalid inputs rejected without mutating state
    TEST_ASSERT(!cry_detector_set_required_consec_hits(NULL, 2U));
    TEST_ASSERT(!cry_detector_set_required_consec_hits(&det, 0U));
    TEST_ASSERT(!cry_detector_set_required_consec_hits(&det, 1U));
    TEST_ASSERT(!cry_detector_set_required_consec_hits(&det, 11U));
    TEST_ASSERT(!cry_detector_set_required_consec_hits(&det, 255U));
    TEST_ASSERT(det.required_consec_hits == 3U);

    // Tune down to minimum (2): alerts on 2 consecutive valid windows
    TEST_ASSERT(cry_detector_set_required_consec_hits(&det, 2U));
    TEST_ASSERT(det.required_consec_hits == 2U);
    TEST_ASSERT(cry_detector_update(&det, 0.80f, -20, 420U, 25U, 1000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.80f, -20, 420U, 25U, 2000U) == CRY_DECISION_ALERT);

    // Tune up to maximum (10) using moderate conf (0.80f): hits 1..9 are PENDING, hit 10 is ALERT
    cry_detector_init(&det, 0.72f);
    TEST_ASSERT(cry_detector_set_required_consec_hits(&det, 10U));
    TEST_ASSERT(det.required_consec_hits == 10U);
    for (uint8_t i = 1U; i <= 9U; i++) {
        TEST_ASSERT(cry_detector_update(&det, 0.80f, -20, 450U, 25U, (uint32_t)i * 1000U)
                    == CRY_DECISION_PENDING);
        TEST_ASSERT(det.consec_hits == i);
    }
    TEST_ASSERT(cry_detector_update(&det, 0.80f, -20, 450U, 25U, 10000U) == CRY_DECISION_ALERT);
    return true;
}

static bool test_detector_set_f0_range_bounds_and_gating(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    // Invalid ranges rejected without mutating defaults [200, 800]
    TEST_ASSERT(!cry_detector_set_f0_range(NULL, 200U, 800U));
    TEST_ASSERT(!cry_detector_set_f0_range(&det, 79U, 800U));
    TEST_ASSERT(!cry_detector_set_f0_range(&det, 200U, 2001U));
    TEST_ASSERT(!cry_detector_set_f0_range(&det, 400U, 400U));
    TEST_ASSERT(!cry_detector_set_f0_range(&det, 600U, 300U));
    TEST_ASSERT(det.min_f0_hz == 200U && det.max_f0_hz == 800U);

    // Valid custom range [250, 700] enforces tighter bounds
    TEST_ASSERT(cry_detector_set_f0_range(&det, 250U, 700U));
    TEST_ASSERT(det.min_f0_hz == 250U && det.max_f0_hz == 700U);
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -20, 220U, 30U, 1000U) == CRY_DECISION_NONE);
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -20, 750U, 30U, 2000U) == CRY_DECISION_NONE);

    // Valid max outer range [80, 2000] accepts boundary 80Hz and 2000Hz
    TEST_ASSERT(cry_detector_set_f0_range(&det, 80U, 2000U));
    TEST_ASSERT(cry_detector_update(&det, 0.78f, -20, 80U, 30U, 3000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.78f, -20, 2000U, 30U, 4000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.78f, -20, 500U, 30U, 5000U) == CRY_DECISION_ALERT);
    return true;
}

static bool test_detector_cooldown_enforcement_and_wrap(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    // Standard cooldown (3000ms) after 2 consecutive high-conf windows
    TEST_ASSERT(cry_detector_update(&det, 0.90f, -15, 440U, 25U, 8000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.90f, -15, 440U, 25U, 9000U) == CRY_DECISION_ALERT);
    cry_detector_mark_alert_sent(&det, 9000U);

    // Rebuild 2 high-conf hits within cooldown window -> hit 1 PENDING, hit 2 COOLDOWN
    TEST_ASSERT(cry_detector_update(&det, 0.90f, -15, 440U, 25U, 11000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.90f, -15, 440U, 25U, 11999U) == CRY_DECISION_COOLDOWN);
    TEST_ASSERT(cry_detector_update(&det, 0.90f, -15, 440U, 25U, 12000U) == CRY_DECISION_ALERT);

    // uint32_t wrap-around: 0xFFFFFF00U + 2999 = 0x00000AB7U; + 3000 = 0x00000AB8U
    const uint32_t t0 = 0xFFFFFF00U;
    cry_detector_mark_alert_sent(&det, t0);
    TEST_ASSERT(cry_detector_update(&det, 0.90f, -15, 440U, 25U, (uint32_t)(t0 + 1000U))
                == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.90f, -15, 440U, 25U, (uint32_t)(t0 + 2999U))
                == CRY_DECISION_COOLDOWN);
    TEST_ASSERT(cry_detector_update(&det, 0.90f, -15, 440U, 25U, (uint32_t)(t0 + 3000U))
                == CRY_DECISION_ALERT);
    return true;
}

static bool test_detector_ack_silence_and_wrap(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    // Build 1 consecutive hit, then trigger ACK silence (120000ms)
    TEST_ASSERT(cry_detector_update(&det, 0.75f, -20, 440U, 20U, 1000U) == CRY_DECISION_PENDING);
    cry_detector_trigger_ack_silence(&det, 1000U, 120000U);
    TEST_ASSERT(det.consec_hits == 0U);

    // During silence -> SILENCED_ACK and consec_hits stays 0
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -10, 440U, 50U, 120999U)
                == CRY_DECISION_SILENCED_ACK);
    TEST_ASSERT(det.consec_hits == 0U);

    // At expiry -> resumes fast 2-window detection for high-conf
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -10, 440U, 50U, 121000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -10, 440U, 50U, 122000U) == CRY_DECISION_ALERT);

    // Wrap-around test across uint32_t boundary
    const uint32_t t_wrap = 0xFFFF0000U;
    cry_detector_trigger_ack_silence(&det, t_wrap, 120000U);
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -10, 440U, 50U, (uint32_t)(t_wrap + 119999U))
                == CRY_DECISION_SILENCED_ACK);
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -10, 440U, 50U, (uint32_t)(t_wrap + 120000U))
                == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.95f, -10, 440U, 50U, (uint32_t)(t_wrap + 121000U))
                == CRY_DECISION_ALERT);
    return true;
}

static bool test_detector_dynamic_threshold_bounds(void) {
    cry_detector_t det;
    cry_detector_init(&det, 0.72f);

    // Out-of-bounds rejected
    TEST_ASSERT(!cry_detector_set_threshold(&det, 49U));
    TEST_ASSERT(!cry_detector_set_threshold(&det, 96U));
    TEST_ASSERT(!cry_detector_set_threshold(NULL, 75U));

    // Exact bounds accepted
    TEST_ASSERT(cry_detector_set_threshold(&det, 50U));
    TEST_ASSERT(cry_detector_update(&det, 0.52f, -20, 440U, 20U, 1000U) == CRY_DECISION_PENDING);

    TEST_ASSERT(cry_detector_set_threshold(&det, 95U));
    TEST_ASSERT(cry_detector_update(&det, 0.90f, -20, 440U, 20U, 2000U) == CRY_DECISION_NONE);

    // 80% threshold changes trigger behavior (0.75 rejected, 0.80/0.85 require 3 hits since high=0.92)
    TEST_ASSERT(cry_detector_set_threshold(&det, 80U));
    TEST_ASSERT(cry_detector_update(&det, 0.75f, -20, 440U, 20U, 3000U) == CRY_DECISION_NONE);
    TEST_ASSERT(cry_detector_update(&det, 0.80f, -20, 440U, 20U, 4000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.85f, -20, 440U, 20U, 5000U) == CRY_DECISION_PENDING);
    TEST_ASSERT(cry_detector_update(&det, 0.85f, -20, 440U, 20U, 6000U) == CRY_DECISION_ALERT);
    return true;
}

static bool test_detector_null_and_bad_init_safe(void) {
    cry_detector_t det;
    cry_detector_init(NULL, 0.72f);
    cry_detector_trigger_ack_silence(NULL, 0U, 1000U);
    cry_detector_mark_alert_sent(NULL, 0U);
    TEST_ASSERT(cry_detector_update(NULL, 0.95f, -10, 440U, 50U, 1000U) == CRY_DECISION_NONE);

    // Out-of-range / NaN init falls back to default 0.72f
    cry_detector_init(&det, NAN);
    TEST_ASSERT(fabsf(det.base_threshold - 0.72f) < 1e-5f);
    cry_detector_init(&det, 0.10f);
    TEST_ASSERT(fabsf(det.base_threshold - 0.72f) < 1e-5f);
    return true;
}

// ============================================================================
// Group 3: C3 Escalating Alarm State Machine (alarm_fsm_t)
// ============================================================================

static bool test_fsm_init_idle(void) {
    alarm_fsm_t fsm;
    alarm_fsm_init(&fsm, 60000U, 180000U);

    TEST_ASSERT(fsm.state == ALARM_STATE_IDLE);
    TEST_ASSERT(alarm_fsm_get_volume_pct(&fsm) == 0U);
    TEST_ASSERT(alarm_fsm_tick(&fsm, 50000U) == ALARM_STATE_IDLE);
    TEST_ASSERT(alarm_fsm_get_volume_pct(NULL) == 0U);
    return true;
}

static bool test_fsm_cry_starts_soft_and_ignores_repeated_cry(void) {
    alarm_fsm_t fsm;
    alarm_fsm_init(&fsm, 60000U, 180000U);

    TEST_ASSERT(alarm_fsm_on_cry(&fsm, 1000U) == ALARM_STATE_SOFT);
    TEST_ASSERT(alarm_fsm_get_volume_pct(&fsm) == 50U);
    TEST_ASSERT(fsm.start_ms == 1000U);

    // Repeated CRY at t=30000 MUST NOT reset start_ms
    TEST_ASSERT(alarm_fsm_on_cry(&fsm, 30000U) == ALARM_STATE_SOFT);
    TEST_ASSERT(fsm.start_ms == 1000U);
    return true;
}

static bool test_fsm_escalation_boundary_60s(void) {
    alarm_fsm_t fsm;
    alarm_fsm_init(&fsm, 60000U, 180000U);
    (void)alarm_fsm_on_cry(&fsm, 1000U);

    TEST_ASSERT(alarm_fsm_tick(&fsm, 60999U) == ALARM_STATE_SOFT);
    TEST_ASSERT(alarm_fsm_get_volume_pct(&fsm) == 50U);

    TEST_ASSERT(alarm_fsm_tick(&fsm, 61000U) == ALARM_STATE_ESCALATED);
    TEST_ASSERT(alarm_fsm_get_volume_pct(&fsm) == 100U);

    // Repeated CRY while escalated stays ESCALATED and keeps start_ms
    TEST_ASSERT(alarm_fsm_on_cry(&fsm, 70000U) == ALARM_STATE_ESCALATED);
    TEST_ASSERT(fsm.start_ms == 1000U);
    return true;
}

static bool test_fsm_ack_from_soft_and_escalated(void) {
    alarm_fsm_t fsm;
    alarm_fsm_init(&fsm, 60000U, 180000U);

    // ACK from SOFT -> IDLE immediately
    TEST_ASSERT(alarm_fsm_on_cry(&fsm, 1000U) == ALARM_STATE_SOFT);
    TEST_ASSERT(alarm_fsm_on_ack(&fsm) == ALARM_STATE_IDLE);
    TEST_ASSERT(alarm_fsm_get_volume_pct(&fsm) == 0U);

    // ACK from ESCALATED -> IDLE immediately
    TEST_ASSERT(alarm_fsm_on_cry(&fsm, 5000U) == ALARM_STATE_SOFT);
    TEST_ASSERT(alarm_fsm_tick(&fsm, 65000U) == ALARM_STATE_ESCALATED);
    TEST_ASSERT(alarm_fsm_on_ack(&fsm) == ALARM_STATE_IDLE);
    TEST_ASSERT(alarm_fsm_get_volume_pct(&fsm) == 0U);
    return true;
}

static bool test_fsm_auto_timeout_180s(void) {
    alarm_fsm_t fsm;
    alarm_fsm_init(&fsm, 60000U, 180000U);

    (void)alarm_fsm_on_cry(&fsm, 1000U);
    TEST_ASSERT(alarm_fsm_tick(&fsm, 1000U + 179999U) == ALARM_STATE_ESCALATED);
    TEST_ASSERT(alarm_fsm_get_volume_pct(&fsm) == 100U);

    TEST_ASSERT(alarm_fsm_tick(&fsm, 1000U + 180000U) == ALARM_STATE_IDLE);
    TEST_ASSERT(alarm_fsm_get_volume_pct(&fsm) == 0U);
    return true;
}

static bool test_fsm_uint32_wraparound(void) {
    alarm_fsm_t fsm;
    alarm_fsm_init(&fsm, 60000U, 180000U);

    const uint32_t t0 = 0xFFFF8000U; // ~32.7s before 32-bit wrap
    TEST_ASSERT(alarm_fsm_on_cry(&fsm, t0) == ALARM_STATE_SOFT);

    TEST_ASSERT(alarm_fsm_tick(&fsm, (uint32_t)(t0 + 59999U)) == ALARM_STATE_SOFT);
    TEST_ASSERT(alarm_fsm_tick(&fsm, (uint32_t)(t0 + 60000U)) == ALARM_STATE_ESCALATED);
    TEST_ASSERT(alarm_fsm_tick(&fsm, (uint32_t)(t0 + 179999U)) == ALARM_STATE_ESCALATED);
    TEST_ASSERT(alarm_fsm_tick(&fsm, (uint32_t)(t0 + 180000U)) == ALARM_STATE_IDLE);
    return true;
}

// ============================================================================
// Group 4: Zero-Malloc MQTT Command JSON & MAC Parser
// ============================================================================

static bool test_cmd_parse_ack_and_off_ack(void) {
    crycare_cmd_t cmd;

    const char *p1 = "{\"cmd\":\"ACK\"}";
    TEST_ASSERT(crycare_parse_cmd_json(p1, strlen(p1), &cmd));
    TEST_ASSERT(cmd.type == CRYCARE_CMD_ACK);

    const char *p2 = "  { \"cmd\" : \"OFF_ACK\" , \"ts\": 12345 }  ";
    TEST_ASSERT(crycare_parse_cmd_json(p2, strlen(p2), &cmd));
    TEST_ASSERT(cmd.type == CRYCARE_CMD_ACK);
    return true;
}

static bool test_cmd_parse_threshold_val_and_value(void) {
    crycare_cmd_t cmd;

    const char *p1 = "{\"cmd\":\"THRESHOLD\",\"val\":75}";
    TEST_ASSERT(crycare_parse_cmd_json(p1, strlen(p1), &cmd));
    TEST_ASSERT(cmd.type == CRYCARE_CMD_SET_THRESHOLD);
    TEST_ASSERT(cmd.threshold_pct == 75U);

    const char *p2 = "{\"cmd\":\"THRESHOLD\",\"value\":80}";
    TEST_ASSERT(crycare_parse_cmd_json(p2, strlen(p2), &cmd));
    TEST_ASSERT(cmd.type == CRYCARE_CMD_SET_THRESHOLD);
    TEST_ASSERT(cmd.threshold_pct == 80U);

    const char *p_min = "{\"val\":50,\"cmd\":\"THRESHOLD\"}";
    TEST_ASSERT(crycare_parse_cmd_json(p_min, strlen(p_min), &cmd));
    TEST_ASSERT(cmd.threshold_pct == 50U);

    const char *p_max = "{\"cmd\":\"THRESHOLD\",\"val\":95}";
    TEST_ASSERT(crycare_parse_cmd_json(p_max, strlen(p_max), &cmd));
    TEST_ASSERT(cmd.threshold_pct == 95U);
    return true;
}

static bool test_cmd_parse_threshold_invalid_rejected(void) {
    crycare_cmd_t cmd;
    const char *cases[] = {
        "{\"cmd\":\"THRESHOLD\",\"val\":49}",
        "{\"cmd\":\"THRESHOLD\",\"val\":96}",
        "{\"cmd\":\"THRESHOLD\",\"val\":-5}",
        "{\"cmd\":\"THRESHOLD\"}",
        "{\"cmd\":\"THRESHOLD\",\"val\":\"75\"}",
        "{\"cmd\":\"THRESHOLD\",\"val\":75abc}"
    };

    for (size_t i = 0U; i < sizeof(cases) / sizeof(cases[0]); i++) {
        TEST_ASSERT(!crycare_parse_cmd_json(cases[i], strlen(cases[i]), &cmd));
        TEST_ASSERT(cmd.type == CRYCARE_CMD_INVALID);
    }
    return true;
}

static bool test_cmd_parse_pair_c3_mac_upper_and_lower(void) {
    crycare_cmd_t cmd;
    const uint8_t expected[6] = {0xAAU, 0xBBU, 0xCCU, 0xDDU, 0xEEU, 0xFFU};

    const char *p1 = "{\"cmd\":\"PAIR_C3\",\"mac\":\"AA:BB:CC:DD:EE:FF\"}";
    TEST_ASSERT(crycare_parse_cmd_json(p1, strlen(p1), &cmd));
    TEST_ASSERT(cmd.type == CRYCARE_CMD_PAIR_C3);
    TEST_ASSERT(memcmp(cmd.peer_mac, expected, 6U) == 0);

    const char *p2 = "{\"cmd\":\"PAIR_C3\",\"mac\":\"aa:bb:cc:dd:ee:ff\"}";
    TEST_ASSERT(crycare_parse_cmd_json(p2, strlen(p2), &cmd));
    TEST_ASSERT(cmd.type == CRYCARE_CMD_PAIR_C3);
    TEST_ASSERT(memcmp(cmd.peer_mac, expected, 6U) == 0);
    return true;
}

static bool test_mac_parse_malformed_rejected(void) {
    uint8_t mac[6] = {0};
    const char *bad_macs[] = {
        "",
        "AA:BB:CC",
        "ZZ:BB:CC:DD:EE:FF",
        "AA-BB-CC-DD-EE-FF",
        "AA:BB:CC:DD:EE:FF:00",
        "AA:BB:CC:DD:EE:F",
        "AA:BB:CC:DD:EE:FF "
    };

    TEST_ASSERT(!crycare_parse_mac_str(NULL, mac));
    TEST_ASSERT(!crycare_parse_mac_str("AA:BB:CC:DD:EE:FF", NULL));
    for (size_t i = 0U; i < sizeof(bad_macs) / sizeof(bad_macs[0]); i++) {
        TEST_ASSERT(!crycare_parse_mac_str(bad_macs[i], mac));
    }

    crycare_cmd_t cmd;
    const char *bad_json = "{\"cmd\":\"PAIR_C3\",\"mac\":\"ZZ:BB:CC:DD:EE:FF\"}";
    TEST_ASSERT(!crycare_parse_cmd_json(bad_json, strlen(bad_json), &cmd));
    return true;
}

static bool test_cmd_parse_oversized_payload_rejected(void) {
    crycare_cmd_t cmd;
    char big[1024];
    memset(big, ' ', sizeof(big));
    memcpy(big, "{\"cmd\":\"ACK\"", 12U);
    big[sizeof(big) - 1U] = '}';

    TEST_ASSERT(!crycare_parse_cmd_json(big, 257U, &cmd));
    TEST_ASSERT(!crycare_parse_cmd_json(big, 1024U, &cmd));
    return true;
}

static bool test_cmd_parse_empty_null_unknown_garbage_rejected(void) {
    crycare_cmd_t cmd;

    TEST_ASSERT(!crycare_parse_cmd_json(NULL, 10U, &cmd));
    TEST_ASSERT(!crycare_parse_cmd_json("{\"cmd\":\"ACK\"}", 13U, NULL));
    TEST_ASSERT(!crycare_parse_cmd_json("", 0U, &cmd));
    TEST_ASSERT(!crycare_parse_cmd_json("{}", 2U, &cmd));
    TEST_ASSERT(!crycare_parse_cmd_json("{\"cmd\":\"REBOOT\"}", 16U, &cmd));
    TEST_ASSERT(!crycare_parse_cmd_json("not json at all", 15U, &cmd));

    // Embedded NUL byte must be rejected
    const char embedded_nul[] = "{\"cmd\":\"ACK\"\0}";
    TEST_ASSERT(!crycare_parse_cmd_json(embedded_nul, sizeof(embedded_nul) - 1U, &cmd));
    return true;
}

static bool test_cmd_parse_nested_objects_ignored_safely(void) {
    crycare_cmd_t cmd;
    const char *nested = "{\"meta\":{\"cmd\":\"ACK\",\"val\":55},\"cmd\":\"THRESHOLD\",\"val\":68}";
    TEST_ASSERT(crycare_parse_cmd_json(nested, strlen(nested), &cmd));
    TEST_ASSERT(cmd.type == CRYCARE_CMD_SET_THRESHOLD);
    TEST_ASSERT(cmd.threshold_pct == 68U);
    return true;
}

// ============================================================================
// Group 5: ESP-NOW Anti-Replay Sliding Window (crycare_replay_*)
// ============================================================================

static bool test_replay_null_init_and_reset_seq_zero(void) {
    crycare_replay_state_t st;

    TEST_ASSERT(!crycare_replay_accept(NULL, 0U));
    crycare_replay_init(NULL);
    crycare_replay_reset(NULL);

    crycare_replay_init(&st);
    TEST_ASSERT(!st.initialized);
    // Uninitialized state accepts seq = 0
    TEST_ASSERT(crycare_replay_accept(&st, 0U));
    TEST_ASSERT(st.initialized);
    TEST_ASSERT(st.highest_seq == 0U);
    // Duplicate seq = 0 rejected
    TEST_ASSERT(!crycare_replay_accept(&st, 0U));

    // Reset allows seq = 0 again (e.g. upon re-pair)
    crycare_replay_reset(&st);
    TEST_ASSERT(!st.initialized);
    TEST_ASSERT(crycare_replay_accept(&st, 0U));
    return true;
}

static bool test_replay_monotonic_and_large_forward_jumps(void) {
    crycare_replay_state_t st;
    crycare_replay_init(&st);

    TEST_ASSERT(crycare_replay_accept(&st, 10U));
    // Jump forward within window (delta = 5 < 32)
    TEST_ASSERT(crycare_replay_accept(&st, 15U));
    TEST_ASSERT(st.highest_seq == 15U);
    TEST_ASSERT(!crycare_replay_accept(&st, 15U));
    TEST_ASSERT(!crycare_replay_accept(&st, 10U)); // Already seen before jump

    // Jump forward exactly 32 (15->47): window_mask resets to 1U (47 seen; 16..46 unseen, <=15 behind window)
    TEST_ASSERT(crycare_replay_accept(&st, 47U));
    TEST_ASSERT(st.highest_seq == 47U);
    // Exact window tail (back = 31 -> seq 16) is accepted once, then rejected on replay
    TEST_ASSERT(crycare_replay_accept(&st, 16U));
    TEST_ASSERT(!crycare_replay_accept(&st, 16U));
    // Unseen seq 46 (back = 1) accepted once, then rejected on replay
    TEST_ASSERT(crycare_replay_accept(&st, 46U));
    TEST_ASSERT(!crycare_replay_accept(&st, 46U));
    // seq 15 is back = 32 behind 47 -> rejected
    TEST_ASSERT(!crycare_replay_accept(&st, 15U));

    // Large forward jump (>= 32)
    TEST_ASSERT(crycare_replay_accept(&st, 5047U));
    TEST_ASSERT(st.highest_seq == 5047U);
    TEST_ASSERT(!crycare_replay_accept(&st, 5047U));
    TEST_ASSERT(!crycare_replay_accept(&st, 5000U)); // back = 47 >= 32
    return true;
}

static bool test_replay_out_of_order_window_and_cutoff(void) {
    crycare_replay_state_t st;
    crycare_replay_init(&st);

    TEST_ASSERT(crycare_replay_accept(&st, 100U));
    TEST_ASSERT(crycare_replay_accept(&st, 140U)); // highest=140, valid unseen behind: [109..139]

    // Out-of-order near head (back=1) accepted once, rejected on replay
    TEST_ASSERT(crycare_replay_accept(&st, 139U));
    TEST_ASSERT(!crycare_replay_accept(&st, 139U));

    // Exact window edge: back = 31 (seq = 140 - 31 = 109) accepted once, rejected on replay
    TEST_ASSERT(crycare_replay_accept(&st, 109U));
    TEST_ASSERT(!crycare_replay_accept(&st, 109U));

    // Exact cutoff: back = 32 (seq = 140 - 32 = 108) rejected
    TEST_ASSERT(!crycare_replay_accept(&st, 108U));
    TEST_ASSERT(!crycare_replay_accept(&st, 0U));
    return true;
}

static bool test_replay_uint32_wraparound_and_halfspace_boundary(void) {
    crycare_replay_state_t st;
    crycare_replay_init(&st);

    // Forward wraparound across 0xFFFFFFFF -> 0x00000000
    TEST_ASSERT(crycare_replay_accept(&st, 0xFFFFFFF8U));
    TEST_ASSERT(crycare_replay_accept(&st, 0xFFFFFFFFU));
    TEST_ASSERT(crycare_replay_accept(&st, 0x00000000U));
    TEST_ASSERT(crycare_replay_accept(&st, 0x00000001U));
    TEST_ASSERT(st.highest_seq == 0x00000001U);

    // Duplicate 0x00000000 and 0xFFFFFFFF rejected
    TEST_ASSERT(!crycare_replay_accept(&st, 0x00000000U));
    TEST_ASSERT(!crycare_replay_accept(&st, 0xFFFFFFFFU));

    // Unseen out-of-order 0xFFFFFFFE (back = 3) accepted once, then rejected
    TEST_ASSERT(crycare_replay_accept(&st, 0xFFFFFFFEU));
    TEST_ASSERT(!crycare_replay_accept(&st, 0xFFFFFFFEU));

    // 0x80000000 half-space boundary from highest_seq = 0x00000001:
    // delta = 0x80000001 - 0x00000001 = 0x80000000 (>= 0x80000000U -> treated as behind >= 32 -> rejected)
    TEST_ASSERT(!crycare_replay_accept(&st, 0x80000001U));
    // delta = 0x80000000 - 0x00000001 = 0x7FFFFFFF (< 0x80000000U -> forward jump -> accepted)
    TEST_ASSERT(crycare_replay_accept(&st, 0x80000000U));
    TEST_ASSERT(st.highest_seq == 0x80000000U);
    return true;
}

// ============================================================================
// Group 6: Startup hop_counter Cadence (crycare_hop_cadence_*)
// ============================================================================

static bool test_hop_cadence_128_chunks_fixes_startup_overlap(void) {
    crycare_hop_cadence_t cad;
    crycare_hop_cadence_init(&cad, 32000U, 16000U);

    size_t triggers[8];
    size_t trig_count = 0U;

    for (size_t chunk = 1U; chunk <= 128U; chunk++) {
        bool fire = crycare_hop_cadence_on_chunk(&cad, 512U);
        if (chunk < 63U) {
            TEST_ASSERT(!fire);
            TEST_ASSERT(!cad.window_primed);
            TEST_ASSERT(cad.hop_counter == 0U);
        } else if (chunk == 63U) {
            TEST_ASSERT(fire);
            TEST_ASSERT(cad.window_primed);
            TEST_ASSERT(cad.total_filled == 32000U);
            TEST_ASSERT(cad.hop_counter == 0U);
        } else if (chunk == 64U) {
            // Regression assertion: chunk 64 MUST NOT trigger (fixes 32 ms / 98.4% overlap bug)
            TEST_ASSERT(!fire);
        }
        if (fire) {
            TEST_ASSERT(trig_count < 8U);
            triggers[trig_count++] = chunk;
        }
    }

    TEST_ASSERT(trig_count == 3U);
    TEST_ASSERT(triggers[0] == 63U);
    TEST_ASSERT(triggers[1] == 95U);  // 32 * 512 = 16384 samples (~1024 ms) after #1
    TEST_ASSERT(triggers[2] == 126U); // 31 * 512 + 384 - 16000 = 256 remaining -> 1000 ms avg
    TEST_ASSERT(cad.hop_counter == 256U + 512U + 512U);
    return true;
}

static bool test_hop_cadence_boundaries_and_null_safe(void) {
    crycare_hop_cadence_init(NULL, 32000U, 16000U);
    TEST_ASSERT(!crycare_hop_cadence_on_chunk(NULL, 512U));

    crycare_hop_cadence_t cad;
    crycare_hop_cadence_init(&cad, 0U, 16000U);
    TEST_ASSERT(!crycare_hop_cadence_on_chunk(&cad, 512U));

    crycare_hop_cadence_init(&cad, 32000U, 0U);
    TEST_ASSERT(!crycare_hop_cadence_on_chunk(&cad, 512U));

    crycare_hop_cadence_init(&cad, 32000U, 16000U);
    TEST_ASSERT(!crycare_hop_cadence_on_chunk(&cad, 0U));
    TEST_ASSERT(cad.total_filled == 0U);

    // Exact single-chunk prime + exact hop trigger
    crycare_hop_cadence_init(&cad, 1024U, 512U);
    TEST_ASSERT(crycare_hop_cadence_on_chunk(&cad, 1024U));
    TEST_ASSERT(cad.window_primed && cad.hop_counter == 0U);
    TEST_ASSERT(crycare_hop_cadence_on_chunk(&cad, 512U));
    TEST_ASSERT(cad.hop_counter == 0U);
    return true;
}

// ============================================================================
// Group 7: Non-Blocking MQTT Alert Queue Contract (mqtt_alert_msg_t)
// ============================================================================

typedef struct {
    mqtt_alert_msg_t items[CRYCARE_MQTT_ALERT_QUEUE_DEPTH];
    size_t head;
    size_t tail;
    size_t count;
} test_mqtt_ring_t;

static bool test_ring_send_nonblocking(test_mqtt_ring_t *q, const mqtt_alert_msg_t *msg) {
    if (q->count >= CRYCARE_MQTT_ALERT_QUEUE_DEPTH) {
        return false;
    }
    q->items[q->tail] = *msg;
    q->tail = (q->tail + 1U) % CRYCARE_MQTT_ALERT_QUEUE_DEPTH;
    q->count++;
    return true;
}

static bool test_ring_recv_nonblocking(test_mqtt_ring_t *q, mqtt_alert_msg_t *out) {
    if (q->count == 0U) {
        return false;
    }
    *out = q->items[q->head];
    q->head = (q->head + 1U) % CRYCARE_MQTT_ALERT_QUEUE_DEPTH;
    q->count--;
    return true;
}

static bool test_mqtt_alert_queue_contract_and_nonblocking_ring(void) {
    TEST_ASSERT(CRYCARE_MQTT_ALERT_QUEUE_DEPTH == 4U);
    TEST_ASSERT(sizeof(mqtt_alert_msg_t) >= 5U && sizeof(mqtt_alert_msg_t) <= 8U);

    test_mqtt_ring_t q;
    memset(&q, 0, sizeof(q));

    const mqtt_alert_msg_t inputs[5] = {
        {.conf_pct = 81U, .dbfs = -24, .f0_hz = 380U, .duty_cycle = 28U},
        {.conf_pct = 88U, .dbfs = -19, .f0_hz = 440U, .duty_cycle = 42U},
        {.conf_pct = 93U, .dbfs = -15, .f0_hz = 510U, .duty_cycle = 55U},
        {.conf_pct = 97U, .dbfs = -12, .f0_hz = 620U, .duty_cycle = 67U},
        {.conf_pct = 99U, .dbfs = -8,  .f0_hz = 700U, .duty_cycle = 80U},
    };

    for (size_t i = 0U; i < 4U; i++) {
        TEST_ASSERT(test_ring_send_nonblocking(&q, &inputs[i]));
    }
    // 5th item must fail immediately without blocking when full
    TEST_ASSERT(!test_ring_send_nonblocking(&q, &inputs[4]));
    TEST_ASSERT(q.count == CRYCARE_MQTT_ALERT_QUEUE_DEPTH);

    // Drain FIFO and verify exact payload fields preserved
    for (size_t i = 0U; i < 4U; i++) {
        mqtt_alert_msg_t out;
        memset(&out, 0, sizeof(out));
        TEST_ASSERT(test_ring_recv_nonblocking(&q, &out));
        TEST_ASSERT(out.conf_pct == inputs[i].conf_pct);
        TEST_ASSERT(out.dbfs == inputs[i].dbfs);
        TEST_ASSERT(out.f0_hz == inputs[i].f0_hz);
        TEST_ASSERT(out.duty_cycle == inputs[i].duty_cycle);
    }

    mqtt_alert_msg_t empty_out;
    TEST_ASSERT(!test_ring_recv_nonblocking(&q, &empty_out));

    // Wraparound enqueue/drain after emptying
    TEST_ASSERT(test_ring_send_nonblocking(&q, &inputs[4]));
    TEST_ASSERT(test_ring_recv_nonblocking(&q, &empty_out));
    TEST_ASSERT(empty_out.conf_pct == 99U && empty_out.dbfs == -8 &&
                empty_out.f0_hz == 700U && empty_out.duty_cycle == 80U);
    return true;
}

// ============================================================================
// Main Runner
// ============================================================================

int main(void) {
    printf("=== CryCare Firmware Pure Logic Unit Tests (Host C11) ===\n");

    // Group 1: Protocol & Checksum
    RUN_TEST(test_packet_size_16);
    RUN_TEST(test_packet_valid_all_events);
    RUN_TEST(test_packet_pong_chan_and_aux_u32);
    RUN_TEST(test_packet_single_bit_flip_rejected);
    RUN_TEST(test_packet_wrong_magic_rejected);
    RUN_TEST(test_packet_wrong_length_rejected);
    RUN_TEST(test_packet_null_pointers_rejected);
    RUN_TEST(test_packet_payload_fields_preserved);

    // Group 2: Anti-False-Positive Cry Detector
    RUN_TEST(test_detector_energy_gate_resets_consec);
    RUN_TEST(test_detector_invalid_conf_rejected);
    RUN_TEST(test_detector_single_transient_fp_prevented);
    RUN_TEST(test_detector_three_consecutive_windows_default_alert);
    RUN_TEST(test_detector_single_window_bypass_removed);
    RUN_TEST(test_detector_low_duty_impulse_rejected);
    RUN_TEST(test_detector_f0_range_gating_unconditional);
    RUN_TEST(test_detector_set_required_consec_hits_and_tuning);
    RUN_TEST(test_detector_set_f0_range_bounds_and_gating);
    RUN_TEST(test_detector_cooldown_enforcement_and_wrap);
    RUN_TEST(test_detector_ack_silence_and_wrap);
    RUN_TEST(test_detector_dynamic_threshold_bounds);
    RUN_TEST(test_detector_null_and_bad_init_safe);

    // Group 3: C3 Escalating Alarm FSM
    RUN_TEST(test_fsm_init_idle);
    RUN_TEST(test_fsm_cry_starts_soft_and_ignores_repeated_cry);
    RUN_TEST(test_fsm_escalation_boundary_60s);
    RUN_TEST(test_fsm_ack_from_soft_and_escalated);
    RUN_TEST(test_fsm_auto_timeout_180s);
    RUN_TEST(test_fsm_uint32_wraparound);

    // Group 4: Zero-Malloc MQTT Command JSON & MAC Parser
    RUN_TEST(test_cmd_parse_ack_and_off_ack);
    RUN_TEST(test_cmd_parse_threshold_val_and_value);
    RUN_TEST(test_cmd_parse_threshold_invalid_rejected);
    RUN_TEST(test_cmd_parse_pair_c3_mac_upper_and_lower);
    RUN_TEST(test_mac_parse_malformed_rejected);
    RUN_TEST(test_cmd_parse_oversized_payload_rejected);
    RUN_TEST(test_cmd_parse_empty_null_unknown_garbage_rejected);
    RUN_TEST(test_cmd_parse_nested_objects_ignored_safely);

    // Group 5: ESP-NOW Anti-Replay Sliding Window
    RUN_TEST(test_replay_null_init_and_reset_seq_zero);
    RUN_TEST(test_replay_monotonic_and_large_forward_jumps);
    RUN_TEST(test_replay_out_of_order_window_and_cutoff);
    RUN_TEST(test_replay_uint32_wraparound_and_halfspace_boundary);

    // Group 6: Startup hop_counter Cadence
    RUN_TEST(test_hop_cadence_128_chunks_fixes_startup_overlap);
    RUN_TEST(test_hop_cadence_boundaries_and_null_safe);

    // Group 7: Non-Blocking MQTT Alert Queue Contract
    RUN_TEST(test_mqtt_alert_queue_contract_and_nonblocking_ring);

    printf("=========================================================\n");
    printf("RESULT: %d/%d PASSED (%d FAILED)\n",
           s_tests_run - s_tests_failed, s_tests_run, s_tests_failed);
    return (s_tests_failed == 0) ? 0 : 1;
}
