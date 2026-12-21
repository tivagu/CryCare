#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CRYCARE_MAGIC_BYTE 0xCC

typedef enum {
    CRY         = 0x00, // S3 -> C3: Baby cry detected
    ACK_PRESS   = 0x01, // C3 -> S3: Physical ACK button pressed
    OFF_ACK     = 0x02, // S3 -> C3: Remote ACK / Silence alarm from App/MQTT
    SENSITIVITY = 0x03, // Reserved sensitivity sync
    CARE_FEED   = 0x04, // C3 -> S3: Feeding care log button pressed
    CARE_DIAPER = 0x05, // C3 -> S3: Diaper change care log button pressed
    PAIR_REQ    = 0x06, // C3 -> S3: Auto-pairing discovery request
    PAIR_ACK    = 0x07, // S3 -> C3: Auto-pairing acknowledgement
    HEARTBEAT   = 0x08, // S3 -> C3: Periodic keepalive / channel presence
    PING_CHAN   = 0x09, // C3 -> S3: Active channel sweep probe (unicast ACK check)
    PONG_CHAN   = 0x0A  // S3 -> C3: Application-level channel sweep reply (echoes PING_CHAN seq_id)
} event_enum;

typedef struct __attribute__((packed)) {
    uint8_t  magic_byte; // Fixed CRYCARE_MAGIC_BYTE (0xCC)
    uint8_t  event_type; // event_enum value
    uint8_t  conf;       // Confidence percentage (0..100)
    uint16_t f0_hz;      // Fundamental frequency (Hz)
    int8_t   dbfs;       // Audio level (dBFS)
    uint8_t  duty_cycle; // Active cry duty cycle (%)
    uint32_t seq_id;     // Monotonic packet sequence ID
    uint8_t  back_up[4]; // Reserved / auxiliary payload bytes
    uint8_t  check;      // XOR checksum over first 15 bytes
} crycare_packet_t;

static_assert(sizeof(crycare_packet_t) == 16, "crycare_packet_t size must equal 16 bytes");

uint8_t checksum_xor(const crycare_packet_t *pkt);

bool crycare_packet_validate(const uint8_t *data, size_t len, crycare_packet_t *out_pkt);

void crycare_packet_set_u32_aux(crycare_packet_t *pkt, uint32_t val);

uint32_t crycare_packet_get_u32_aux(const crycare_packet_t *pkt);

#ifdef __cplusplus
}
#endif
