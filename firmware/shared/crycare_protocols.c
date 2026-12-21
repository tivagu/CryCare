#include "crycare_protocols.h"

#include <string.h>

uint8_t checksum_xor(const crycare_packet_t *pkt) {
    if (pkt == NULL) {
        return 0U;
    }

    const uint8_t *bytes = (const uint8_t *)pkt;
    uint8_t sum = 0U;
    for (size_t i = 0U; i < sizeof(crycare_packet_t) - 1U; i++) {
        sum ^= bytes[i];
    }
    return sum;
}

bool crycare_packet_validate(const uint8_t *data, size_t len, crycare_packet_t *out_pkt) {
    if (data == NULL || out_pkt == NULL || len != sizeof(crycare_packet_t)) {
        return false;
    }

    memcpy(out_pkt, data, sizeof(crycare_packet_t));
    if (out_pkt->magic_byte != CRYCARE_MAGIC_BYTE) {
        return false;
    }

    if (out_pkt->event_type > (uint8_t)PONG_CHAN) {
        return false;
    }

    return (out_pkt->check == checksum_xor(out_pkt));
}

void crycare_packet_set_u32_aux(crycare_packet_t *pkt, uint32_t val) {
    if (pkt == NULL) {
        return;
    }

    pkt->back_up[0] = (uint8_t)(val & 0xFFU);
    pkt->back_up[1] = (uint8_t)((val >> 8) & 0xFFU);
    pkt->back_up[2] = (uint8_t)((val >> 16) & 0xFFU);
    pkt->back_up[3] = (uint8_t)((val >> 24) & 0xFFU);
}

uint32_t crycare_packet_get_u32_aux(const crycare_packet_t *pkt) {
    if (pkt == NULL) {
        return 0U;
    }

    return ((uint32_t)pkt->back_up[0]) |
           ((uint32_t)pkt->back_up[1] << 8) |
           ((uint32_t)pkt->back_up[2] << 16) |
           ((uint32_t)pkt->back_up[3] << 24);
}
