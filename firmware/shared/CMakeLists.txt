idf_component_register(SRCS "crycare_protocols.c" "crycare_logic.c" "crycare_nvs.c" "wifi_sta.c"
                       INCLUDE_DIRS "."
                       REQUIRES nvs_flash esp_netif esp_wifi esp_event esp_timer)
