idf_component_register(SRCS "src/i2s_mic.c" "main.c" "src/espnow_trans.c" "src/acoustic_dsp.c" "src/ai_inference.cpp" "src/mqtt_app.c"
                       INCLUDE_DIRS "include" "."
                       EMBED_TXTFILES "cert/emqxsl-ca.crt")
