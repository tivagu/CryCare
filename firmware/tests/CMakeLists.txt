cmake_minimum_required(VERSION 3.16)
project(crycare_host_tests LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

enable_testing()

add_executable(test_crycare_logic
    test_crycare_logic.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../shared/crycare_logic.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../shared/crycare_protocols.c
)

target_include_directories(test_crycare_logic PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../shared
)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test_crycare_logic PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
    )
    target_link_libraries(test_crycare_logic PRIVATE m)
endif()

add_test(NAME crycare_logic_host_tests COMMAND test_crycare_logic)
