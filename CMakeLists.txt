cmake_minimum_required(VERSION 3.20)
project(ulac256 VERSION 1.9.0 LANGUAGES C CXX)

if(APPLE AND CMAKE_SYSTEM_NAME STREQUAL "iOS")
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(ULAC_ENABLE_SANITIZERS "Enable ASan and UBSan" OFF)
option(ULAC_BUILD_TESTS "Build unit tests and benchmarks" ON)
option(ULAC_BUILD_TOOLS "Build ulac_node and ulac_hubd CLI tools" ON)
option(ULAC_ENABLE_NO_FP_CHECK "Register CTest check_no_fp.sh for libulac256.a" ON)
option(ULAC_ENABLE_AVX2 "Enable runtime-dispatched x86_64 AVX2 256-bit integer SIMD kernels (baseline remains SSE2/SSE4.2)" ON)

find_package(Threads REQUIRED)

# Strictly integer core library libulac256.a (0 FP instructions guaranteed!)
add_library(ulac256 STATIC
    src/dsp/ulac_lpc.cpp
    src/dsp/ulac_rans4.cpp
    src/dsp/ulac_codec.cpp
    src/transport/ulac_packet.cpp
    src/transport/ulac_fec.cpp
    src/transport/ulac_plc.cpp
    src/transport/ulac_rx_matrix.cpp
    src/sync/ulac_asrc.cpp
    src/sync/ulac_worker_pool.cpp
    src/sync/ulac_pll.cpp
    src/sync/ulac_playout.cpp
    src/sync/ulac_abr.cpp
    src/sync/ulac_avsync.cpp
    src/sync/ulac_av_bridge.cpp
)

add_library(ulac_dsp ALIAS ulac256)
target_link_libraries(ulac256 PUBLIC Threads::Threads)

target_include_directories(ulac256
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/transport>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/sync>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp
)

set(_ULAC_IS_X86_64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64" OR CMAKE_OSX_ARCHITECTURES MATCHES "x86_64" OR (MSVC AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "ARM64"))
    set(_ULAC_IS_X86_64 TRUE)
endif()

if(ULAC_ENABLE_AVX2 AND _ULAC_IS_X86_64)
    target_sources(ulac256 PRIVATE src/dsp/ulac_simd_avx2.cpp)
    target_compile_definitions(ulac256 PRIVATE ULAC_HAVE_RUNTIME_AVX2=1)
    if(MSVC)
        set_source_files_properties(src/dsp/ulac_simd_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(src/dsp/ulac_simd_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
    endif()
endif()

if(MSVC)
    target_compile_options(ulac256 PRIVATE /W4 /WX)
else()
    target_compile_options(ulac256 PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror
        -fno-math-errno -fno-jump-tables
    )
    if(_ULAC_IS_X86_64)
        target_compile_options(ulac256 PRIVATE -mssse3)
    endif()
endif()

if(ULAC_ENABLE_SANITIZERS AND NOT MSVC)
    target_compile_options(ulac256 PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(ulac256 PUBLIC -fsanitize=address,undefined)
endif()

# Platform Network Engine + Native OS Audio HAL library (separated so libulac256.a stays 0-FP)
set(ULAC_HAL_SOURCES src/net/ulac_udp_engine.cpp)
if(APPLE AND CMAKE_SYSTEM_NAME STREQUAL "iOS")
    list(APPEND ULAC_HAL_SOURCES src/hal/ulac_hal_ios.mm)
elseif(APPLE)
    list(APPEND ULAC_HAL_SOURCES src/hal/ulac_hal_macos.cpp)
elseif(ANDROID)
    list(APPEND ULAC_HAL_SOURCES src/hal/ulac_hal_android.cpp)
elseif(WIN32)
    list(APPEND ULAC_HAL_SOURCES src/hal/ulac_hal_win32.cpp)
elseif(UNIX)
    list(APPEND ULAC_HAL_SOURCES src/hal/ulac_hal_linux.cpp)
endif()

add_library(ulac_net_hal STATIC ${ULAC_HAL_SOURCES})
target_link_libraries(ulac_net_hal PUBLIC ulac256)
target_include_directories(ulac_net_hal PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/net
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hal
)

if(APPLE AND CMAKE_SYSTEM_NAME STREQUAL "iOS")
    target_link_libraries(ulac_net_hal PUBLIC "-framework AVFoundation" "-framework AudioToolbox")
elseif(APPLE)
    target_link_libraries(ulac_net_hal PUBLIC "-framework CoreAudio" "-framework AudioToolbox")
elseif(ANDROID)
    target_link_libraries(ulac_net_hal PUBLIC aaudio)
elseif(WIN32)
    target_link_libraries(ulac_net_hal PUBLIC ws2_32 ole32 avrt winmm)
    target_compile_definitions(ulac_net_hal PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
elseif(UNIX)
    target_link_libraries(ulac_net_hal PUBLIC asound)
endif()

if(ULAC_BUILD_TOOLS AND NOT (APPLE AND CMAKE_SYSTEM_NAME STREQUAL "iOS"))
    add_executable(ulac_hubd tools/ulac_hubd.cpp)
    target_link_libraries(ulac_hubd PRIVATE ulac_net_hal)

    add_executable(ulac_node
        tools/ulac_node.cpp
        tests/test_signals.cpp
    )
    target_include_directories(ulac_node PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(ulac_node PRIVATE ulac_net_hal)
endif()

if(ULAC_BUILD_TESTS)
    enable_testing()

    add_executable(ulac_c99_test tests/test_c99_api.c)
    target_link_libraries(ulac_c99_test PRIVATE ulac256)
    if(NOT MSVC)
        target_compile_options(ulac_c99_test PRIVATE -std=c99 -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME ulac_c99_api COMMAND ulac_c99_test)

    add_executable(ulac_unit_tests
        tests/test_signals.cpp
        tests/test_ulac.cpp
    )
    target_link_libraries(ulac_unit_tests PRIVATE ulac256)
    if(NOT MSVC)
        target_compile_options(ulac_unit_tests PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME ulac_unit_tests COMMAND ulac_unit_tests)

    # Golden Invariant #3: 10 canonical SHA-256 digests, identical on every platform/compiler
    add_executable(test_bit_identity
        tests/test_signals.cpp
        tests/test_bit_identity.cpp
    )
    target_link_libraries(test_bit_identity PRIVATE ulac256)
    add_test(NAME test_bit_identity COMMAND test_bit_identity)

    # v1.5: ABR L0 -> L3 -> L0 on realistic Wi-Fi jitter, 250 ms playout, two-speed relaxation
    add_executable(test_abr_playout tests/test_abr_playout.cpp)
    target_link_libraries(test_abr_playout PRIVATE ulac256)
    add_test(NAME test_abr_playout COMMAND test_abr_playout)

    # v1.7.0/v1.7.1-eth 24/7 audit: pkt_seq 2^32 wrap under loss (XOR, Cauchy, RAID-6 34/32 FEC), sample_seq 1.728e12,
    # Multi-Tile v2 and slice v3 containers, constant-channel tiles, 2048-sample playout ring
    add_executable(test_24x7_wraparound
        tests/test_signals.cpp
        tests/test_24x7_wraparound.cpp
    )
    target_link_libraries(test_24x7_wraparound PRIVATE ulac256)
    add_test(NAME test_24x7_wraparound COMMAND test_24x7_wraparound)

    # v1.8.0 link-flap resilience: 300 ms blackout mid-stream (256 ch L0), PLL hold, LINK_GAP mute, recentre
    add_executable(test_link_flap_recovery
        tests/test_signals.cpp
        tests/test_link_flap_recovery.cpp
    )
    target_link_libraries(test_link_flap_recovery PRIVATE ulac256)
    add_test(NAME test_link_flap_recovery COMMAND test_link_flap_recovery)

    # Real 127.0.0.1 sockets + lock-free ring stress
    add_executable(test_udp_hal_pipeline
        tests/test_signals.cpp
        tests/test_udp_hal_pipeline.cpp
    )
    target_link_libraries(test_udp_hal_pipeline PRIVATE ulac_net_hal)
    add_test(NAME test_udp_hal_pipeline COMMAND test_udp_hal_pipeline)

    # v1.9.0-unified: Zero-RT-Allocation Guard (PolyphaseAsrc + ChronoRxMatrix), 48/96 kHz, 24-sample 0.5 ms IEM & ulac_midi.h
    add_executable(test_zero_rt_alloc_and_midi
        tests/test_signals.cpp
        tests/test_zero_rt_alloc_and_midi.cpp
    )
    target_link_libraries(test_zero_rt_alloc_and_midi PRIVATE ulac_net_hal)
    if(MSVC)
        target_compile_options(test_zero_rt_alloc_and_midi PRIVATE /W4 /WX)
    else()
        target_compile_options(test_zero_rt_alloc_and_midi PRIVATE -Wall -Wextra -Werror $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
    endif()
    add_test(NAME test_zero_rt_alloc_and_midi COMMAND test_zero_rt_alloc_and_midi)

    # ARCH-03B: Runtime CPUID + XGETBV AVX2 vs forced SSE4.2/baseline bit-exact equivalence (rt_alloc == 0)
    add_executable(test_arch03b_simd_cpuid_equivalence
        tests/test_signals.cpp
        tests/test_arch03b_simd_cpuid_equivalence.cpp
    )
    target_link_libraries(test_arch03b_simd_cpuid_equivalence PRIVATE ulac256)
    if(MSVC)
        target_compile_options(test_arch03b_simd_cpuid_equivalence PRIVATE /W4 /WX)
    else()
        target_compile_options(test_arch03b_simd_cpuid_equivalence PRIVATE -Wall -Wextra -Werror $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
    endif()
    add_test(NAME test_arch03b_simd_cpuid_equivalence COMMAND test_arch03b_simd_cpuid_equivalence)

    if(NOT MSVC)
        target_compile_options(test_bit_identity PRIVATE -Wall -Wextra -Werror)
        target_compile_options(test_udp_hal_pipeline PRIVATE -Wall -Wextra -Werror)
    endif()

    add_executable(ulac_bench
        tests/test_signals.cpp
        tests/ulac_bench.cpp
    )
    target_link_libraries(ulac_bench PRIVATE ulac256)
    if(NOT MSVC)
        target_compile_options(ulac_bench PRIVATE -Wall -Wextra -Werror)
    endif()

    if(ULAC_ENABLE_NO_FP_CHECK AND MSVC)
        add_test(
            NAME ulac_no_fp_check
            COMMAND powershell -NoProfile -ExecutionPolicy Bypass
                    -File ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_no_fp_msvc.ps1 -Build ${CMAKE_BINARY_DIR}
        )
    endif()
    if(ULAC_ENABLE_NO_FP_CHECK AND NOT WIN32)
        add_test(
            NAME ulac_no_fp_check
            COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_no_fp.sh $<TARGET_FILE:ulac256>
        )
    endif()
endif()
