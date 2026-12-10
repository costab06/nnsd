cmake_minimum_required(VERSION 3.20)
project(nnsd C CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# RTX 4060 = Ada Lovelace = sm_89
set(CMAKE_CUDA_ARCHITECTURES 89)

# Optimized build: full optimization + native SIMD (AVX2 on this machine), pthreads-safe
add_compile_options(-march=native -D_REENTRANT)

option(NNSD_ENABLE_SANITIZERS
    "Enable address and undefined behavior sanitizers for CPU tests"
    OFF
)

if(NNSD_ENABLE_SANITIZERS)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:C>:-O1>
        $<$<COMPILE_LANGUAGE:C>:-g>
        $<$<COMPILE_LANGUAGE:C>:-fno-omit-frame-pointer>
        $<$<COMPILE_LANGUAGE:C>:-fsanitize=address,undefined>
    )

    add_link_options(
        $<$<LINK_LANGUAGE:C>:-fsanitize=address,undefined>
        $<$<LINK_LANGUAGE:C>:-fno-omit-frame-pointer>
    )
endif()


# ── cJSON ──────────────────────────────────────────────────────────────────────
add_library(cjson STATIC
    src/lib/cJSON/cJSON.c
)
target_include_directories(cjson PUBLIC src/lib/cJSON)

# ── libcsv ────────────────────────────────────────────────────────────────────
add_library(libcsv STATIC
    src/lib/libcsv/libcsv.c
)
target_include_directories(libcsv PUBLIC src/lib/libcsv)

# ── utils ─────────────────────────────────────────────────────────────────────
add_library(utils STATIC
    src/utils/tcp_utils.c
    src/utils/rest_server.c
    src/utils/log_utils.c
    src/utils/daemon.c
    src/utils/config.c
)
target_include_directories(utils PUBLIC
    src/utils
    src/h
    src/lib/cJSON
)

# ── NeuralNetInC daemon ───────────────────────────────────────────────────────────────
add_executable(nnsd
    src/nnsd/nnsd.c
    src/nnsd/nn_sysinfo.c
    src/nnsd/nn_network.c
    src/nnsd/nn_fileio.c
    src/nnsd/nn_math.c
    src/nnsd/nn_training.c
    src/nnsd/nn_packet.c
    src/nnsd/nn_cuda.cu
)
target_include_directories(nnsd PRIVATE
    src/h
    src/lib/cJSON
    src/lib/libcsv
)
target_compile_definitions(nnsd PRIVATE USE_CUDA)
target_link_directories(nnsd PRIVATE /usr/lib/x86_64-linux-gnu/stubs)
target_link_libraries(nnsd PRIVATE
    utils
    cjson
    libcsv
    pthread
    m
    cuda
    nvidia-ml
)


# Phase 0 unit tests
include(CTest)

if(BUILD_TESTING)

    # Compile the current daemon sources for CPU unit testing.
    # Rename main so each test can provide its own entry point.
    add_library(nnsd_test_core OBJECT
        src/nnsd/nnsd.c
        src/nnsd/nn_sysinfo.c
        src/nnsd/nn_network.c
        src/nnsd/nn_fileio.c
        src/nnsd/nn_math.c
        src/nnsd/nn_training.c
        src/nnsd/nn_packet.c
    )

    target_compile_definitions(nnsd_test_core PRIVATE
        main=nnsd_main
    )

    target_include_directories(nnsd_test_core PRIVATE
        src/h
        src/utils
        src/lib/cJSON
        src/lib/libcsv
    )

    target_link_libraries(nnsd_test_core PUBLIC
        utils cjson libcsv pthread m
    )

    function(add_nnsd_test name)
        add_executable(${name}
            src/tests/unit/${name}.c
        )

        target_include_directories(${name} PRIVATE
            src/h
            src/utils
            src/lib/cJSON
            src/lib/libcsv
        )

        target_link_libraries(${name} PRIVATE ${ARGN})
        add_test(NAME ${name} COMMAND ${name})
    endfunction()

    add_nnsd_test(test_config utils pthread m)
    add_nnsd_test(test_log utils pthread m)
    add_nnsd_test(test_packet utils cjson pthread m)

    add_nnsd_test(test_math nnsd_test_core)
    add_nnsd_test(test_network nnsd_test_core)
    add_nnsd_test(test_fileio nnsd_test_core)

    set_tests_properties(test_fileio PROPERTIES
        LABELS "fileio;validation"
        TIMEOUT 60
    )
    add_nnsd_test(test_status nnsd_test_core)
    add_nnsd_test(test_sysinfo nnsd_test_core)

    # Existing tests use fixed temporary filenames.
    # Prevent interference during parallel CTest execution.
    set_tests_properties(
        test_config
        test_log
        test_packet
        test_math
        test_network
        test_status
        test_sysinfo
        PROPERTIES RUN_SERIAL TRUE
    )

endif()
# Add at the bottom of the repository's root CMakeLists.txt:
option(NNSD_BUILD_BENCHMARKS "Build local performance benchmarks" OFF)
if(NNSD_BUILD_BENCHMARKS)
    add_executable(nnsd_bench
        benchmarks/benchmark_core.c
        src/nnsd/nn_math.c
        src/nnsd/nn_cuda.cu
        src/utils/log_utils.c
    )
    target_include_directories(nnsd_bench PRIVATE src/h)
    target_compile_definitions(nnsd_bench PRIVATE USE_CUDA)
    target_link_libraries(nnsd_bench PRIVATE pthread m)
    set_target_properties(nnsd_bench PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

# CUDA numerical regression tests
option(NNSD_BUILD_CUDA_TESTS
    "Build numerical regression tests requiring a CUDA GPU"
    OFF
)

if(BUILD_TESTING AND NNSD_BUILD_CUDA_TESTS)

    add_executable(test_cuda_math
        src/tests/unit/test_cuda_math.c
        src/nnsd/nn_math.c
        src/nnsd/nn_cuda.cu
        src/utils/log_utils.c
    )

    target_include_directories(test_cuda_math PRIVATE
        src/h
    )

    target_compile_definitions(test_cuda_math PRIVATE
        USE_CUDA
    )

    target_link_libraries(test_cuda_math PRIVATE
        pthread m
    )

    set_target_properties(test_cuda_math PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
    )

    add_test(
        NAME test_cuda_math
        COMMAND test_cuda_math
    )

    set_tests_properties(test_cuda_math PROPERTIES
        RUN_SERIAL TRUE
        LABELS "cuda;numerical"
        TIMEOUT 60
    )

endif()

# Production CPU numerical regression.
if(BUILD_TESTING)
    add_nnsd_test(test_cpu_math)

    target_sources(test_cpu_math PRIVATE
        $<TARGET_OBJECTS:nnsd_test_core>
    )

    target_link_libraries(test_cpu_math PRIVATE
        utils
        cjson
        libcsv
        pthread
        m
    )

    set_tests_properties(test_cpu_math PROPERTIES
        RUN_SERIAL TRUE
        LABELS "cpu;numerical"
        TIMEOUT 120
    )
endif()

# Production packet parameter validation.
if(BUILD_TESTING)
    add_nnsd_test(test_packet_validation)

    target_sources(test_packet_validation PRIVATE
        $<TARGET_OBJECTS:nnsd_test_core>
    )

    target_link_libraries(test_packet_validation PRIVATE
        utils
        cjson
        libcsv
        pthread
        m
    )

    set_tests_properties(test_packet_validation PROPERTIES
        RUN_SERIAL TRUE
        LABELS "packet;validation"
        TIMEOUT 30
    )
endif()

if(BUILD_TESTING)
    add_executable(test_normalization
        src/tests/unit/test_normalization.c)

    target_include_directories(test_normalization
        PRIVATE src/h)

    target_link_libraries(test_normalization PRIVATE m)

    add_test(NAME test_normalization
             COMMAND test_normalization)

    set_tests_properties(test_normalization
        PROPERTIES LABELS "numerical")
endif()

# Independent output activation, loss and derivative validation.
if(BUILD_TESTING)
    add_nnsd_test(test_output_math)
    target_link_libraries(test_output_math PRIVATE m)
    set_tests_properties(test_output_math PROPERTIES
        LABELS "numerical")
endif()
