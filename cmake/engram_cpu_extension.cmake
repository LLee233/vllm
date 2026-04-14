# Lightweight CPU extension for Engram ops.
# Builds only the engram-related CPU kernels into a separate _engram_cpu
# Python extension. Intended for use with VLLM_TARGET_DEVICE=xpu when
# VLLM_ENGRAM_CPU=1 so that the XPU build can also expose CPU-side Engram ops.

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS ON)

# -----------------------------------------------------------------------
# Compiler check
# -----------------------------------------------------------------------
if (NOT (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
        CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12.3))
    message(FATAL_ERROR "Engram CPU extension requires gcc/g++ >= 12.3")
endif()

# -----------------------------------------------------------------------
# Include paths
# -----------------------------------------------------------------------
include_directories("${CMAKE_SOURCE_DIR}/csrc")
include_directories("${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels")

# -----------------------------------------------------------------------
# Compile flags  (AVX-512 + AMX required for all engram kernels)
# -----------------------------------------------------------------------
set(ENGRAM_CXX_FLAGS
    "-fopenmp"
    "-mf16c"
    "-mavx512f"
    "-mavx512vl"
    "-mavx512bw"
    "-mavx512dq"
    "-mavx512bf16"
    "-mavx512vnni"
    "-mamx-bf16"
    "-mamx-tile"
    "-DVLLM_CPU_EXTENSION"
    "-DCPU_CAPABILITY_AMXBF16")

# -----------------------------------------------------------------------
# Source files
# -----------------------------------------------------------------------
set(ENGRAM_CPU_SRCS
    "csrc/cpu/sgl-kernels/engram.cpp"
    "csrc/cpu/sgl-kernels/norm.cpp"
    "csrc/cpu/sgl-kernels/mamba/conv.cpp"
    "csrc/cpu/sgl-kernels/gemm.cpp"
    "csrc/cpu/sgl-kernels/engram_torch_bindings.cpp")

message(STATUS "Engram CPU extension source files: ${ENGRAM_CPU_SRCS}")

# -----------------------------------------------------------------------
# Extension target
# -----------------------------------------------------------------------
define_extension_target(
    _engram_cpu
    DESTINATION vllm
    LANGUAGE CXX
    SOURCES ${ENGRAM_CPU_SRCS}
    COMPILE_FLAGS ${ENGRAM_CXX_FLAGS}
    USE_SABI 3
    WITH_SOABI
)

target_compile_definitions(_engram_cpu PRIVATE CPU_CAPABILITY_AVX512)

message(STATUS "Engram CPU extension (_engram_cpu) configured.")
