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
# ISA check: AVX512F + AVX512BF16 + AMX-BF16 are all required
# -----------------------------------------------------------------------
if (NOT CMAKE_SYSTEM_NAME MATCHES "Linux")
    message(FATAL_ERROR "Engram CPU extension is only supported on Linux.")
endif()

execute_process(COMMAND cat /proc/cpuinfo
                RESULT_VARIABLE _CPUINFO_RET
                OUTPUT_VARIABLE _CPUINFO)
if (NOT _CPUINFO_RET EQUAL 0)
    message(FATAL_ERROR "Engram CPU extension: failed to read /proc/cpuinfo")
endif()

foreach(_isa IN ITEMS "avx512f" "avx512bf16" "amx_bf16" "amx_tile")
    string(FIND "${_CPUINFO}" "${_isa}" _isa_pos)
    if (_isa_pos EQUAL -1)
        message(FATAL_ERROR
            "Engram CPU extension requires ${_isa} support, "
            "which was not found in /proc/cpuinfo. "
            "This extension requires Intel Sapphire Rapids (SPR) or later.")
    endif()
endforeach()

# -----------------------------------------------------------------------
# Include paths
# -----------------------------------------------------------------------
include_directories("${CMAKE_SOURCE_DIR}/csrc")
include_directories("${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels")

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
    "-mamx-tile")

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


message(STATUS "Engram CPU extension (_engram_cpu) configured.")
