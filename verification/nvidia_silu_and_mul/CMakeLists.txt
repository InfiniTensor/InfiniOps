cmake_minimum_required(VERSION 3.20)
project(InfiniOpsNvidiaSiluAndMulConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(INFINIOPS_VALIDATION_SUITE "${InfiniOps_SUITE_DIR}/silu_and_mul.json" CACHE FILEPATH
  "Shared cases used by all SDKs in this comparison")
set(_suite "${INFINIOPS_VALIDATION_SUITE}")
if(NOT EXISTS "${_suite}" OR IS_DIRECTORY "${_suite}")
  message(FATAL_ERROR "Missing shared packed SiLU suite: ${_suite}")
endif()
set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
set(_generate "${CMAKE_CURRENT_SOURCE_DIR}/../packed_silu_common/generate_cases.py")
add_custom_command(OUTPUT "${_cases}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_suite}" "${_cases}"
  DEPENDS "${_generate}" "${_suite}" "${_tools}/generate_suites.py"
  VERBATIM)
add_executable(nvidia_silu_and_mul main.cc "${_cases}")
target_include_directories(nvidia_silu_and_mul PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(nvidia_silu_and_mul PRIVATE InfiniOps::infiniops CUDA::cudart)
