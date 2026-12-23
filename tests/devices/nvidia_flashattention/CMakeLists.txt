cmake_minimum_required(VERSION 3.20)
project(InfiniOpsNvidiaFlashAttentionConformance LANGUAGES CXX)
include(../NvidiaUnaryConsumer.cmake)
enable_testing()

set(INFINIOPS_VALIDATION_SUITE_DIR "${InfiniOps_SUITE_DIR}" CACHE PATH
  "Directory containing the same FlashAttention semantics cases for all SDKs")
set(_generated)
foreach(_operator attention_with_kv_cache flash_attn_varlen_func)
  set(_output "${CMAKE_CURRENT_BINARY_DIR}/${_operator}.inc")
  infiniops_generate_nvidia_component_cases("${_operator}" testing::run_nvidia_tensor_cases
    "${INFINIOPS_VALIDATION_SUITE_DIR}/${_operator}.json" "${_output}")
  list(APPEND _generated "${_output}")
endforeach()
add_executable(nvidia_flashattention main.cc ${_generated})
target_include_directories(nvidia_flashattention PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(nvidia_flashattention PRIVATE InfiniOps::infiniops CUDA::cudart)
add_test(NAME nvidia_flashattention_installed_sdk COMMAND nvidia_flashattention)
