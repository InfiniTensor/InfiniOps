cmake_minimum_required(VERSION 3.20)
project(InfiniOpsNvidiaPerTensorI8Conformance LANGUAGES CXX)
include(../NvidiaUnaryConsumer.cmake)

set(_cases)
foreach(_conversion per_tensor_quant_i8 per_tensor_dequant_i8)
  set(_suite_cases "${CMAKE_CURRENT_BINARY_DIR}/${_conversion}_cases.inc")
  infiniops_generate_nvidia_component_cases("${_conversion}" testing::run_nvidia_tensor_cases
    "${InfiniOps_SUITE_DIR}/${_conversion}.json" "${_suite_cases}")
  list(APPEND _cases "${_suite_cases}")
endforeach()

add_executable(nvidia_per_tensor_i8 main.cc ${_cases})
target_include_directories(nvidia_per_tensor_i8 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(nvidia_per_tensor_i8 PRIVATE InfiniOps::infiniops CUDA::cudart)
enable_testing()
add_test(NAME nvidia_per_tensor_i8_installed_sdk COMMAND nvidia_per_tensor_i8)
