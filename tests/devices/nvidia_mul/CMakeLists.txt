cmake_minimum_required(VERSION 3.20)
project(InfiniOpsNvidiaMulConformance LANGUAGES CXX)
include(../NvidiaUnaryConsumer.cmake)
enable_testing()
infiniops_add_nvidia_component_consumer(mul testing::run_nvidia_binary_case main.cc)
set(_scalar_cases "${CMAKE_CURRENT_BINARY_DIR}/scalar_cases.inc")
infiniops_generate_nvidia_component_cases(mul_scalar testing::run_nvidia_unary_case
  "${InfiniOps_SUITE_DIR}/mul_scalar.json" "${_scalar_cases}")
target_sources(nvidia_mul PRIVATE "${_scalar_cases}")
