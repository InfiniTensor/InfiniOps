cmake_minimum_required(VERSION 3.18)
project(InstalledComposedNorm LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../provider-package.cmake")
add_executable(composed_norm main.cc)
infiniops_assemble_provider_packages(TARGET composed_norm
  PACKAGES infiniops_package_external_composed_norm)
set(_suite "${InfiniOps_SUITE_DIR}/fused_add_rms_norm.json")
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/cases.h"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_cases.py"
    "${_suite}" "${CMAKE_CURRENT_BINARY_DIR}/cases.h"
  DEPENDS "${_suite}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_cases.py"
  VERBATIM)
target_sources(composed_norm PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/cases.h")
target_include_directories(composed_norm PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
enable_testing()
add_test(NAME composed_norm COMMAND composed_norm)
