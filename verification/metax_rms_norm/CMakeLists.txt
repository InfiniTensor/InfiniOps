cmake_minimum_required(VERSION 3.20)
project(MetaxRmsNormConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

set(_contract "${InfiniOps_CONTRACT_DIR}/rms_norm.contract.json")
set(_suite "${InfiniOps_SUITE_DIR}/rms_norm.json")
set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
set(_generate "${CMAKE_CURRENT_LIST_DIR}/../generate_cuda_component_cases.py")
get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
add_custom_command(OUTPUT "${_cases}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_contract}" "${_suite}"
    "${_cases}" testing::run_metax_rms_norm_case --fixture-calls
  DEPENDS "${_generate}" "${_tools}/generate_suites.py" "${_contract}" "${_suite}"
  VERBATIM)

if(InfiniOps_ENABLE_LM_COMPAT)
  add_library(metax_rms_norm SHARED main.cc "${_cases}")
  target_compile_definitions(metax_rms_norm PRIVATE INFINIOPS_METAX_RMS_PYTHON_HOST)
else()
  add_executable(metax_rms_norm main.cc "${_cases}")
endif()
target_include_directories(metax_rms_norm PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(metax_rms_norm PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
