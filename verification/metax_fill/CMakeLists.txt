cmake_minimum_required(VERSION 3.20)
project(MetaxFillConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

set(_contract "${InfiniOps_CONTRACT_DIR}/fill.contract.json")
set(INFINIOPS_VALIDATION_FILL_SUITE "${InfiniOps_SUITE_DIR}/fill.json" CACHE FILEPATH
  "Shared scalar Fill cases used by all SDKs in this comparison")
set(_suite "${INFINIOPS_VALIDATION_FILL_SUITE}")
set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
set(_generate "${CMAKE_CURRENT_LIST_DIR}/../generate_cuda_component_cases.py")
add_custom_command(OUTPUT "${_cases}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_contract}" "${_suite}"
    "${_cases}" "testing::run_metax_fill_case" --fixture-calls
  DEPENDS "${_generate}" "${_contract}" "${_suite}" "${_tools}/generate_suites.py"
    "${_tools}/generate_contracts.py"
  VERBATIM)

if(InfiniOps_ENABLE_LM_COMPAT)
  # The dual SDK's linked FlashAttention must load inside its Python host.
  add_library(metax_fill SHARED main.cc "${_cases}")
  target_compile_definitions(metax_fill PRIVATE INFINIOPS_METAX_FILL_PYTHON_HOST)
else()
  add_executable(metax_fill main.cc "${_cases}")
endif()
target_include_directories(metax_fill PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(metax_fill PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
