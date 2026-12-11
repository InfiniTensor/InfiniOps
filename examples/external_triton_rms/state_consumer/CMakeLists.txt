cmake_minimum_required(VERSION 3.18)
project(InstalledTritonStateConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
if(NOT InfiniOps_ENABLE_NVIDIA OR NOT InfiniOps_ENABLE_LM_COMPAT)
  message(FATAL_ERROR "The installed SDK requires NVIDIA and the LM contracts")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../provider-package.cmake")
get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
set(_contract "${InfiniOps_CONTRACT_DIR}/recurrent_gated_delta_rule.contract.json")
set(_suite "${InfiniOps_SUITE_DIR}/recurrent_gated_delta_rule.json")
set(_generator "${CMAKE_CURRENT_SOURCE_DIR}/generate_cases.py")
set(_fixtures "${CMAKE_CURRENT_BINARY_DIR}/recurrent_cases.h")
add_custom_command(OUTPUT "${_fixtures}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_generator}"
    "${_tools}" "${_contract}" "${_suite}" "${_fixtures}"
  DEPENDS "${_generator}" "${_contract}" "${_suite}"
    "${_tools}/generate_suites.py" "${_tools}/generate_contracts.py"
  VERBATIM)
add_executable(external_triton_state_consumer main.cc "${_fixtures}")
target_include_directories(external_triton_state_consumer PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(external_triton_state_consumer PRIVATE CUDA::cudart)
infiniops_assemble_provider_packages(TARGET external_triton_state_consumer
  PACKAGES infiniops_package_external_triton_rms)
