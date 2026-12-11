cmake_minimum_required(VERSION 3.20)
project(InfiniOpsNvidiaArgmaxConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(INFINIOPS_VALIDATION_SUITE "${InfiniOps_SUITE_DIR}/argmax.json" CACHE FILEPATH
  "Shared cases used by all SDKs in this comparison")
if(NOT EXISTS "${INFINIOPS_VALIDATION_SUITE}" OR IS_DIRECTORY "${INFINIOPS_VALIDATION_SUITE}")
  message(FATAL_ERROR "Missing shared Argmax suite: ${INFINIOPS_VALIDATION_SUITE}")
endif()
set(_contract "${InfiniOps_CONTRACT_DIR}/argmax.contract.json")
set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
set(_generate "${CMAKE_CURRENT_SOURCE_DIR}/../generate_cuda_component_cases.py")
add_custom_command(OUTPUT "${_cases}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_contract}"
    "${INFINIOPS_VALIDATION_SUITE}" "${_cases}" "testing::run_nvidia_index_reduction_case"
  DEPENDS "${_generate}" "${_contract}" "${INFINIOPS_VALIDATION_SUITE}"
    "${_tools}/generate_suites.py" "${_tools}/generate_contracts.py"
  VERBATIM)
add_executable(nvidia_argmax main.cc "${_cases}")
target_include_directories(nvidia_argmax PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(nvidia_argmax PRIVATE InfiniOps::infiniops CUDA::cudart)
enable_testing()
add_test(NAME nvidia_argmax_installed_sdk COMMAND nvidia_argmax)
