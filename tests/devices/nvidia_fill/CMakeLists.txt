cmake_minimum_required(VERSION 3.20)
project(InfiniOpsNvidiaFillConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(INFINIOPS_VALIDATION_FILL_SUITE "${InfiniOps_SUITE_DIR}/fill.json" CACHE FILEPATH
  "Shared scalar Fill cases used by all SDKs in this comparison")
set(_suite "${INFINIOPS_VALIDATION_FILL_SUITE}")
if(NOT EXISTS "${_suite}" OR IS_DIRECTORY "${_suite}")
  message(FATAL_ERROR "Missing shared scalar Fill suite: ${_suite}")
endif()
set(_contract "${InfiniOps_CONTRACT_DIR}/fill.contract.json")
set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
set(_generate "${CMAKE_CURRENT_SOURCE_DIR}/../generate_cuda_component_cases.py")
add_custom_command(OUTPUT "${_cases}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_contract}" "${_suite}" "${_cases}"
    "testing::run_nvidia_tensor_cases"
  DEPENDS "${_generate}" "${_contract}" "${_suite}" "${_tools}/generate_suites.py" "${_tools}/generate_contracts.py"
  VERBATIM)
add_executable(nvidia_fill main.cc "${_cases}")
target_include_directories(nvidia_fill PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(nvidia_fill PRIVATE InfiniOps::infiniops CUDA::cudart)
enable_testing()
add_test(NAME nvidia_fill_installed_sdk COMMAND nvidia_fill)
