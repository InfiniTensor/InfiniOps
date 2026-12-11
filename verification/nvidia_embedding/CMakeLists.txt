cmake_minimum_required(VERSION 3.20)
project(InfiniOpsNvidiaEmbeddingConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_suite "${InfiniOps_SUITE_DIR}/embedding.json")
set(_contract "${InfiniOps_CONTRACT_DIR}/embedding.contract.json")
set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
set(_generate "${CMAKE_CURRENT_SOURCE_DIR}/../generate_cuda_component_cases.py")
add_custom_command(OUTPUT "${_cases}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_contract}" "${_suite}" "${_cases}"
    "testing::run_nvidia_embedding_case"
  DEPENDS "${_generate}" "${_contract}" "${_suite}" "${_tools}/generate_suites.py" "${_tools}/generate_contracts.py"
  VERBATIM)
add_executable(nvidia_embedding main.cc "${_cases}")
target_include_directories(nvidia_embedding PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(nvidia_embedding PRIVATE InfiniOps::infiniops CUDA::cudart)
enable_testing()
add_test(NAME nvidia_embedding_installed_sdk COMMAND nvidia_embedding)
