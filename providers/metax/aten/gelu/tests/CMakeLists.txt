cmake_minimum_required(VERSION 3.20)
project(MetaXATenGeluTests LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern ProviderSDK)
if(InfiniOps_ENABLE_LEGACY OR NOT InfiniRT_WITH_METAX)
  message(FATAL_ERROR "Use the next-only MetaX SDK")
endif()

add_executable(check_gelu main.cc)
target_link_libraries(check_gelu PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
option(GELU_ATTACH "Attach to an installed MACA SDK as a local provider" OFF)
if(GELU_ATTACH)
  infiniops_attach_provider(TARGET check_gelu ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
  target_compile_definitions(check_gelu PRIVATE GELU_ATTACH)
endif()
enable_testing()
add_test(NAME metax_aten_gelu COMMAND check_gelu)

if(NOT GELU_ATTACH)
  include("${InfiniOps_TESTING_MODULE}")
  infiniops_add_cuda_style_test_runner(ID metax DEVICE metax RUNTIME_TARGET InfiniRT::BackendRuntime)
  target_include_directories(infiniops_test_metax PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../layer_norm_training/compat")
  target_compile_definitions(infiniops_test_metax PRIVATE
    cudaGetDevice=mcGetDevice cudaSetDevice=mcSetDevice
    cudaFree=mcFree cudaMalloc=mcMalloc cudaStreamCreateWithFlags=mcStreamCreateWithFlags
    cudaStreamNonBlocking=mcStreamNonBlocking cudaStreamDestroy=mcStreamDestroy
    cudaMemcpyDeviceToHost=mcMemcpyDeviceToHost cudaMemcpyHostToDevice=mcMemcpyHostToDevice)
  infiniops_add_test_runner(shared_gelu RUNNERS metax
    CONTRACTS "${InfiniOps_CONTRACT_DIR}/gelu.contract.json"
    SUITES "${InfiniOps_SUITE_DIR}/gelu.json")
  add_test(NAME metax_aten_gelu_shared COMMAND shared_gelu --device metax --device-index 0
    --require-explicit-stream --provider metax.aten.gelu)
  set_tests_properties(metax_aten_gelu metax_aten_gelu_shared PROPERTIES RUN_SERIAL TRUE)
endif()
