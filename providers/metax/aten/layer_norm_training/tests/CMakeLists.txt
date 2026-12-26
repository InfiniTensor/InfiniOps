cmake_minimum_required(VERSION 3.20)
project(MetaXATenLayerNormTests LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern ProviderSDK)
if(InfiniOps_ENABLE_LEGACY OR NOT InfiniRT_WITH_METAX)
  message(FATAL_ERROR "Use the next-only MetaX SDK")
endif()
add_executable(check_ln main.cc)
target_link_libraries(check_ln PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)

include("${InfiniOps_TESTING_MODULE}")
infiniops_add_cuda_style_test_runner(ID metax DEVICE metax RUNTIME_TARGET InfiniRT::BackendRuntime)
target_include_directories(infiniops_test_metax PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../compat")
target_compile_definitions(infiniops_test_metax PRIVATE
  cudaGetDevice=mcGetDevice cudaSetDevice=mcSetDevice
  cudaFree=mcFree cudaMalloc=mcMalloc cudaStreamCreateWithFlags=mcStreamCreateWithFlags
  cudaStreamNonBlocking=mcStreamNonBlocking cudaStreamDestroy=mcStreamDestroy
  cudaMemcpyDeviceToHost=mcMemcpyDeviceToHost cudaMemcpyHostToDevice=mcMemcpyHostToDevice)
infiniops_add_test_runner(shared_ln RUNNERS metax
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/layer_norm_training.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/layer_norm_training.json")
enable_testing()
add_test(NAME metax_aten_direct COMMAND check_ln)
add_test(NAME metax_aten_shared COMMAND shared_ln --device metax --device-index 0
  --require-explicit-stream --provider metax.aten.layer_norm_training)
add_test(NAME metax_aten_coexist COMMAND shared_ln --device metax --device-index 0
  --require-explicit-stream)
set_tests_properties(metax_aten_direct metax_aten_shared metax_aten_coexist PROPERTIES RUN_SERIAL TRUE)
