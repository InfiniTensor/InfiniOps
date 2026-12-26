cmake_minimum_required(VERSION 3.20)
project(FlashInferRmsConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit 12.3 REQUIRED)

add_executable(check_flash_rms check.cc)
target_include_directories(check_flash_rms PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../tests")
target_compile_definitions(check_flash_rms PRIVATE INFINIOPS_TEST_CUDA=1)
target_link_libraries(check_flash_rms PRIVATE InfiniOps::infiniops CUDA::cudart)

include("${InfiniOps_TESTING_MODULE}")
infiniops_add_cuda_style_test_runner(ID nvidia DEVICE nvidia RUNTIME_TARGET CUDA::cudart)
infiniops_add_test_runner(shared_rms RUNNERS nvidia
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/rms_norm.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/rms_norm.json")
