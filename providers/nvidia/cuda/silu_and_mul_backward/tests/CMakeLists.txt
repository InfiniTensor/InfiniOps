cmake_minimum_required(VERSION 3.20)
project(NvidiaPackedSiluGrad LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
include("${InfiniOps_TESTING_MODULE}")
infiniops_add_cuda_style_test_runner(ID nvidia DEVICE nvidia RUNTIME_TARGET CUDA::cudart)
infiniops_add_test_runner(packed_suite RUNNERS nvidia
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/silu_and_mul_backward.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/silu_and_mul_backward.json"
  HOST_BOOTSTRAP "${PACKED_TEST_BOOTSTRAP}")
add_executable(packed_check check.cc)
target_include_directories(packed_check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../tests/devices")
target_link_libraries(packed_check PRIVATE InfiniOps::infiniops CUDA::cudart)
