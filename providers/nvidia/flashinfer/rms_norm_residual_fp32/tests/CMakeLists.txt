cmake_minimum_required(VERSION 3.20)
project(FlashResidualConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit 12.3 REQUIRED)
add_executable(check_residual check.cc)
target_link_libraries(check_residual PRIVATE InfiniOps::infiniops CUDA::cudart CUDA::cuda_driver)
include("${InfiniOps_TESTING_MODULE}")
infiniops_add_cuda_style_test_runner(ID nvidia DEVICE nvidia RUNTIME_TARGET CUDA::cudart)
infiniops_add_test_runner(shared_residual RUNNERS nvidia
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/rms_norm_residual_fp32.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/rms_norm_residual_fp32.json")
