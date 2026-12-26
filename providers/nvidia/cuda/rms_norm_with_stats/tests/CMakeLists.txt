cmake_minimum_required(VERSION 3.20)
project(TrainingRmsTest LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
add_library(training_test SHARED bridge.cc)
target_link_libraries(training_test PRIVATE InfiniOps::infiniops CUDA::cudart)
include("${InfiniOps_TESTING_MODULE}")
infiniops_add_cuda_style_test_runner(ID nvidia DEVICE nvidia RUNTIME_TARGET CUDA::cudart)
infiniops_add_test_runner(shared_training RUNNERS nvidia
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/rms_norm_with_stats.contract.json"
            "${InfiniOps_CONTRACT_DIR}/rms_norm_backward.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/rms_norm_with_stats.json"
         "${InfiniOps_SUITE_DIR}/rms_norm_backward.json")
