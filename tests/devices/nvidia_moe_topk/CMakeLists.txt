cmake_minimum_required(VERSION 3.20)
project(InfiniOpsNvidiaMoeTopkConformance LANGUAGES CXX)
include(../NvidiaUnaryConsumer.cmake)

set(_cases)
foreach(_operator topk_softmax topk_sigmoid)
  set(_operator_cases "${CMAKE_CURRENT_BINARY_DIR}/${_operator}_cases.inc")
  infiniops_generate_nvidia_component_cases("${_operator}" testing::run_nvidia_tensor_cases
    "${InfiniOps_SUITE_DIR}/${_operator}.json" "${_operator_cases}")
  list(APPEND _cases "${_operator_cases}")
endforeach()

add_executable(nvidia_moe_topk main.cc ${_cases})
target_include_directories(nvidia_moe_topk PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(nvidia_moe_topk PRIVATE InfiniOps::infiniops CUDA::cudart)
enable_testing()
add_test(NAME nvidia_moe_topk_installed_sdk COMMAND nvidia_moe_topk)
