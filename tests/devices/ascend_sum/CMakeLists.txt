cmake_minimum_required(VERSION 3.20)
project(AscendSumConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(ascend_sum main.cc)
target_link_libraries(ascend_sum PRIVATE InfiniOps::infiniops)
get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include("${root}/testing/InfiniOpsTesting.cmake")
infiniops_add_native_test_runner(ID ascend DEVICE ascend RUNTIME_TARGET InfiniRT::BackendRuntime)
infiniops_add_test_runner(ascend_sum_suite RUNNERS ascend
  CONTRACTS "${root}/contracts/reduction/sum.json"
  SUITES "${root}/suites/reduction/sum.json")
add_executable(ascend_gradient_sum gradient.cc)
target_link_libraries(ascend_gradient_sum PRIVATE InfiniOps::infiniops)
