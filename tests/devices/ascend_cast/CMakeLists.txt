cmake_minimum_required(VERSION 3.18)
project(AscendCastConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(ascend_cast mixed.cc)
target_link_libraries(ascend_cast PRIVATE InfiniOps::infiniops)
get_filename_component(_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include("${_root}/testing/InfiniOpsTesting.cmake")
infiniops_add_native_test_runner(ID ascend DEVICE ascend RUNTIME_TARGET InfiniRT::BackendRuntime)
infiniops_add_test_runner(ascend_cast_suite RUNNERS ascend
  CONTRACTS "${_root}/contracts/conversion/cast.json"
  SUITES "${_root}/suites/conversion/cast.json")
