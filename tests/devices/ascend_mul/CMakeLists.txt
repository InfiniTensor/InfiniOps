cmake_minimum_required(VERSION 3.20)
project(AscendMulConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(ascend_mul main.cc)
target_link_libraries(ascend_mul PRIVATE InfiniOps::infiniops)
get_filename_component(_ops_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include("${_ops_root}/testing/InfiniOpsTesting.cmake")
infiniops_add_native_test_runner(ID ascend DEVICE ascend RUNTIME_TARGET InfiniRT::BackendRuntime)
infiniops_add_test_runner(ascend_mul_suite RUNNERS ascend
  CONTRACTS "${_ops_root}/contracts/arithmetic/mul.json"
  SUITES "${_ops_root}/suites/arithmetic/mul.json")
