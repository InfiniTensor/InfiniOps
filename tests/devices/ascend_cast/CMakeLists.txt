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
  SUITES "${_root}/suites/conversion/cast.json" "${CMAKE_CURRENT_LIST_DIR}/rows.json")
add_executable(ascend_cast_rows rows.cc)
target_link_libraries(ascend_cast_rows PRIVATE InfiniOps::infiniops)

set(INFINIOPS_ASCEND_TEST_CANN "" CACHE PATH "CANN toolkit for native context checks")
if(INFINIOPS_ASCEND_TEST_CANN)
  add_executable(ascend_cast_context context.cc)
  target_include_directories(ascend_cast_context PRIVATE "${INFINIOPS_ASCEND_TEST_CANN}/include")
  target_link_libraries(ascend_cast_context PRIVATE InfiniOps::infiniops
    "${INFINIOPS_ASCEND_TEST_CANN}/lib64/libascendcl.so")
endif()
