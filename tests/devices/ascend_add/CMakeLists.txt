cmake_minimum_required(VERSION 3.18)
project(AscendAddConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(ascend_add main.cc)
target_link_libraries(ascend_add PRIVATE InfiniOps::infiniops)
include("${CMAKE_CURRENT_LIST_DIR}/../add_common/Suites.cmake")
infiniops_attach_add_cases(ascend_add)

set(INFINIOPS_ASCEND_TEST_CANN "" CACHE PATH "CANN toolkit for native context checks")
if(INFINIOPS_ASCEND_TEST_CANN)
  add_executable(ascend_add_context context_owner.cc)
  target_include_directories(ascend_add_context PRIVATE "${INFINIOPS_ASCEND_TEST_CANN}/include")
  target_link_libraries(ascend_add_context PRIVATE InfiniOps::infiniops
    "${INFINIOPS_ASCEND_TEST_CANN}/lib64/libascendcl.so")
endif()

option(INFINIOPS_TEST_ASCEND_RESIDUAL_ADD "Compare ACLNN with the AscendC residual Add variant" OFF)
if(INFINIOPS_TEST_ASCEND_RESIDUAL_ADD)
  add_executable(ascend_add_residual residual.cc)
  target_link_libraries(ascend_add_residual PRIVATE InfiniOps::infiniops)
  get_filename_component(_ops_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
  include("${_ops_root}/testing/InfiniOpsTesting.cmake")
  infiniops_add_native_test_runner(ID ascend DEVICE ascend RUNTIME_TARGET InfiniRT::BackendRuntime)
  infiniops_add_test_runner(ascend_add_suite RUNNERS ascend
    CONTRACTS "${_ops_root}/contracts/arithmetic/add.json"
    SUITES "${_ops_root}/suites/arithmetic/add.json")
endif()
