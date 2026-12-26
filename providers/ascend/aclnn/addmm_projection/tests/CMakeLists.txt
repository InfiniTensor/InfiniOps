cmake_minimum_required(VERSION 3.18)
project(AscendProjectionConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
include("${InfiniOps_TESTING_MODULE}")
add_library(projection_acl INTERFACE)
target_include_directories(projection_acl INTERFACE "${INFINIOPS_ASCEND_PROJECTION_INCLUDE}")
target_link_libraries(projection_acl INTERFACE "${INFINIOPS_ASCEND_PROJECTION_CANN}/lib64/libascendcl.so")
infiniops_add_native_test_runner(ID ascend DEVICE ascend RUNTIME_TARGET projection_acl)
infiniops_add_test_runner(projection_suite RUNNERS ascend
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/addmm.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/addmm.json")

add_executable(projection_check check.cc)
target_link_libraries(projection_check PRIVATE InfiniOps::infiniops projection_acl ${CMAKE_DL_LIBS})
target_include_directories(projection_check PRIVATE "${INFINIOPS_ASCEND_PROJECTION_INCLUDE}/aclnn"
  "${INFINIOPS_ASCEND_PROJECTION_INCLUDE}/aclnnop")
set_target_properties(projection_check PROPERTIES ENABLE_EXPORTS ON)
