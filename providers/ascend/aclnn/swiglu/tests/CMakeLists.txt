cmake_minimum_required(VERSION 3.18)
project(AscendSwiGluConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
include("${InfiniOps_TESTING_MODULE}")
add_library(swiglu_acl INTERFACE)
target_include_directories(swiglu_acl INTERFACE "${INFINIOPS_ASCEND_SWIGLU_INCLUDE}")
target_link_libraries(swiglu_acl INTERFACE "${INFINIOPS_ASCEND_SWIGLU_CANN}/lib64/libascendcl.so")
infiniops_add_native_test_runner(ID ascend DEVICE ascend RUNTIME_TARGET swiglu_acl)
infiniops_add_test_runner(swiglu_suite RUNNERS ascend
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/silu_and_mul.contract.json"
            "${InfiniOps_CONTRACT_DIR}/silu_and_mul_backward.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/silu_and_mul.json"
         "${InfiniOps_SUITE_DIR}/silu_and_mul_backward.json")

add_executable(swiglu_check check.cc)
target_link_libraries(swiglu_check PRIVATE InfiniOps::infiniops swiglu_acl ${CMAKE_DL_LIBS})
target_include_directories(swiglu_check PRIVATE "${INFINIOPS_ASCEND_SWIGLU_INCLUDE}/aclnn"
  "${INFINIOPS_ASCEND_SWIGLU_INCLUDE}/aclnnop")
set_target_properties(swiglu_check PROPERTIES ENABLE_EXPORTS ON)
