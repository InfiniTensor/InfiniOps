cmake_minimum_required(VERSION 3.18)
project(AscendLayerNormBackwardTests LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
include("${InfiniOps_TESTING_MODULE}")
set(inc "${INFINIOPS_ASCEND_LN_BACKWARD_INCLUDE}")
set(lib "${INFINIOPS_ASCEND_LN_BACKWARD_CANN}/lib64")
add_library(ln_acl INTERFACE)
target_include_directories(ln_acl INTERFACE "${inc}" "${inc}/aclnn" "${inc}/aclnnop")
target_link_libraries(ln_acl INTERFACE "${lib}/libascendcl.so")
infiniops_add_native_test_runner(ID ascend DEVICE ascend RUNTIME_TARGET ln_acl)
infiniops_add_test_runner(ln_suite RUNNERS ascend
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/layer_norm_backward.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/layer_norm_backward.json")
add_executable(ln_check check.cc)
target_link_libraries(ln_check PRIVATE InfiniOps::infiniops ln_acl
  "${lib}/libopapi.so" "${lib}/libnnopbase.so" ${CMAKE_DL_LIBS})
set_target_properties(ln_check PROPERTIES ENABLE_EXPORTS ON)
