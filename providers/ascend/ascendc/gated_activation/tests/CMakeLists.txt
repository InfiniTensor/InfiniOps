cmake_minimum_required(VERSION 3.18)
project(AscendGateAclnnTest LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
add_executable(check_gate check.cc)
target_include_directories(check_gate PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../../../../tests/devices/ascend_common")
target_link_libraries(check_gate PRIVATE InfiniOps::infiniops ${CMAKE_DL_LIBS}
  "${CANN}/lib64/libopapi.so" "${CANN}/lib64/libnnopbase.so" "${CANN}/lib64/libascendcl.so")
target_link_options(check_gate PRIVATE -Wl,--export-dynamic)
target_compile_options(check_gate PRIVATE -ffp-contract=off)

include("${InfiniOps_TESTING_MODULE}")
add_library(gate_acl INTERFACE)
target_link_libraries(gate_acl INTERFACE "${CANN}/lib64/libascendcl.so")
infiniops_add_native_test_runner(ID ascend DEVICE ascend RUNTIME_TARGET gate_acl)
infiniops_add_test_runner(gate_suite RUNNERS ascend
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/gated_activation.contract.json"
            "${InfiniOps_CONTRACT_DIR}/gated_activation_backward.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/gated_activation.json"
         "${InfiniOps_SUITE_DIR}/gated_activation_backward.json")
