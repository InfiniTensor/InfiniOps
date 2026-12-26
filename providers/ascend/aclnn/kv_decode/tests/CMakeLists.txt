cmake_minimum_required(VERSION 3.18)
project(AscendKVConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
include("${InfiniOps_TESTING_MODULE}")
add_library(kv_acl INTERFACE)
set(inc "${INFINIOPS_ASCEND_KV_DECODE_INCLUDE}")
target_include_directories(kv_acl INTERFACE "${inc}" "${inc}/aclnn" "${inc}/aclnnop")
target_link_libraries(kv_acl INTERFACE "${INFINIOPS_ASCEND_KV_DECODE_CANN}/lib64/libascendcl.so")
infiniops_add_native_test_runner(ID ascend DEVICE ascend RUNTIME_TARGET kv_acl)
infiniops_add_test_runner(kv_suite RUNNERS ascend
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/attention_with_kv_cache.contract.json"
            "${InfiniOps_CONTRACT_DIR}/attention_paged_decode_cpu_control.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/attention_with_kv_cache.json"
         "${InfiniOps_SUITE_DIR}/attention_paged_decode_cpu_control.json")
add_executable(kv_check check.cc)
target_link_libraries(kv_check PRIVATE InfiniOps::infiniops kv_acl ${CMAKE_DL_LIBS})
set_target_properties(kv_check PROPERTIES ENABLE_EXPORTS ON)
if(EXISTS "${InfiniOps_CONTRACT_DIR}/paged_causal_decode.contract.json")
  target_compile_definitions(kv_check PRIVATE KV_COMPARE_HEADS)
  set(lib "${INFINIOPS_ASCEND_KV_DECODE_CANN}/lib64")
  target_link_libraries(kv_check PRIVATE "${lib}/libopapi.so" "${lib}/libnnopbase.so")
endif()
