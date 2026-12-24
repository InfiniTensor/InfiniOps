# Validate the contract on a CPU-only host even when the accelerator SDKs
# are absent. Keep generated test declarations outside the product catalog.
set(_paged_headers)
set(_paged_specs paged_causal_prefill paged_causal_decode write_paged_kv)
if(EXISTS "${PROJECT_SOURCE_DIR}/contracts/attention/attention_with_kv_cache.json")
  list(APPEND _paged_specs attention_with_kv_cache)
endif()
foreach(_name IN LISTS _paged_specs)
  set(_spec "${PROJECT_SOURCE_DIR}/contracts/attention/${_name}.json")
  if(NOT EXISTS "${_spec}")
    return()
  endif()
  set(_header "${CMAKE_CURRENT_BINARY_DIR}/test-paged/${_name}.h")
  add_custom_command(OUTPUT "${_header}"
    COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tools/generate_contracts.py"
      --contract "${_spec}" --output "${CMAKE_CURRENT_BINARY_DIR}/test-paged"
    DEPENDS "${_spec}" tools/generate_contracts.py tools/device_catalog.py tools/device_catalog.json VERBATIM)
  list(APPEND _paged_headers "${_header}")
endforeach()
add_executable(infiniops_paged_contracts tests/test_paged_attention.cc ${_paged_headers})
if("attention_with_kv_cache" IN_LIST _paged_specs)
  target_compile_definitions(infiniops_paged_contracts PRIVATE TEST_KV_CACHE)
endif()
target_include_directories(infiniops_paged_contracts PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(infiniops_paged_contracts PRIVATE InfiniOps::infiniops)
add_test(NAME paged_attention_contracts COMMAND infiniops_paged_contracts)
