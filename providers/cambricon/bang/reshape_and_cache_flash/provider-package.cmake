include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
if(NOT DEFINED INFINIOPS_CAMBRICON_KV_PINNED_OPS)
  set(INFINIOPS_CAMBRICON_KV_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for BANG KV cache write")
endif()
set(_cache_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-kv-write")
infiniops_stage_cambricon_bang_input("${INFINIOPS_CAMBRICON_KV_PINNED_OPS}" "${_cache_dir}"
  native/cambricon/ops/reshape_and_cache_flash/kernel.mlu
  ebea32b4aae0538326167022ad213c38799e4acc0c638adca6535e2311977a06)
infiniops_stage_cambricon_bang_input("${INFINIOPS_CAMBRICON_KV_PINNED_OPS}" "${_cache_dir}"
  native/cambricon/data_type_.h
  03f66e3dc0e5458943009d5f4da0f0132e98e84de3eb1a2c84425ac57ff2d32a)
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_kv_write_kernel reshape_and_cache_flash
  "${CMAKE_CURRENT_LIST_DIR}" "${_cache_dir}")
infiniops_add_provider_package(NAME cambricon_bang_cache ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS device_include.h launch.h ../common/PinnedKernel.cmake
  REQUIRES_CONTRACTS attention/reshape_and_cache_flash
  SOURCES cache.cc LANGUAGES CXX
  LINK_LIBRARIES infiniops_cambricon_kv_write_kernel InfiniRT::BackendRuntime)
