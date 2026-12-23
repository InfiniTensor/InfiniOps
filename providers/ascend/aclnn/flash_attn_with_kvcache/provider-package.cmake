include_guard(GLOBAL)

if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend cached attention requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_CACHED_ATTN_PINNED_OPS)
  set(INFINIOPS_ASCEND_CACHED_ATTN_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_CACHED_ATTN_CANN)
  set(INFINIOPS_ASCEND_CACHED_ATTN_CANN "" CACHE PATH "CANN toolkit used by Ascend cached attention")
endif()
set(_cached_attention_toolkit "${INFINIOPS_ASCEND_CACHED_ATTN_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_CACHED_ATTN_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_CACHED_ATTN_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend cached attention requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_cached_attention_toolkit}" OR
   NOT EXISTS "${_cached_attention_toolkit}/include/aclnnop/aclnn_incre_flash_attention_v4.h")
  message(FATAL_ERROR "Ascend cached attention requires the CANN IncreFlashAttentionV4 header")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_cached_attention_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_CACHED_ATTN_PINNED_OPS}/src" "${_cached_attention_native}")
infiniops_ascend_aclnn_libraries(_cached_attention_libraries "${_cached_attention_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_flash_attn_with_kvcache ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/attention_with_kv_cache
  LANGUAGES CXX SOURCES flash_attn_with_kvcache.cc
  INCLUDE_DIRS "${_cached_attention_native}" "${_cached_attention_toolkit}/include"
    "${_cached_attention_toolkit}/include/aclnn" "${_cached_attention_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_cached_attention_libraries})
infiniops_ascend_decode_replay(ascend_aclnn_flash_attn_with_kvcache "${_cached_attention_toolkit}")

option(INFINIOPS_ASCEND_DYNAMIC_DECODE "Enable experimental controlled 910B2C decode recording" OFF)
if(INFINIOPS_ASCEND_DYNAMIC_DECODE)
  if(NOT INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY OR NOT INFINIOPS_ASCEND_KV_CANN91_PREVIEW
      OR NOT INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW OR INFINIOPS_ENABLE_LEGACY)
    message(FATAL_ERROR "Controlled recording requires the CANN 9.1 typed decode product")
  endif()
  if(NOT "${INFINIOPS_ASCEND_DECODE_SCRATCH_MIB}" MATCHES "^[1-9][0-9]*$" OR
     INFINIOPS_ASCEND_DECODE_SCRATCH_MIB GREATER 4096)
    message(FATAL_ERROR "Set the qualified attention workspace reservation in MiB")
  endif()
  target_compile_definitions(infiniops_package_ascend_aclnn_flash_attn_with_kvcache PRIVATE
    INFINIOPS_ASCEND_DYNAMIC_DECODE=1
    INFINIOPS_ASCEND_DECODE_SCRATCH_MIB=${INFINIOPS_ASCEND_DECODE_SCRATCH_MIB})
  file(REAL_PATH "${CMAKE_CURRENT_LIST_DIR}/../common/first_query_guard.h" _guard)
  file(REAL_PATH "${CMAKE_CURRENT_LIST_DIR}/../../common" _ctx)
  set_property(TARGET infiniops_package_ascend_aclnn_flash_attn_with_kvcache APPEND PROPERTY
    INFINIOPS_PROVIDER_SOURCES "${CMAKE_CURRENT_LIST_DIR}/submission.h" "${_guard}"
    "${_ctx}/stream_binding.h" "${_ctx}/stream_context.h")
endif()
