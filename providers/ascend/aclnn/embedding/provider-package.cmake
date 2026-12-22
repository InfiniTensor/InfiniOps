if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Embedding requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_EMBEDDING_PINNED_OPS)
  set(INFINIOPS_ASCEND_EMBEDDING_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_EMBEDDING_CANN)
  set(INFINIOPS_ASCEND_EMBEDDING_CANN "" CACHE PATH "CANN toolkit used by Ascend Embedding")
endif()

set(_embedding_toolkit "${INFINIOPS_ASCEND_EMBEDDING_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_EMBEDDING_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_EMBEDDING_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend Embedding requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_embedding_toolkit}" OR
   NOT EXISTS "${_embedding_toolkit}/include/aclnnop/aclnn_embedding.h" OR
   NOT EXISTS "${_embedding_toolkit}/include/aclnnop/aclnn_embedding_renorm.h")
  message(FATAL_ERROR "Ascend Embedding requires CANN Embedding and EmbeddingRenorm headers")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_embedding_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_EMBEDDING_PINNED_OPS}/src" "${_embedding_native}")
infiniops_ascend_aclnn_libraries(_embedding_libraries "${_embedding_toolkit}")
set(_package_root ROOT "${CMAKE_CURRENT_LIST_DIR}")
if(INFINIOPS_ASCEND_DYNAMIC_DECODE)
  infiniops_ascend_record_headers(_package_root embedding_record.h)
endif()
infiniops_add_provider_package(NAME ascend_aclnn_embedding ${_package_root}
  REQUIRES_CONTRACTS indexing/embedding
  LANGUAGES CXX SOURCES "${CMAKE_CURRENT_LIST_DIR}/embedding.cc"
  INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}" "${_embedding_native}" "${_embedding_toolkit}/include"
    "${_embedding_toolkit}/include/aclnn" "${_embedding_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_embedding_libraries})
infiniops_ascend_decode_replay(ascend_aclnn_embedding "${_embedding_toolkit}")

if(INFINIOPS_ASCEND_DYNAMIC_DECODE)
  file(REAL_PATH "${CMAKE_CURRENT_LIST_DIR}/../common" _shared)
  file(REAL_PATH "${_shared}/../../common" _stream)
  file(REAL_PATH "${CMAKE_CURRENT_LIST_DIR}/../embedding_context_workspace/context_plan.h" _plan)
  set_property(TARGET infiniops_package_ascend_aclnn_embedding APPEND PROPERTY
    INFINIOPS_PROVIDER_SOURCES "${_plan}" "${_shared}/decode_recording.h" "${_shared}/first_query_guard.h"
    "${_stream}/stream_binding.h" "${_stream}/stream_context.h")
  target_compile_definitions(infiniops_package_ascend_aclnn_embedding PRIVATE INFINIOPS_ASCEND_DYNAMIC_DECODE=1)
endif()
