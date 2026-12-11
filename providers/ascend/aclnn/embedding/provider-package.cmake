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
infiniops_add_provider_package(NAME ascend_aclnn_embedding ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS indexing/embedding
  LANGUAGES CXX SOURCES embedding.cc
  INCLUDE_DIRS "${_embedding_native}" "${_embedding_toolkit}/include"
    "${_embedding_toolkit}/include/aclnn" "${_embedding_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_embedding_libraries})
