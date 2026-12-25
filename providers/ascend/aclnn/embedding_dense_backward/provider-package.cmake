if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend EmbeddingBackward requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_EMBEDDING_BACKWARD_PINNED_OPS)
  set(INFINIOPS_ASCEND_EMBEDDING_BACKWARD_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_EMBEDDING_BACKWARD_CANN)
  set(INFINIOPS_ASCEND_EMBEDDING_BACKWARD_CANN "" CACHE PATH "CANN toolkit used by Ascend EmbeddingBackward")
endif()

set(_embedding_dense_backward_toolkit "${INFINIOPS_ASCEND_EMBEDDING_BACKWARD_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_EMBEDDING_BACKWARD_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_EMBEDDING_BACKWARD_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend EmbeddingBackward requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_embedding_dense_backward_toolkit}" OR
   NOT EXISTS "${_embedding_dense_backward_toolkit}/include/aclnnop/aclnn_clamp.h" OR
   NOT EXISTS "${_embedding_dense_backward_toolkit}/include/aclnnop/aclnn_ne_tensor.h" OR
   NOT EXISTS "${_embedding_dense_backward_toolkit}/include/aclnnop/aclnn_masked_fill_scalar.h" OR
   NOT EXISTS "${_embedding_dense_backward_toolkit}/include/aclnnop/aclnn_embedding_dense_backward.h")
  message(FATAL_ERROR "Ascend EmbeddingBackward requires the CANN EmbeddingBackward header")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_embedding_dense_backward_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_EMBEDDING_BACKWARD_PINNED_OPS}/src" "${_embedding_dense_backward_native}")
infiniops_ascend_aclnn_libraries(_embedding_dense_backward_libraries "${_embedding_dense_backward_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_embedding_dense_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS indexing/embedding_dense_backward
  LANGUAGES CXX SOURCES embedding_dense_backward.cc
  INCLUDE_DIRS "${_embedding_dense_backward_native}" "${_embedding_dense_backward_toolkit}/include"
    "${_embedding_dense_backward_toolkit}/include/aclnn" "${_embedding_dense_backward_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_embedding_dense_backward_libraries})
