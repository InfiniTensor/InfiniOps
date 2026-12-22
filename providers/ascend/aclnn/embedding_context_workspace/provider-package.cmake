if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend context-workspace Embedding requires an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_EMBEDDING_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
set(INFINIOPS_ASCEND_EMBEDDING_CANN "" CACHE PATH "CANN toolkit used by Ascend Embedding")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_EMBEDDING_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_EMBEDDING_PINNED_OPS}/src" OR
   NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_EMBEDDING_CANN}" OR
   NOT EXISTS "${INFINIOPS_ASCEND_EMBEDDING_CANN}/include/aclnnop/aclnn_embedding.h")
  message(FATAL_ERROR "Ascend context-workspace Embedding requires the fixed helpers and CANN headers")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_embedding_context_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_EMBEDDING_PINNED_OPS}/src" "${_embedding_context_native}")
infiniops_ascend_aclnn_libraries(_embedding_context_libraries "${INFINIOPS_ASCEND_EMBEDDING_CANN}")
infiniops_add_provider_package(NAME ascend_aclnn_embedding_context_workspace ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS indexing/embedding LANGUAGES CXX SOURCES embedding.cc
  INCLUDE_DIRS "${_embedding_context_native}" "${INFINIOPS_ASCEND_EMBEDDING_CANN}/include"
    "${INFINIOPS_ASCEND_EMBEDDING_CANN}/include/aclnn" "${INFINIOPS_ASCEND_EMBEDDING_CANN}/include/aclnnop"
  LINK_LIBRARIES ${_embedding_context_libraries})

option(INFINIOPS_ASCEND_CONTEXT_EMBEDDING_CAPTURE "Enable the qualified Ascend910B2C Embedding graph deployment" OFF)
if(INFINIOPS_ASCEND_CONTEXT_EMBEDDING_CAPTURE)
  include("${CMAKE_CURRENT_LIST_DIR}/../../common/ContextCapture.cmake")
  infiniops_verify_cann82_context_capture("${INFINIOPS_ASCEND_EMBEDDING_CANN}")
  target_compile_definitions(infiniops_package_ascend_aclnn_embedding_context_workspace
    PRIVATE INFINIOPS_ASCEND_CONTEXT_EMBEDDING_CAPTURE=1)
endif()

file(REAL_PATH "${CMAKE_CURRENT_LIST_DIR}/../common/first_query_guard.h" _guard)
set_property(TARGET infiniops_package_ascend_aclnn_embedding_context_workspace APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${CMAKE_CURRENT_LIST_DIR}/context_plan.h" "${_guard}")
