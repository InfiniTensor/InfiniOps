if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend context-workspace FusedRMS requires an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_FUSED_RMS_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
set(INFINIOPS_ASCEND_FUSED_RMS_CANN "" CACHE PATH "CANN toolkit used by Ascend FusedRMS")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_FUSED_RMS_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_FUSED_RMS_PINNED_OPS}/src" OR
   NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_FUSED_RMS_CANN}" OR
   NOT EXISTS "${INFINIOPS_ASCEND_FUSED_RMS_CANN}/include/aclnnop/aclnn_rms_norm.h")
  message(FATAL_ERROR "Ascend context-workspace FusedRMS requires fixed helpers and CANN headers")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_fused_context_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_FUSED_RMS_PINNED_OPS}/src" "${_fused_context_native}")
infiniops_ascend_aclnn_libraries(_fused_context_libraries "${INFINIOPS_ASCEND_FUSED_RMS_CANN}")
infiniops_add_provider_package(NAME ascend_aclnn_fused_add_rms_norm_context_workspace ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/fused_add_rms_norm LANGUAGES CXX SOURCES fused_add_rms_norm.cc
  INCLUDE_DIRS "${_fused_context_native}" "${INFINIOPS_ASCEND_FUSED_RMS_CANN}/include"
    "${INFINIOPS_ASCEND_FUSED_RMS_CANN}/include/aclnn" "${INFINIOPS_ASCEND_FUSED_RMS_CANN}/include/aclnnop"
  LINK_LIBRARIES ${_fused_context_libraries})

set(_fused_headers "${CMAKE_CURRENT_LIST_DIR}/context_plan.h"
                   "${CMAKE_CURRENT_LIST_DIR}/../common/first_query_guard.h")
set_property(TARGET infiniops_package_ascend_aclnn_fused_add_rms_norm_context_workspace
  APPEND PROPERTY INFINIOPS_PROVIDER_SOURCES ${_fused_headers})
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_fused_headers})

option(INFINIOPS_ASCEND_CONTEXT_FUSED_RMS_CAPTURE "Enable the qualified Ascend910B2C FusedRMS graph deployment" OFF)
if(INFINIOPS_ASCEND_CONTEXT_FUSED_RMS_CAPTURE)
  include("${CMAKE_CURRENT_LIST_DIR}/../../common/ContextCapture.cmake")
  infiniops_verify_cann82_context_capture("${INFINIOPS_ASCEND_FUSED_RMS_CANN}")
  target_compile_definitions(infiniops_package_ascend_aclnn_fused_add_rms_norm_context_workspace
    PRIVATE INFINIOPS_ASCEND_CONTEXT_FUSED_RMS_CAPTURE=1)
endif()
