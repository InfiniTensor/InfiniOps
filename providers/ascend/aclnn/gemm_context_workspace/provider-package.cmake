if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend context-workspace GEMM requires an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_GEMM_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
set(INFINIOPS_ASCEND_GEMM_CANN "" CACHE PATH "CANN toolkit used by Ascend GEMM")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_GEMM_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_GEMM_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend GEMM requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_GEMM_CANN}" OR
   NOT EXISTS "${INFINIOPS_ASCEND_GEMM_CANN}/include/aclnnop/aclnn_addmm.h" OR
   NOT EXISTS "${INFINIOPS_ASCEND_GEMM_CANN}/include/aclnnop/aclnn_baddbmm.h")
  message(FATAL_ERROR "Ascend GEMM requires CANN Addmm and Baddbmm headers")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_gemm_context_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_GEMM_PINNED_OPS}/src" "${_gemm_context_native}")
infiniops_ascend_aclnn_libraries(_gemm_context_libraries "${INFINIOPS_ASCEND_GEMM_CANN}")
infiniops_add_provider_package(NAME ascend_aclnn_gemm_context_workspace ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS linear_algebra/gemm LANGUAGES CXX SOURCES gemm.cc
  INCLUDE_DIRS "${_gemm_context_native}" "${INFINIOPS_ASCEND_GEMM_CANN}/include"
    "${INFINIOPS_ASCEND_GEMM_CANN}/include/aclnn" "${INFINIOPS_ASCEND_GEMM_CANN}/include/aclnnop"
  LINK_LIBRARIES ${_gemm_context_libraries})
option(INFINIOPS_ASCEND_CONTEXT_GEMM_CAPTURE
  "Enable capture after qualifying the context-workspace GEMM deployment" OFF)
if(INFINIOPS_ASCEND_CONTEXT_GEMM_CAPTURE)
  include("${CMAKE_CURRENT_LIST_DIR}/../../common/ContextCapture.cmake")
  infiniops_verify_cann82_context_capture("${INFINIOPS_ASCEND_GEMM_CANN}")
  target_compile_definitions(infiniops_package_ascend_aclnn_gemm_context_workspace
    PRIVATE INFINIOPS_ASCEND_CONTEXT_GEMM_CAPTURE=1)
endif()
