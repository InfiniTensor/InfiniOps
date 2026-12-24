if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Addmm requires an Ascend InfiniRT SDK")
endif()
# Reuse GEMM's pinned descriptor inputs and CANN bundle; no second SDK closure.
set(_addmm_toolkit "${INFINIOPS_ASCEND_GEMM_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_GEMM_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_GEMM_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend Addmm requires INFINIOPS_ASCEND_GEMM_PINNED_OPS")
endif()
if(NOT IS_ABSOLUTE "${_addmm_toolkit}" OR
   NOT EXISTS "${_addmm_toolkit}/include/aclnnop/aclnn_addmm.h" OR
   NOT EXISTS "${_addmm_toolkit}/include/aclnnop/aclnn_baddbmm.h")
  message(FATAL_ERROR "Ascend Addmm requires the GEMM CANN bundle and headers")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_addmm_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-addmm-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_GEMM_PINNED_OPS}/src" "${_addmm_native}")
infiniops_ascend_aclnn_libraries(_addmm_libraries "${_addmm_toolkit}")
option(INFINIOPS_ASCEND_ADDMM_FULL_FP32
  "Enable qualified KEEP_DTYPE FP32 Addmm on Ascend910B2C" OFF)
if(INFINIOPS_ASCEND_ADDMM_FULL_FP32)
  include("${CMAKE_CURRENT_LIST_DIR}/../FullFp32.cmake")
  infiniops_require_ascend_full_fp32("${_addmm_toolkit}")
endif()
infiniops_add_provider_package(NAME ascend_aclnn_addmm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../../../common/workspace.h ../../common/stream_binding.h ../../common/stream_context.h
    ../common/launch.h ../common/status.h gemm_submission.h
  REQUIRES_CONTRACTS linear_algebra/addmm
  LANGUAGES CXX SOURCES addmm.cc
  INCLUDE_DIRS "${_addmm_native}" "${_addmm_toolkit}/include"
    "${_addmm_toolkit}/include/aclnn" "${_addmm_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_addmm_libraries})
if(INFINIOPS_ASCEND_ADDMM_FULL_FP32)
  target_compile_definitions(infiniops_package_ascend_aclnn_addmm
    PRIVATE INFINIOPS_ASCEND_ADDMM_FULL_FP32)
  if(INFINIOPS_ASCEND_FULL_FP32_CANN91_PREVIEW)
    target_compile_definitions(infiniops_package_ascend_aclnn_addmm PRIVATE INFINIOPS_ASCEND_ADDMM_CANN91)
  endif()
endif()
