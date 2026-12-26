if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend GEMM requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_GEMM_PINNED_OPS)
  set(INFINIOPS_ASCEND_GEMM_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_GEMM_CANN)
  set(INFINIOPS_ASCEND_GEMM_CANN "" CACHE PATH "CANN toolkit used by Ascend GEMM")
endif()
set(_gemm_toolkit "${INFINIOPS_ASCEND_GEMM_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_GEMM_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_GEMM_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend GEMM requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_gemm_toolkit}" OR
   NOT EXISTS "${_gemm_toolkit}/include/aclnnop/aclnn_addmm.h" OR
   NOT EXISTS "${_gemm_toolkit}/include/aclnnop/aclnn_baddbmm.h" OR
   NOT EXISTS "${_gemm_toolkit}/include/aclnnop/aclnn_copy.h")
  message(FATAL_ERROR "Ascend GEMM requires CANN Addmm, Baddbmm and Copy headers")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_gemm_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_GEMM_PINNED_OPS}/src" "${_gemm_native}")
infiniops_ascend_aclnn_libraries(_gemm_libraries "${_gemm_toolkit}")
option(INFINIOPS_ASCEND_GEMM_FULL_FP32
  "Enable qualified KEEP_DTYPE rank-two FP32 GEMM on Ascend910B2C" OFF)
if(INFINIOPS_ASCEND_GEMM_FULL_FP32)
  include("${CMAKE_CURRENT_LIST_DIR}/../FullFp32.cmake")
  infiniops_require_ascend_full_fp32("${_gemm_toolkit}")
endif()
infiniops_add_provider_package(NAME ascend_aclnn_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS submission.h packed_scores.h ../copy/submission.h ../common/descriptor_binding.h
    ../common/launch.h ../common/status.h
    ../common/native-source.sha256 ../common/workspace_pool.h ../common/workspace_pool_pinned.h
  REQUIRES_CONTRACTS linear_algebra/gemm
  LANGUAGES CXX SOURCES gemm.cc
  INCLUDE_DIRS "${_gemm_native}" "${_gemm_toolkit}/include"
    "${_gemm_toolkit}/include/aclnn" "${_gemm_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_gemm_libraries})
if(INFINIOPS_ASCEND_GEMM_FULL_FP32)
  target_compile_definitions(infiniops_package_ascend_aclnn_gemm
    PRIVATE INFINIOPS_ASCEND_GEMM_FULL_FP32)
endif()
option(INFINIOPS_ASCEND_GEMM_D72 "Use CANN 9.1 BatchMatMul for packed FullFp32 D72 scores" OFF)
if(INFINIOPS_ASCEND_GEMM_D72)
  if(NOT INFINIOPS_ASCEND_GEMM_FULL_FP32 OR NOT INFINIOPS_ASCEND_FULL_FP32_CANN91_PREVIEW OR
     NOT EXISTS "${_gemm_toolkit}/include/aclnnop/aclnn_batch_matmul.h")
    message(FATAL_ERROR "D72 scores require the qualified FullFp32 CANN 9.1 bundle and BatchMatMul header")
  endif()
  target_compile_definitions(infiniops_package_ascend_aclnn_gemm PRIVATE INFINIOPS_ASCEND_GEMM_D72)
endif()
infiniops_ascend_decode_replay(ascend_aclnn_gemm "${_gemm_toolkit}")

option(INFINIOPS_ASCEND_GEMM_CANN91_CAPTURE "Qualify CANN 9.1 BF16 decode GEMM capture" OFF)
if(INFINIOPS_ASCEND_GEMM_CANN91_CAPTURE)
  if(NOT INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY)
    message(FATAL_ERROR "GEMM capture requires the pinned CANN 9.1 decode profile")
  endif()
  get_filename_component(_capture_common "${CMAKE_CURRENT_LIST_DIR}/../../common" REALPATH)
  set(_gemm_capture "${_capture_common}/stream_binding.h"
                    "${_capture_common}/stream_context.h")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_gemm_capture})
  set_property(TARGET infiniops_package_ascend_aclnn_gemm APPEND PROPERTY
    INFINIOPS_PROVIDER_SOURCES ${_gemm_capture})
  target_compile_definitions(infiniops_package_ascend_aclnn_gemm PRIVATE
    INFINIOPS_ASCEND_GEMM_CANN91_CAPTURE=1)
endif()
