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
   NOT EXISTS "${_gemm_toolkit}/include/aclnnop/aclnn_baddbmm.h")
  message(FATAL_ERROR "Ascend GEMM requires CANN Addmm and Baddbmm headers")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_gemm_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_GEMM_PINNED_OPS}/src" "${_gemm_native}")
infiniops_ascend_aclnn_libraries(_gemm_libraries "${_gemm_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS submission.h ../common/launch.h ../common/status.h
    ../common/native-source.sha256 ../common/workspace_pool.h ../common/workspace_pool_pinned.h
  REQUIRES_CONTRACTS linear_algebra/gemm
  LANGUAGES CXX SOURCES gemm.cc
  INCLUDE_DIRS "${_gemm_native}" "${_gemm_toolkit}/include"
    "${_gemm_toolkit}/include/aclnn" "${_gemm_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_gemm_libraries})
