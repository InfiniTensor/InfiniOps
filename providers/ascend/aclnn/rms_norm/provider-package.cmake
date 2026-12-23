if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend RMSNorm requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_RMS_PINNED_OPS)
  set(INFINIOPS_ASCEND_RMS_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_RMS_CANN)
  set(INFINIOPS_ASCEND_RMS_CANN "" CACHE PATH "CANN toolkit used by Ascend RMSNorm")
endif()
set(_rms_norm_toolkit "${INFINIOPS_ASCEND_RMS_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_RMS_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_RMS_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend RMSNorm requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_rms_norm_toolkit}" OR
   NOT EXISTS "${_rms_norm_toolkit}/include/aclnnop/aclnn_copy.h" OR
   NOT EXISTS "${_rms_norm_toolkit}/include/aclnnop/aclnn_cast.h" OR
   NOT EXISTS "${_rms_norm_toolkit}/include/aclnnop/aclnn_rms_norm.h")
  message(FATAL_ERROR "Ascend RMSNorm requires CANN Copy, Cast and RMSNorm headers")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_rms_norm_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_RMS_PINNED_OPS}/src" "${_rms_norm_native}")
infiniops_ascend_aclnn_libraries(_rms_norm_libraries "${_rms_norm_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_rms_norm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm
  LANGUAGES CXX SOURCES rms_norm.cc
  INCLUDE_DIRS "${_rms_norm_native}" "${_rms_norm_toolkit}/include"
    "${_rms_norm_toolkit}/include/aclnn" "${_rms_norm_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_rms_norm_libraries})
infiniops_ascend_decode_replay(ascend_aclnn_rms_norm "${_rms_norm_toolkit}")
