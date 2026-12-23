if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Fused RMSNorm requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_FUSED_RMS_PINNED_OPS)
  set(INFINIOPS_ASCEND_FUSED_RMS_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_FUSED_RMS_CANN)
  set(INFINIOPS_ASCEND_FUSED_RMS_CANN "" CACHE PATH "CANN toolkit used by Ascend Fused RMSNorm")
endif()
set(_fused_rms_toolkit "${INFINIOPS_ASCEND_FUSED_RMS_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_FUSED_RMS_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_FUSED_RMS_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend Fused RMSNorm requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_fused_rms_toolkit}" OR
   NOT EXISTS "${_fused_rms_toolkit}/include/aclnnop/aclnn_inplace_add_rms_norm.h" OR
   NOT EXISTS "${_fused_rms_toolkit}/include/aclnnop/aclnn_add.h" OR
   NOT EXISTS "${_fused_rms_toolkit}/include/aclnnop/aclnn_cast.h" OR
   NOT EXISTS "${_fused_rms_toolkit}/include/aclnnop/aclnn_rms_norm.h")
  message(FATAL_ERROR "Ascend Fused RMSNorm requires the CANN fused RMSNorm, Add, Cast and RMSNorm headers")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_fused_rms_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_FUSED_RMS_PINNED_OPS}/src" "${_fused_rms_native}")
infiniops_ascend_aclnn_libraries(_fused_rms_libraries "${_fused_rms_toolkit}")
set(_package_root ROOT "${CMAKE_CURRENT_LIST_DIR}")
if(INFINIOPS_ASCEND_DYNAMIC_DECODE AND INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE)
  infiniops_ascend_record_headers(_package_root fused_record.h)
endif()
infiniops_add_provider_package(NAME ascend_aclnn_fused_add_rms_norm ${_package_root}
  REQUIRES_CONTRACTS normalization/fused_add_rms_norm
  LANGUAGES CXX SOURCES "${CMAKE_CURRENT_LIST_DIR}/fused_add_rms_norm.cc"
  INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}" "${_fused_rms_native}" "${_fused_rms_toolkit}/include"
    "${_fused_rms_toolkit}/include/aclnn" "${_fused_rms_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_fused_rms_libraries})
infiniops_ascend_decode_replay(ascend_aclnn_fused_add_rms_norm "${_fused_rms_toolkit}")
