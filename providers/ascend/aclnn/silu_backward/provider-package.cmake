if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend SiLU backward requires Ascend InfiniRT")
endif()
foreach(v IN ITEMS INFINIOPS_ASCEND_SILU_BACKWARD_PINNED_OPS INFINIOPS_ASCEND_SILU_BACKWARD_CANN)
  if(NOT IS_ABSOLUTE "${${v}}")
    message(FATAL_ERROR "${v} must be an absolute path")
  endif()
endforeach()
if(NOT EXISTS "${INFINIOPS_ASCEND_SILU_BACKWARD_CANN}/include/aclnnop/aclnn_silu.h" OR
   NOT EXISTS "${INFINIOPS_ASCEND_SILU_BACKWARD_CANN}/include/aclnnop/aclnn_silu_backward.h" OR
   NOT EXISTS "${INFINIOPS_ASCEND_SILU_BACKWARD_CANN}/include/aclnnop/aclnn_cast.h")
  message(FATAL_ERROR "Ascend SiLU backward and cast ACLNN headers are required")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_SILU_BACKWARD_PINNED_OPS}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${INFINIOPS_ASCEND_SILU_BACKWARD_CANN}")
infiniops_add_provider_package(NAME ascend_aclnn_silu_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../common/first_query_guard.h ../common/launch.h ../common/status.h
  REQUIRES_CONTRACTS activation/silu activation/silu_backward
  SOURCES silu_backward.cc LANGUAGES CXX
  INCLUDE_DIRS "${_native}" "${INFINIOPS_ASCEND_SILU_BACKWARD_CANN}/include"
    "${INFINIOPS_ASCEND_SILU_BACKWARD_CANN}/include/aclnn" "${INFINIOPS_ASCEND_SILU_BACKWARD_CANN}/include/aclnnop"
  LINK_LIBRARIES ${_libraries})
