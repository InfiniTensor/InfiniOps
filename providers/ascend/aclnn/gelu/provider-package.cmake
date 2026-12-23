if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend GELU requires Ascend InfiniRT")
endif()
foreach(v IN ITEMS INFINIOPS_ASCEND_GELU_PINNED_OPS INFINIOPS_ASCEND_GELU_CANN)
  if(NOT IS_ABSOLUTE "${${v}}")
    message(FATAL_ERROR "${v} must be an absolute path")
  endif()
endforeach()
if(NOT EXISTS "${INFINIOPS_ASCEND_GELU_CANN}/include/aclnnop/aclnn_gelu_v2.h" OR
   NOT EXISTS "${INFINIOPS_ASCEND_GELU_CANN}/include/aclnnop/aclnn_gelu_backward_v2.h")
  message(FATAL_ERROR "Ascend GELU ACLNN headers are required")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_GELU_PINNED_OPS}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${INFINIOPS_ASCEND_GELU_CANN}")
infiniops_add_provider_package(NAME ascend_aclnn_gelu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../common/launch.h ../common/status.h
    ../common/native-source.sha256 ../common/workspace_pool.h ../common/workspace_pool_pinned.h
  REQUIRES_CONTRACTS activation/gelu activation/gelu_backward
  SOURCES gelu.cc LANGUAGES CXX
  INCLUDE_DIRS "${_native}" "${INFINIOPS_ASCEND_GELU_CANN}/include"
    "${INFINIOPS_ASCEND_GELU_CANN}/include/aclnn" "${INFINIOPS_ASCEND_GELU_CANN}/include/aclnnop"
  LINK_LIBRARIES ${_libraries})

