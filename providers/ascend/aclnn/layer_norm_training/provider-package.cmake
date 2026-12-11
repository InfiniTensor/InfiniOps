if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend LayerNorm requires an Ascend InfiniRT SDK")
endif()
foreach(v IN ITEMS INFINIOPS_ASCEND_LAYERNORM_PINNED_OPS INFINIOPS_ASCEND_LAYERNORM_CANN)
  if(NOT IS_ABSOLUTE "${${v}}")
    message(FATAL_ERROR "${v} must be an absolute path")
  endif()
endforeach()
if(NOT EXISTS "${INFINIOPS_ASCEND_LAYERNORM_CANN}/include/aclnnop/aclnn_layer_norm.h" OR
   NOT EXISTS "${INFINIOPS_ASCEND_LAYERNORM_CANN}/include/aclnnop/aclnn_layer_norm_backward.h")
  message(FATAL_ERROR "Ascend LayerNorm requires CANN ACLNN headers")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_LAYERNORM_PINNED_OPS}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${INFINIOPS_ASCEND_LAYERNORM_CANN}")
infiniops_add_provider_package(NAME ascend_aclnn_layer_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/layer_norm_training normalization/layer_norm_backward
  SOURCES layer_norm_training.cc LANGUAGES CXX
  INCLUDE_DIRS "${_native}" "${INFINIOPS_ASCEND_LAYERNORM_CANN}/include"
    "${INFINIOPS_ASCEND_LAYERNORM_CANN}/include/aclnn" "${INFINIOPS_ASCEND_LAYERNORM_CANN}/include/aclnnop"
  LINK_LIBRARIES ${_libraries})
