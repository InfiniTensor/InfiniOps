if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend ACLNN vision requires an Ascend InfiniRT SDK")
endif()
set(_toolkit "${INFINIOPS_ASCEND_POINTWISE_CANN}")
set(_pinned "${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}")
if(NOT IS_ABSOLUTE "${_pinned}" OR NOT IS_DIRECTORY "${_pinned}/src")
  message(FATAL_ERROR "Ascend ACLNN vision requires INFINIOPS_ASCEND_POINTWISE_PINNED_OPS")
endif()
foreach(_header aclnn_arange.h aclnn_mul.h aclnn_sub.h aclnn_sqrt.h aclnn_div.h aclnn_convolution.h aclnn_convolution_backward.h aclnn_batch_norm.h aclnn_max_pool2d_with_indices.h aclnn_max_pool2d_with_indices_backward.h aclnn_cast.h aclnn_avgpool2d.h aclnn_add.h aclnn_rsqrt.h aclnn_batch_norm_backward_reduce.h aclnn_batch_norm_elemt_backward.h aclnn_fill_scalar.h)
  if(NOT IS_ABSOLUTE "${_toolkit}" OR NOT EXISTS "${_toolkit}/include/aclnnop/${_header}")
    message(FATAL_ERROR "Ascend ACLNN vision requires ${_header} in INFINIOPS_ASCEND_POINTWISE_CANN")
  endif()
endforeach()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-vision-fixed")
infiniops_stage_ascend_aclnn_inputs("${_pinned}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_vision ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/convolution spatial/convolution_backward normalization/batch_norm_inference normalization/batch_norm_training normalization/batch_norm_backward spatial/max_pool2d spatial/max_pool2d_backward spatial/avg_pool2d
  LANGUAGES CXX SOURCES vision.cc PRIVATE_HEADERS ../common/view_copy.h
  INCLUDE_DIRS "${_native}" "${_toolkit}/include" "${_toolkit}/include/aclnn" "${_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_libraries})
