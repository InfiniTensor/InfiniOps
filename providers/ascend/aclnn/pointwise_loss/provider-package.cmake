if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend ACLNN pointwise and loss operators require an Ascend InfiniRT SDK")
endif()
set(_toolkit "${INFINIOPS_ASCEND_POINTWISE_CANN}")
set(_pinned "${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}")
if(NOT IS_ABSOLUTE "${_pinned}" OR NOT IS_DIRECTORY "${_pinned}/src")
  message(FATAL_ERROR "Ascend ACLNN pointwise and loss operators require INFINIOPS_ASCEND_POINTWISE_PINNED_OPS")
endif()
if(NOT IS_ABSOLUTE "${_toolkit}" OR NOT EXISTS "${_toolkit}/include/aclnnop/aclnn_mse_loss.h")
  message(FATAL_ERROR "Ascend ACLNN pointwise and loss operators require INFINIOPS_ASCEND_POINTWISE_CANN with ACLNN loss headers")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-pointwise-fixed")
infiniops_stage_ascend_aclnn_inputs("${_pinned}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_pointwise_loss ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/relu activation/threshold_backward loss/mse reduction/sum movement/copy
  LANGUAGES CXX SOURCES pointwise_loss.cc
  INCLUDE_DIRS "${_native}" "${_toolkit}/include" "${_toolkit}/include/aclnn" "${_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_libraries})
