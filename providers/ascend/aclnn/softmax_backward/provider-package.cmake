if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend SoftmaxBackward requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_SOFTMAX_BACKWARD_PINNED_OPS)
  set(INFINIOPS_ASCEND_SOFTMAX_BACKWARD_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_SOFTMAX_BACKWARD_CANN)
  set(INFINIOPS_ASCEND_SOFTMAX_BACKWARD_CANN "" CACHE PATH "CANN toolkit used by Ascend SoftmaxBackward")
endif()

set(_softmax_backward_toolkit "${INFINIOPS_ASCEND_SOFTMAX_BACKWARD_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_SOFTMAX_BACKWARD_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_SOFTMAX_BACKWARD_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend SoftmaxBackward requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_softmax_backward_toolkit}" OR
   NOT EXISTS "${_softmax_backward_toolkit}/include/aclnnop/aclnn_softmax_backward.h")
  message(FATAL_ERROR "Ascend SoftmaxBackward requires the CANN SoftmaxBackward header")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_softmax_backward_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_SOFTMAX_BACKWARD_PINNED_OPS}/src" "${_softmax_backward_native}")
infiniops_ascend_aclnn_libraries(_softmax_backward_libraries "${_softmax_backward_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_softmax_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/softmax_backward
  LANGUAGES CXX SOURCES softmax_backward.cc
  INCLUDE_DIRS "${_softmax_backward_native}" "${_softmax_backward_toolkit}/include"
    "${_softmax_backward_toolkit}/include/aclnn" "${_softmax_backward_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_softmax_backward_libraries})
