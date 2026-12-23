if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Vocabulary Cross Entropy requires Ascend InfiniRT")
endif()
set(_toolkit "${INFINIOPS_ASCEND_POINTWISE_CANN}")
set(_pinned "${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}")
if(NOT IS_ABSOLUTE "${_pinned}" OR NOT IS_DIRECTORY "${_pinned}/src" OR
   NOT IS_ABSOLUTE "${_toolkit}" OR NOT EXISTS "${_toolkit}/include/aclnnop/aclnn_scatter_add.h")
  message(FATAL_ERROR "Ascend Vocabulary Cross Entropy requires the pinned pointwise inputs and CANN")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-vocab-fixed")
infiniops_stage_ascend_aclnn_inputs("${_pinned}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_vocab_cross_entropy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS loss/vocab_cross_entropy loss/vocab_cross_entropy_backward
  LANGUAGES CXX SOURCES vocab_cross_entropy.cc
  INCLUDE_DIRS "${_native}" "${_toolkit}/include" "${_toolkit}/include/aclnn" "${_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_libraries})
