if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Take requires Ascend InfiniRT")
endif()
foreach(_input IN ITEMS INFINIOPS_ASCEND_TAKE_PINNED_OPS INFINIOPS_ASCEND_TAKE_CANN)
  if(NOT IS_ABSOLUTE "${${_input}}")
    message(FATAL_ERROR "${_input} must be an absolute path")
  endif()
endforeach()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_TAKE_PINNED_OPS}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${INFINIOPS_ASCEND_TAKE_CANN}")
infiniops_add_provider_package(NAME ascend_aclnn_take ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS indexing/take SOURCES take.cc LANGUAGES CXX
  INCLUDE_DIRS "${_native}" "${INFINIOPS_ASCEND_TAKE_CANN}/include"
    "${INFINIOPS_ASCEND_TAKE_CANN}/include/aclnn" "${INFINIOPS_ASCEND_TAKE_CANN}/include/aclnnop"
  LINK_LIBRARIES ${_libraries})
