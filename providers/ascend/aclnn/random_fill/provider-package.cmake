if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend random fill requires Ascend InfiniRT")
endif()
foreach(v IN ITEMS INFINIOPS_ASCEND_RANDOM_FILL_PINNED_OPS INFINIOPS_ASCEND_RANDOM_FILL_CANN)
  if(NOT IS_ABSOLUTE "${${v}}")
    message(FATAL_ERROR "${v} must be an absolute path")
  endif()
endforeach()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_RANDOM_FILL_PINNED_OPS}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${INFINIOPS_ASCEND_RANDOM_FILL_CANN}")
infiniops_add_provider_package(NAME ascend_aclnn_random_fill ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS creation/uniform creation/bernoulli_scalar
  SOURCES random_fill.cc LANGUAGES CXX
  INCLUDE_DIRS "${_native}" "${INFINIOPS_ASCEND_RANDOM_FILL_CANN}/include"
    "${INFINIOPS_ASCEND_RANDOM_FILL_CANN}/include/aclnn"
    "${INFINIOPS_ASCEND_RANDOM_FILL_CANN}/include/aclnnop"
    "${INFINIOPS_ASCEND_RANDOM_FILL_CANN}/include/aclnnop/level2"
  LINK_LIBRARIES ${_libraries})
