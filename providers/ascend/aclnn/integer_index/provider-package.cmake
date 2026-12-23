if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend integer index requires Ascend InfiniRT")
endif()
foreach(v IN ITEMS INFINIOPS_ASCEND_INTEGER_INDEX_PINNED_OPS INFINIOPS_ASCEND_INTEGER_INDEX_CANN)
  if(NOT IS_ABSOLUTE "${${v}}")
    message(FATAL_ERROR "${v} must be an absolute path")
  endif()
endforeach()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_INTEGER_INDEX_PINNED_OPS}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${INFINIOPS_ASCEND_INTEGER_INDEX_CANN}")
infiniops_add_provider_package(NAME ascend_aclnn_integer_index ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../common/launch.h ../common/status.h
  REQUIRES_CONTRACTS arithmetic/floor_divide_integer_scalar indexing/stable_sort SOURCES index.cc LANGUAGES CXX
  INCLUDE_DIRS "${_native}" "${INFINIOPS_ASCEND_INTEGER_INDEX_CANN}/include"
    "${INFINIOPS_ASCEND_INTEGER_INDEX_CANN}/include/aclnn" "${INFINIOPS_ASCEND_INTEGER_INDEX_CANN}/include/aclnnop"
  LINK_LIBRARIES ${_libraries})
