if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend MaskedFillScalar requires an Ascend InfiniRT SDK")
endif()
set(_toolkit "${INFINIOPS_ASCEND_POINTWISE_CANN}")
if(NOT IS_ABSOLUTE "${_toolkit}" OR NOT EXISTS "${_toolkit}/include/aclnnop/aclnn_masked_fill_scalar.h")
  message(FATAL_ERROR "Ascend MaskedFillScalar requires INFINIOPS_ASCEND_POINTWISE_CANN with ACLNN headers")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-masked-fill-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_masked_fill_scalar ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/masked_fill_scalar SOURCES masked_fill_scalar.cc LANGUAGES CXX
  INCLUDE_DIRS "${_native}" "${_toolkit}/include" "${_toolkit}/include/aclnn" "${_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_libraries})
