if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend ACLNN optimizer pointwise requires an Ascend InfiniRT SDK")
endif()
set(_toolkit "${INFINIOPS_ASCEND_POINTWISE_CANN}")
set(_pinned "${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}")
if(NOT IS_ABSOLUTE "${_pinned}" OR NOT IS_DIRECTORY "${_pinned}/src")
  message(FATAL_ERROR "Ascend ACLNN optimizer pointwise requires INFINIOPS_ASCEND_POINTWISE_PINNED_OPS")
endif()
foreach(_header aclnn_sqrt.h aclnn_div.h aclnn_lerp_scalar.h aclnn_addcmul.h aclnn_addcdiv.h)
  if(NOT IS_ABSOLUTE "${_toolkit}" OR NOT EXISTS "${_toolkit}/include/aclnnop/${_header}")
    message(FATAL_ERROR "Ascend ACLNN optimizer pointwise requires ${_header} in INFINIOPS_ASCEND_POINTWISE_CANN")
  endif()
endforeach()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-optimizer-pointwise-fixed")
infiniops_stage_ascend_aclnn_inputs("${_pinned}/src" "${_native}")
infiniops_ascend_aclnn_libraries(_libraries "${_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_optimizer_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/sqrt arithmetic/div_scalar arithmetic/lerp_scalar arithmetic/addcmul_scalar arithmetic/addcdiv_scalar
  LANGUAGES CXX SOURCES optimizer_pointwise.cc
  INCLUDE_DIRS "${_native}" "${_toolkit}/include" "${_toolkit}/include/aclnn" "${_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_libraries})
