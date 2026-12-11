if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend ACLNN pointwise requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_POINTWISE_PINNED_OPS)
  set(INFINIOPS_ASCEND_POINTWISE_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_POINTWISE_CANN)
  set(INFINIOPS_ASCEND_POINTWISE_CANN "" CACHE PATH "CANN toolkit for Ascend pointwise")
endif()

set(_ascend_pointwise_toolkit "${INFINIOPS_ASCEND_POINTWISE_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend ACLNN pointwise requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_ascend_pointwise_toolkit}" OR
   NOT EXISTS "${_ascend_pointwise_toolkit}/include/aclnnop/aclnn_cast.h" OR
   NOT EXISTS "${_ascend_pointwise_toolkit}/include/aclnnop/aclnn_mul.h")
  message(FATAL_ERROR "Ascend pointwise requires CANN headers for ACLNN Cast and Mul")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_ascend_pointwise_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_POINTWISE_PINNED_OPS}/src" "${_ascend_pointwise_native}")
infiniops_ascend_aclnn_libraries(_ascend_pointwise_libraries "${_ascend_pointwise_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS conversion/cast arithmetic/mul
  LANGUAGES CXX
  INCLUDE_DIRS "${_ascend_pointwise_native}" "${_ascend_pointwise_toolkit}/include"
    "${_ascend_pointwise_toolkit}/include/aclnn" "${_ascend_pointwise_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_ascend_pointwise_libraries})
