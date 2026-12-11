if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Fill requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_FILL_PINNED_OPS)
  set(INFINIOPS_ASCEND_FILL_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for Ascend Fill helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_FILL_CANN)
  set(INFINIOPS_ASCEND_FILL_CANN "" CACHE PATH "CANN toolkit used by standalone Ascend Fill")
endif()

set(_ascend_fill_toolkit "${INFINIOPS_ASCEND_FILL_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_FILL_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_FILL_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend Fill requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_ascend_fill_toolkit}" OR
   NOT EXISTS "${_ascend_fill_toolkit}/include/aclnnop/aclnn_fill_scalar.h" OR
   NOT EXISTS "${_ascend_fill_toolkit}/include/aclnnop/aclnn_fill_tensor.h")
  message(FATAL_ERROR "Ascend Fill requires a CANN toolkit with ACLNN Fill")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_ascend_fill_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_FILL_PINNED_OPS}/src" "${_ascend_fill_native}")
infiniops_ascend_aclnn_libraries(_ascend_fill_libraries "${_ascend_fill_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_fill ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS creation/fill creation/fill_from_tensor
  LANGUAGES CXX SOURCES fill.cc
  INCLUDE_DIRS "${_ascend_fill_native}" "${_ascend_fill_toolkit}/include"
    "${_ascend_fill_toolkit}/include/aclnn" "${_ascend_fill_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_ascend_fill_libraries})
