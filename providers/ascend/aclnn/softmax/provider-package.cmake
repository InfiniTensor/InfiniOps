if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Softmax requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_SOFTMAX_PINNED_OPS)
  set(INFINIOPS_ASCEND_SOFTMAX_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_SOFTMAX_CANN)
  set(INFINIOPS_ASCEND_SOFTMAX_CANN "" CACHE PATH "CANN toolkit used by Ascend Softmax")
endif()

set(_softmax_toolkit "${INFINIOPS_ASCEND_SOFTMAX_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_SOFTMAX_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_SOFTMAX_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend Softmax requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_softmax_toolkit}" OR
   NOT EXISTS "${_softmax_toolkit}/include/aclnnop/aclnn_softmax.h")
  message(FATAL_ERROR "Ascend Softmax requires the CANN Softmax header")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_softmax_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_SOFTMAX_PINNED_OPS}/src" "${_softmax_native}")
infiniops_ascend_aclnn_libraries(_softmax_libraries "${_softmax_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/softmax
  LANGUAGES CXX SOURCES softmax.cc
  INCLUDE_DIRS "${_softmax_native}" "${_softmax_toolkit}/include"
    "${_softmax_toolkit}/include/aclnn" "${_softmax_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_softmax_libraries})
