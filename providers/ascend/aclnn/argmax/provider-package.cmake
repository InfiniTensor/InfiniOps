if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Argmax requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_ARGMAX_PINNED_OPS)
  set(INFINIOPS_ASCEND_ARGMAX_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_ARGMAX_CANN)
  set(INFINIOPS_ASCEND_ARGMAX_CANN "" CACHE PATH "CANN toolkit used by Ascend Argmax")
endif()
set(_argmax_toolkit "${INFINIOPS_ASCEND_ARGMAX_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_ARGMAX_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_ARGMAX_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend Argmax requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_argmax_toolkit}" OR
   NOT EXISTS "${_argmax_toolkit}/include/aclnnop/aclnn_argmax.h" OR
   NOT EXISTS "${_argmax_toolkit}/include/aclnnop/aclnn_cast.h")
  message(FATAL_ERROR "Ascend Argmax requires CANN ArgMax and Cast headers")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_argmax_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_ARGMAX_PINNED_OPS}/src" "${_argmax_native}")
infiniops_ascend_aclnn_libraries(_argmax_libraries "${_argmax_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_argmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/argmax
  LANGUAGES CXX SOURCES argmax.cc
  INCLUDE_DIRS "${_argmax_native}" "${_argmax_toolkit}/include"
    "${_argmax_toolkit}/include/aclnn" "${_argmax_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_argmax_libraries})
