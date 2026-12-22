if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend AddV2 requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_ADD_V2_PINNED_OPS)
  set(INFINIOPS_ASCEND_ADD_V2_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_ADD_V2_CANN)
  set(INFINIOPS_ASCEND_ADD_V2_CANN "" CACHE PATH "CANN toolkit used by Ascend AddV2")
endif()
set(_add_toolkit "${INFINIOPS_ASCEND_ADD_V2_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_ADD_V2_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_ADD_V2_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend AddV2 requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_add_toolkit}" OR
   NOT EXISTS "${_add_toolkit}/include/aclnnop/aclnn_add.h")
  message(FATAL_ERROR "Ascend AddV2 requires the CANN Add header")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_add_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_ADD_V2_PINNED_OPS}/src" "${_add_native}")
infiniops_ascend_aclnn_libraries(_add_libraries "${_add_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_add_v2 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/add_v2
  LANGUAGES CXX SOURCES add.cc
  INCLUDE_DIRS "${_add_native}" "${_add_toolkit}/include"
    "${_add_toolkit}/include/aclnn" "${_add_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_add_libraries})
infiniops_ascend_decode_replay(ascend_aclnn_add_v2 "${_add_toolkit}")
