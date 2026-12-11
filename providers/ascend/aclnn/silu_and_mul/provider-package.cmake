if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend packed SiLU requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_SILU_PINNED_OPS)
  set(INFINIOPS_ASCEND_SILU_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_SILU_CANN)
  set(INFINIOPS_ASCEND_SILU_CANN "" CACHE PATH "CANN toolkit used by Ascend packed SiLU")
endif()
set(_silu_toolkit "${INFINIOPS_ASCEND_SILU_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_SILU_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_SILU_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend packed SiLU requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_silu_toolkit}" OR
   NOT EXISTS "${_silu_toolkit}/include/aclnnop/aclnn_swi_glu.h" OR
   NOT EXISTS "${_silu_toolkit}/include/aclnnop/aclnn_copy.h")
  message(FATAL_ERROR "Ascend packed SiLU requires CANN SwiGlu and Copy headers")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_silu_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_SILU_PINNED_OPS}/src" "${_silu_native}")
infiniops_ascend_aclnn_libraries(_silu_libraries "${_silu_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_silu_and_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/silu_and_mul
  LANGUAGES CXX SOURCES silu_and_mul.cc
  INCLUDE_DIRS "${_silu_native}" "${_silu_toolkit}/include"
    "${_silu_toolkit}/include/aclnn" "${_silu_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_silu_libraries})
