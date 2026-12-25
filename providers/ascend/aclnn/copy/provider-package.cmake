if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Copy requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_COPY_PINNED_OPS)
  set(INFINIOPS_ASCEND_COPY_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_COPY_CANN)
  set(INFINIOPS_ASCEND_COPY_CANN "" CACHE PATH "CANN toolkit used by Ascend Copy")
endif()
set(_copy_toolkit "${INFINIOPS_ASCEND_COPY_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_COPY_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_COPY_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend Copy requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_copy_toolkit}" OR
   NOT EXISTS "${_copy_toolkit}/include/aclnnop/aclnn_copy.h")
  message(FATAL_ERROR "Ascend Copy requires the CANN Copy header")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_copy_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_COPY_PINNED_OPS}/src" "${_copy_native}")
infiniops_ascend_aclnn_libraries(_copy_libraries "${_copy_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_copy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/copy
  PRIVATE_HEADERS ../../../common/copy/direct_copy.h ../../../common/copy/transfer.h
  LANGUAGES CXX SOURCES copy.cc
  INCLUDE_DIRS "${_copy_native}" "${_copy_toolkit}/include"
    "${_copy_toolkit}/include/aclnn" "${_copy_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_copy_libraries})
