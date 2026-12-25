if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend triangular masking requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_TRIANGULAR_PINNED_OPS)
  set(INFINIOPS_ASCEND_TRIANGULAR_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_TRIANGULAR_CANN)
  set(INFINIOPS_ASCEND_TRIANGULAR_CANN "" CACHE PATH "CANN toolkit used by Ascend Tril and Triu")
endif()

set(_triangular_toolkit "${INFINIOPS_ASCEND_TRIANGULAR_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_TRIANGULAR_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_TRIANGULAR_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend triangular masking requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_triangular_toolkit}" OR
   NOT EXISTS "${_triangular_toolkit}/include/aclnnop/aclnn_tril.h" OR
   NOT EXISTS "${_triangular_toolkit}/include/aclnnop/aclnn_triu.h")
  message(FATAL_ERROR "Ascend triangular masking requires CANN Tril and Triu headers")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_triangular_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_TRIANGULAR_PINNED_OPS}/src" "${_triangular_native}")
infiniops_ascend_aclnn_libraries(_triangular_libraries "${_triangular_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_triangular ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS execution.h ../common/view_copy.h ../common/launch.h ../common/status.h
    ../common/native-source.sha256 ../common/workspace_pool.h ../common/workspace_pool_pinned.h
  REQUIRES_CONTRACTS movement/tril movement/triu
  SOURCES triangular.cc LANGUAGES CXX
  INCLUDE_DIRS "${_triangular_native}" "${_triangular_toolkit}/include"
    "${_triangular_toolkit}/include/aclnn" "${_triangular_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_triangular_libraries})
