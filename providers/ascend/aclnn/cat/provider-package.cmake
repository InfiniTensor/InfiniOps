if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Cat requires an Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_CAT_PINNED_OPS)
  set(INFINIOPS_ASCEND_CAT_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for ACLNN helpers")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_CAT_CANN)
  set(INFINIOPS_ASCEND_CAT_CANN "" CACHE PATH "CANN toolkit used by Ascend Cat")
endif()

set(_cat_toolkit "${INFINIOPS_ASCEND_CAT_CANN}")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_CAT_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_CAT_PINNED_OPS}/src")
  message(FATAL_ERROR "Ascend Cat requires the fixed InfiniOps source snapshot")
endif()
if(NOT IS_ABSOLUTE "${_cat_toolkit}" OR
   NOT EXISTS "${_cat_toolkit}/include/aclnnop/aclnn_cat.h" OR
   NOT EXISTS "${_cat_toolkit}/include/aclnn/acl_meta.h")
  message(FATAL_ERROR "Ascend Cat requires CANN Cat and tensor list headers")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_cat_native "${CMAKE_CURRENT_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_CAT_PINNED_OPS}/src" "${_cat_native}")
infiniops_ascend_aclnn_libraries(_cat_libraries "${_cat_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_cat ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/cat
  PRIVATE_HEADERS ../../../common/copy/transfer.h
  LANGUAGES CXX SOURCES cat.cc
  INCLUDE_DIRS "${_cat_native}" "${_cat_toolkit}/include"
    "${_cat_toolkit}/include/aclnn" "${_cat_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_cat_libraries})
