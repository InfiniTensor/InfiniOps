if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "Ascend Matmul requires an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_MATMUL_CANN "" CACHE PATH "CANN toolkit for Ascend Matmul")
set(_matmul_toolkit "${INFINIOPS_ASCEND_MATMUL_CANN}")
if(NOT IS_ABSOLUTE "${_matmul_toolkit}" OR
   NOT EXISTS "${_matmul_toolkit}/include/aclnnop/aclnn_matmul.h")
  message(FATAL_ERROR "Ascend Matmul requires the absolute CANN toolkit path with the ACLNN Matmul header")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
infiniops_ascend_aclnn_libraries(_matmul_libraries "${_matmul_toolkit}")
infiniops_add_provider_package(NAME ascend_aclnn_matmul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS linear_algebra/matmul
  LANGUAGES CXX SOURCES matmul.cc
  INCLUDE_DIRS "${_matmul_toolkit}/include" "${_matmul_toolkit}/include/aclnn"
    "${_matmul_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_matmul_libraries})
