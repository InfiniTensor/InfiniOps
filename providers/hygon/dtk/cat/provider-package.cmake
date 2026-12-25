if(NOT InfiniRT_WITH_HYGON OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Hygon Cat requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_cat ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/cat SOURCES cat.cc LANGUAGES CXX CUDA_RUNTIME dtk
  PRIVATE_HEADERS ../../../common/cuda_style/copy/cat.cuh ../../../common/copy/contiguous_cat.h ../../../common/copy/transfer.h
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES InfiniRT::BackendRuntime CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_cat)
