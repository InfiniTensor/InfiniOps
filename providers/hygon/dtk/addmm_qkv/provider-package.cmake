# Optional domain extension. Only selected when this package is assembled.
if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "QKV Addmm requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_addmm_qkv ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS policy.h ../../../common/workspace.h ../gemm/qkv.cuh ../gemm/handle_policy.h ../gemm/submission.h
  REQUIRES_CONTRACTS linear_algebra/addmm_qkv linear_algebra/addmm linear_algebra/gemm
  SOURCES addmm_qkv.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}" "${_hygon_dtk_cublas}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_addmm_qkv)
if(NOT INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
  message(FATAL_ERROR "QKV Addmm requires the gfx936 frontend")
endif()
