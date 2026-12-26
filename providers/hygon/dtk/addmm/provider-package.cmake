if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Addmm requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
if(NOT EXISTS "${_hygon_dtk_cublas}")
  message(FATAL_ERROR "Hygon Addmm requires the DTK BLAS library: ${_hygon_dtk_cublas}")
endif()
infiniops_add_provider_package(NAME hygon_dtk_addmm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS vision.cuh ../../../common/workspace.h ../../../common/cuda_style/addmm/layout.cuh
    ../../../common/cuda_style/gemm/layout.h ../gemm/handle_policy.h ../gemm/submission.h
  REQUIRES_CONTRACTS linear_algebra/addmm linear_algebra/gemm
  SOURCES addmm.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}" "${_hygon_dtk_cublas}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_addmm)
target_compile_definitions(infiniops_package_hygon_dtk_addmm PRIVATE WITH_HYGON=1)
if(INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
  target_compile_definitions(infiniops_package_hygon_dtk_addmm PRIVATE INFINIOPS_ADDMM_GFX936)
endif()

option(INFINIOPS_HYGON_ADDMM_SQUARE
  "Enable fused bias on qualified square BF16 vision weights (gfx936)" OFF)
if(INFINIOPS_HYGON_ADDMM_SQUARE)
  if(NOT INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
    message(FATAL_ERROR "Square BF16 Addmm requires gfx936")
  endif()
  target_compile_definitions(infiniops_package_hygon_dtk_addmm PRIVATE INFINIOPS_ADDMM_SQUARE)
  set_property(TARGET infiniops_package_hygon_dtk_addmm APPEND PROPERTY
    INFINIOPS_PRIVATE_HEADERS provider-package.cmake)
endif()
