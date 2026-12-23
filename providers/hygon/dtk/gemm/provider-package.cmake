if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon GEMM requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
if(NOT EXISTS "${_hygon_dtk_cublas}")
  message(FATAL_ERROR "Hygon GEMM requires the DTK BLAS library: ${_hygon_dtk_cublas}")
endif()
infiniops_add_provider_package(NAME hygon_dtk_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS policy.h submission.h handle_policy.h ../../../common/cuda_style/gemm/layout.h
  REQUIRES_CONTRACTS linear_algebra/gemm SOURCES gemm.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_cublas}")
