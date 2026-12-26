if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX GEMM requires the MACA InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")
if(METAX_LINKED_SDK_ROOT)
  set(_metax_gemm_root "${METAX_LINKED_SDK_ROOT}")
elseif(InfiniRT_METAX_ROOT)
  set(_metax_gemm_root "${InfiniRT_METAX_ROOT}")
else()
  set(_metax_gemm_root "/opt/maca")
endif()
infiniops_verify_maca_sdk("${_metax_gemm_root}")
set(_metax_gemm_mcblas "${_metax_gemm_root}/lib/libmcblas.so")
if(NOT EXISTS "${_metax_gemm_mcblas}")
  message(FATAL_ERROR "MetaX GEMM requires the mcBLAS library: ${_metax_gemm_mcblas}")
endif()

infiniops_add_provider_package(NAME metax_maca_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS worker_retirement.h vision_pv.h submission.h transposed_fp32.h ../common/primary_handle.h ../../../common/cuda_style/gemm/layout.h
  REQUIRES_CONTRACTS linear_algebra/gemm SOURCES gemm.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_gemm_root}/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_metax_gemm_mcblas}")
target_compile_options(infiniops_package_metax_maca_gemm PRIVATE -x maca -std=c++17)

option(INFINIOPS_METAX_INTERLEAVED_DV "Enable C500 FP32 GEMM for interleaved vision gradients" OFF)
if(INFINIOPS_METAX_INTERLEAVED_DV)
  target_compile_definitions(infiniops_package_metax_maca_gemm PRIVATE INFINIOPS_METAX_INTERLEAVED_DV=1)
endif()

option(INFINIOPS_METAX_RETIRE_GEMM_WORKERS "Retire GEMM worker handles before MACA shutdown" OFF)
if(INFINIOPS_METAX_RETIRE_GEMM_WORKERS)
  target_compile_definitions(infiniops_package_metax_maca_gemm PRIVATE INFINIOPS_METAX_RETIRE_GEMM_WORKERS=1)
endif()
