include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_gemm_cnnl_headers _gemm_cnnl)
option(INFINIOPS_CAMBRICON_GEMM_FULL_FP32
  "Enable the qualified CNNL FP32-compute, TF32-disabled GEMM policy" OFF)
infiniops_add_provider_package(NAME cambricon_cnnl_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS linear_algebra/gemm
  SOURCES gemm.cc LANGUAGES CXX INCLUDE_DIRS "${_gemm_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_gemm_cnnl}")
if(INFINIOPS_CAMBRICON_GEMM_FULL_FP32)
  target_compile_definitions(infiniops_package_cambricon_cnnl_gemm
    PRIVATE INFINIOPS_CAMBRICON_GEMM_FULL_FP32)
endif()
