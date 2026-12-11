include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_gemm_cnnl_headers _gemm_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS linear_algebra/gemm
  SOURCES gemm.cc LANGUAGES CXX INCLUDE_DIRS "${_gemm_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_gemm_cnnl}")
