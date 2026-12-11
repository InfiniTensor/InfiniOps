include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_adamw_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/sqrt arithmetic/addcmul_scalar arithmetic/addcdiv_scalar
  SOURCES adamw_pointwise.cc LANGUAGES CXX INCLUDE_DIRS "${_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_cnnl}")
