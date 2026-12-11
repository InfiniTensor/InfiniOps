include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_mse_cnnl_headers _mse_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_mse ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS loss/mse
  SOURCES mse.cc LANGUAGES CXX INCLUDE_DIRS "${_mse_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_mse_cnnl}")
