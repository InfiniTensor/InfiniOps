include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_cast_cnnl_headers _cast_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_cast ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS conversion/cast
  SOURCES cast.cc LANGUAGES CXX INCLUDE_DIRS "${_cast_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_cast_cnnl}")
