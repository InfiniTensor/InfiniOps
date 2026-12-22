include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_arange ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS creation/arange SOURCES arange.cc LANGUAGES CXX
  INCLUDE_DIRS "${_headers}" LINK_LIBRARIES InfiniRT::BackendRuntime "${_cnnl}")
