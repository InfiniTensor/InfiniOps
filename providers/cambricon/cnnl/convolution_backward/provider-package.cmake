include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_convolution_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/convolution_backward SOURCES convolution_backward.cc LANGUAGES CXX
  INCLUDE_DIRS "${_headers}" LINK_LIBRARIES InfiniRT::BackendRuntime "${_cnnl}")
