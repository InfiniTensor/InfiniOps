include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_softmax_cnnl_headers _softmax_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/softmax
  SOURCES softmax.cc LANGUAGES CXX INCLUDE_DIRS "${_softmax_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_softmax_cnnl}")
