include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_softmax_backward_cnnl_headers _softmax_backward_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_softmax_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/softmax_backward
  SOURCES softmax_backward.cc LANGUAGES CXX INCLUDE_DIRS "${_softmax_backward_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_softmax_backward_cnnl}")
get_filename_component(_cnnl_common "${CMAKE_CURRENT_LIST_DIR}/../common" ABSOLUTE)
set_property(TARGET infiniops_package_cambricon_cnnl_softmax_backward APPEND PROPERTY INFINIOPS_PROVIDER_SOURCES
  "${_cnnl_common}/runtime.h")
