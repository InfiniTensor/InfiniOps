include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_div_tensor_cnnl_headers _div_tensor_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_div_tensor ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/div_tensor
  SOURCES div_tensor.cc LANGUAGES CXX INCLUDE_DIRS "${_div_tensor_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_div_tensor_cnnl}")
get_filename_component(_cnnl_common "${CMAKE_CURRENT_LIST_DIR}/../common" ABSOLUTE)
set_property(TARGET infiniops_package_cambricon_cnnl_div_tensor APPEND PROPERTY INFINIOPS_PROVIDER_SOURCES
  "${_cnnl_common}/runtime.h" "${_cnnl_common}/workspace.h")
