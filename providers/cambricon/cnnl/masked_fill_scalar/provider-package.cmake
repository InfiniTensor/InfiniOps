include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_masked_fill_scalar_cnnl_headers _masked_fill_scalar_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_masked_fill_scalar ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/masked_fill_scalar
  SOURCES masked_fill_scalar.cc LANGUAGES CXX INCLUDE_DIRS "${_masked_fill_scalar_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_masked_fill_scalar_cnnl}")
get_filename_component(_cnnl_common "${CMAKE_CURRENT_LIST_DIR}/../common" ABSOLUTE)
set_property(TARGET infiniops_package_cambricon_cnnl_masked_fill_scalar APPEND PROPERTY INFINIOPS_PROVIDER_SOURCES
  "${_cnnl_common}/runtime.h" "${_cnnl_common}/workspace.h")
