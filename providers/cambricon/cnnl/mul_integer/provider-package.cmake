include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_mul_cnnl_headers _mul_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_mul_integer ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/mul_integer
  SOURCES mul_integer.cc LANGUAGES CXX INCLUDE_DIRS "${_mul_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_mul_cnnl}")
get_filename_component(_cnnl_common "${CMAKE_CURRENT_LIST_DIR}/../common" ABSOLUTE)
set_property(TARGET infiniops_package_cambricon_cnnl_mul_integer APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${_cnnl_common}/runtime.h" "${_cnnl_common}/workspace.h")
