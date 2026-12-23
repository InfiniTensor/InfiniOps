include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_trig_cnnl_headers _trig_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_trigonometric ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/sin arithmetic/cos
  SOURCES trigonometric.cc LANGUAGES CXX INCLUDE_DIRS "${_trig_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_trig_cnnl}")
get_filename_component(_cnnl_common "${CMAKE_CURRENT_LIST_DIR}/../common" ABSOLUTE)
set_property(TARGET infiniops_package_cambricon_cnnl_trigonometric APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${_cnnl_common}/runtime.h")
