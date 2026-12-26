include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_layer_norm_backward_cnnl_headers _layer_norm_backward_cnnl)

# Keep standalone CNNL builds usable without the BANG compiler.
set(_lnb_kernel)
if(EXISTS "$ENV{NEUWARE_HOME}/bin/cncc" AND
   (NOT DEFINED INFINIOPS_CAMBRICON_BANG_ARCH OR INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592"))
  include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
  infiniops_cambricon_bang_toolchain(_lnb_cncc _lnb_arch)
  set(_lnb_obj "${PROJECT_BINARY_DIR}/generated/cambricon-layer-norm-parameters.o")
  infiniops_compile_bang_object("${_lnb_obj}" "${_lnb_cncc}"
    FLAGS -c "${_lnb_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/parameters.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/parameters.mlu" "${CMAKE_CURRENT_LIST_DIR}/parameters.h")
  set_source_files_properties("${_lnb_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  set(_lnb_kernel infiniops_cambricon_layer_norm_parameters)
  add_library(${_lnb_kernel} STATIC "${_lnb_obj}")
  set_target_properties(${_lnb_kernel} PROPERTIES LINKER_LANGUAGE CXX)
endif()
infiniops_add_provider_package(NAME cambricon_cnnl_layer_norm_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/layer_norm_backward
  PRIVATE_HEADERS parameters.h parameters.mlu
  SOURCES layer_norm_backward.cc LANGUAGES CXX INCLUDE_DIRS "${_layer_norm_backward_cnnl_headers}"
  LINK_LIBRARIES ${_lnb_kernel} InfiniRT::BackendRuntime "${_layer_norm_backward_cnnl}")
get_filename_component(_cnnl_common "${CMAKE_CURRENT_LIST_DIR}/../common" ABSOLUTE)
set_property(TARGET infiniops_package_cambricon_cnnl_layer_norm_backward APPEND PROPERTY INFINIOPS_PROVIDER_SOURCES
  "${_cnnl_common}/runtime.h" "${_cnnl_common}/workspace.h")
if(_lnb_kernel)
  target_compile_definitions(infiniops_package_cambricon_cnnl_layer_norm_backward PRIVATE
    INFINIOPS_CAMBRICON_LN_PARAMETERS=1)
endif()
