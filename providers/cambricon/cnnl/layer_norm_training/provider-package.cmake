include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_ln_headers _ln_cnnl)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_ln_headers}/cnnl.h" "${_ln_cnnl}")
file(SHA256 "${_ln_headers}/cnnl.h" _ln_header_sha)
file(SHA256 "${_ln_cnnl}" _ln_lib_sha)
if(NOT _ln_header_sha STREQUAL "b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20"
   OR NOT _ln_lib_sha STREQUAL "cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b")
  message(FATAL_ERROR "CNNL LayerNormTraining requires the qualified CNNL 2.2.14 header and library")
endif()
option(INFINIOPS_CAMBRICON_CNNL_LN_AUTO "Prefer two-pass CNNL on qualified BF16 training rows" OFF)
infiniops_add_provider_package(NAME cambricon_cnnl_layer_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/layer_norm_training
  PRIVATE_HEADERS ../common/runtime.h ../common/workspace.h ../common/Runtime.cmake
  SOURCES forward.cc LANGUAGES CXX INCLUDE_DIRS "${_ln_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_ln_cnnl}")
if(INFINIOPS_CAMBRICON_CNNL_LN_AUTO)
  target_compile_definitions(infiniops_package_cambricon_cnnl_layer_norm_training PRIVATE
    INFINIOPS_CAMBRICON_CNNL_LN_AUTO=1)
endif()

# Require the qualified CNNL to define the entry points at final ELF link.
set_property(TARGET infiniops_package_cambricon_cnnl_layer_norm_training APPEND PROPERTY
  INFINIOPS_LOCKED_LINK_INPUTS
    "cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b  cnnlLayerNormForward_v2  ${_ln_cnnl}")
