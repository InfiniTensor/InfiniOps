include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)

# Qualification covers the precise gamma and saved-statistics behavior of this build.
function(_rms_stats_verify file expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
  file(SHA256 "${file}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Unqualified CNNL RMSNorm dependency: ${file} (${actual})")
  endif()
  message(STATUS "CNNL RMSNorm SHA256 ${actual}  ${file}")
endfunction()
_rms_stats_verify("${_headers}/cnnl.h" b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20)
_rms_stats_verify("${_cnnl}" cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b)

infiniops_add_provider_package(NAME cambricon_cnnl_rms_norm_with_stats ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm_with_stats
  SOURCES forward.cc LANGUAGES CXX INCLUDE_DIRS "${_headers}"
  PRIVATE_HEADERS ../common/runtime.h ../common/workspace.h ../common/Runtime.cmake
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_cnnl}")

# Require the qualified CNNL to define the entry points at final ELF link.
set_property(TARGET infiniops_package_cambricon_cnnl_rms_norm_with_stats APPEND PROPERTY
  INFINIOPS_LOCKED_LINK_INPUTS
    "cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b  cnnlRmsNormForward_v2  ${_cnnl}"
    "cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b  cnnlOpTensor  ${_cnnl}")
