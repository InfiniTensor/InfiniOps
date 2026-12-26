include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
find_library(_swiglu_extra NAMES cnnl_extra
  HINTS "$ENV{NEUWARE_HOME}/lib64" "$ENV{NEUWARE_HOME}/lib" NO_DEFAULT_PATH REQUIRED)

# This package is qualified only with the packed, gate-first API below.
function(_swiglu_verify file expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
  file(SHA256 "${file}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Unqualified CNNL SwiGLU dependency: ${file} (${actual})")
  endif()
  message(STATUS "CNNL SwiGLU SHA256 ${actual}  ${file}")
endfunction()
_swiglu_verify("${_headers}/cnnl.h" b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20)
_swiglu_verify("${_headers}/cnnl_extra.h" 873c8c85892ce411c1c2c4c6d437074fe9cbe190b127e5e2740db3e4b93c09a6)
_swiglu_verify("${_cnnl}" cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b)
_swiglu_verify("${_swiglu_extra}" 8157d62cda2d882d9e17e14a8638fcf6dc4a0445520c8a412fa62e8d293d2f08)

infiniops_add_provider_package(NAME cambricon_cnnl_silu_and_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/silu_and_mul
  SOURCES swiglu.cc LANGUAGES CXX INCLUDE_DIRS "${_headers}"
  PRIVATE_HEADERS ../common/runtime.h ../common/Runtime.cmake
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_cnnl}" "${_swiglu_extra}")
