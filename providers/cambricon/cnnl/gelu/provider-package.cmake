include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_gelu_include _gelu_cnnl)
# Verify the development files at configure time and the defining ELF at
# final link, including consumers assembled against an installed ProviderSDK.
function(_gelu_verify_cnnl path expected)
  if(NOT IS_ABSOLUTE "${path}" OR NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
    message(FATAL_ERROR "CNNL GELU requires an absolute CNNL 2.2.14 input: ${path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "CNNL GELU SHA256 mismatch for ${path}: ${actual}")
  endif()
endfunction()
set(_gelu_cnnl_sha cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b)
_gelu_verify_cnnl("${_gelu_include}/cnnl.h" b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20)
_gelu_verify_cnnl("${_gelu_cnnl}" "${_gelu_cnnl_sha}")
option(INFINIOPS_CAMBRICON_CNNL_GELU_AUTO
  "Prefer CNNL for dense BF16 GELU over the existing Cambricon default" OFF)
infiniops_add_provider_package(NAME cambricon_cnnl_gelu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gelu
  PRIVATE_HEADERS ../common/runtime.h ../common/workspace.h ../common/Runtime.cmake
  SOURCES gelu.cc LANGUAGES CXX INCLUDE_DIRS "${_gelu_include}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_gelu_cnnl}")
foreach(_gelu_symbol IN ITEMS cnnlActivationForward cnnlCastDataType cnnlSetQueue)
  set_property(TARGET infiniops_package_cambricon_cnnl_gelu APPEND PROPERTY
    INFINIOPS_LOCKED_LINK_INPUTS "${_gelu_cnnl_sha}  ${_gelu_symbol}  ${_gelu_cnnl}")
endforeach()
if(INFINIOPS_CAMBRICON_CNNL_GELU_AUTO)
  target_compile_definitions(infiniops_package_cambricon_cnnl_gelu PRIVATE
    INFINIOPS_CAMBRICON_CNNL_GELU_AUTO=1)
endif()

option(INFINIOPS_CAMBRICON_CNNL_GELU_SWITCH
  "Allow explicit INFINIOPS_CAMBRICON_ORDERED_GELU=cnnl at registry creation" OFF)
if(INFINIOPS_CAMBRICON_CNNL_GELU_SWITCH)
  if(INFINIOPS_CAMBRICON_CNNL_GELU_AUTO OR NOT INFINIOPS_CAMBRICON_ORDERED_GELU_SWITCH)
    message(FATAL_ERROR "Explicit CNNL GELU requires the ordered selector and CNNL auto disabled")
  endif()
  target_compile_definitions(infiniops_package_cambricon_cnnl_gelu PRIVATE
    INFINIOPS_CAMBRICON_CNNL_GELU_SWITCH=1)
endif()
