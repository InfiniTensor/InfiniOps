include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_gelu_include _gelu_cnnl)
file(SHA256 "${_gelu_include}/cnnl.h" _gelu_header_sha)
if(NOT _gelu_header_sha STREQUAL "b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20")
  message(FATAL_ERROR "CNNL GELU requires the qualified CNNL 2.2.14 header")
endif()
option(INFINIOPS_CAMBRICON_CNNL_GELU_AUTO
  "Prefer CNNL for dense BF16 GELU over the existing Cambricon default" OFF)
infiniops_add_provider_package(NAME cambricon_cnnl_gelu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gelu
  PRIVATE_HEADERS ../common/runtime.h ../common/workspace.h ../common/Runtime.cmake
  SOURCES gelu.cc LANGUAGES CXX INCLUDE_DIRS "${_gelu_include}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_gelu_cnnl}")
if(INFINIOPS_CAMBRICON_CNNL_GELU_AUTO)
  target_compile_definitions(infiniops_package_cambricon_cnnl_gelu PRIVATE
    INFINIOPS_CAMBRICON_CNNL_GELU_AUTO=1)
endif()
