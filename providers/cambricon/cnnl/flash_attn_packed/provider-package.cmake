# Optional domain extensions for the packed forward and backward primaries.
include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
find_library(_packed_flash_extra NAMES cnnl_extra
  HINTS "$ENV{NEUWARE_HOME}/lib64" "$ENV{NEUWARE_HOME}/lib" NO_DEFAULT_PATH REQUIRED)

# This package is qualified only with the packed forward and backward APIs below.
function(_packed_flash_verify file expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
  file(SHA256 "${file}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Unqualified CNNL packed attention dependency: ${file} (${actual})")
  endif()
  message(STATUS "CNNL packed attention SHA256 ${actual}  ${file}")
endfunction()
_packed_flash_verify("${_headers}/cnnl.h" b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20)
_packed_flash_verify("${_headers}/cnnl_extra.h" 873c8c85892ce411c1c2c4c6d437074fe9cbe190b127e5e2740db3e4b93c09a6)
_packed_flash_verify("${_cnnl}" cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b)
_packed_flash_verify("${_packed_flash_extra}" 8157d62cda2d882d9e17e14a8638fcf6dc4a0445520c8a412fa62e8d293d2f08)

include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
infiniops_cambricon_bang_toolchain(_cncc _arch)
set(_lse_obj "${PROJECT_BINARY_DIR}/generated/cambricon-packed-lse.o")
infiniops_compile_bang_object("${_lse_obj}" "${_cncc}"
  FLAGS -c "${_arch}" -O3 -fPIC -Wall -Werror -std=c++17
        "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/lse.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/lse.mlu" "${CMAKE_CURRENT_LIST_DIR}/lse.h")
set_source_files_properties("${_lse_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_packed_lse STATIC "${_lse_obj}")
set_target_properties(infiniops_cambricon_packed_lse PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(NAME cambricon_cnnl_flash_attn_packed ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/flash_attn_varlen_func attention/flash_attn_varlen_backward
  PRIVATE_HEADERS ../common/Runtime.cmake lse.h lse.mlu ../../bang/common/Toolchain.cmake ../common/runtime.h ../common/workspace.h
  SOURCES provider.cc LANGUAGES CXX INCLUDE_DIRS "${_headers}"
  LINK_LIBRARIES infiniops_cambricon_packed_lse InfiniRT::BackendRuntime "${_cnnl}" "${_packed_flash_extra}")

option(INFINIOPS_CAMBRICON_BATCHED_PACKED_BACKWARD
  "Build the explicit equal-length packed CNNL attention backward variant" OFF)
if(INFINIOPS_CAMBRICON_BATCHED_PACKED_BACKWARD)
  target_compile_definitions(infiniops_package_cambricon_cnnl_flash_attn_packed
    PRIVATE INFINIOPS_CAMBRICON_BATCHED_PACKED_BACKWARD)
endif()
