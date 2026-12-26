include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
infiniops_resolve_cambricon_cnnl(_gb_headers _gb_cnnl)
function(_gelu_backward_check file digest)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
  file(SHA256 "${file}" actual)
  if(NOT actual STREQUAL digest)
    message(FATAL_ERROR "Unqualified CNNL GELU backward input: ${file} (${actual})")
  endif()
  message(STATUS "CNNL GELU backward SHA256 ${actual}  ${file}")
endfunction()
set(_gb_sha cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b)
_gelu_backward_check("${_gb_headers}/cnnl.h" b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20)
_gelu_backward_check("${_gb_cnnl}" "${_gb_sha}")
if(NOT INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592")
  message(FATAL_ERROR "CNNL GELU backward requires the qualified mtp_592 target")
endif()
infiniops_cambricon_bang_toolchain(_gb_cncc _gb_arch)
set(_gb_obj "${PROJECT_BINARY_DIR}/generated/cambricon-gelu-backward-guard.o")
infiniops_compile_bang_object("${_gb_obj}" "${_gb_cncc}"
  FLAGS -c "${_gb_arch}" -O3 -fPIC -Wall -Werror -std=c++17
        "-I${_gb_headers}" "${CMAKE_CURRENT_LIST_DIR}/guard.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/guard.mlu" "${CMAKE_CURRENT_LIST_DIR}/guard.h")
set_source_files_properties("${_gb_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_gelu_backward_guard STATIC "${_gb_obj}")
set_target_properties(infiniops_cambricon_gelu_backward_guard PROPERTIES LINKER_LANGUAGE CXX)
option(INFINIOPS_CAMBRICON_CNNL_GELU_BACKWARD_AUTO "Opt in to CNNL GELU backward selection" OFF)
infiniops_add_provider_package(NAME cambricon_cnnl_gelu_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gelu_backward
  PRIVATE_HEADERS guard.h guard.mlu ../common/runtime.h ../common/workspace.h
    ../common/Runtime.cmake ../../bang/common/Toolchain.cmake
  SOURCES gelu_backward.cc LANGUAGES CXX INCLUDE_DIRS "${_gb_headers}"
  LINK_LIBRARIES infiniops_cambricon_gelu_backward_guard InfiniRT::BackendRuntime "${_gb_cnnl}")
set_property(TARGET infiniops_package_cambricon_cnnl_gelu_backward APPEND PROPERTY
  INFINIOPS_LOCKED_LINK_INPUTS "${_gb_sha}  cnnlActivationBackward  ${_gb_cnnl}")
if(INFINIOPS_CAMBRICON_CNNL_GELU_BACKWARD_AUTO)
  target_compile_definitions(infiniops_package_cambricon_cnnl_gelu_backward PRIVATE
    INFINIOPS_CAMBRICON_CNNL_GELU_BACKWARD_AUTO=1)
endif()
