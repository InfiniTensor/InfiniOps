include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
infiniops_resolve_cambricon_cnnl(_safe_include _safe_cnnl)
infiniops_cambricon_bang_toolchain(_safe_cncc _safe_arch)
file(SHA256 "${_safe_include}/cnnl.h" _safe_header_sha)
file(SHA256 "${_safe_cnnl}" _safe_lib_sha)
if(NOT _safe_header_sha STREQUAL "b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20" OR
   NOT _safe_lib_sha STREQUAL "cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b")
  message(FATAL_ERROR "SafeSoftmax requires the qualified CNNL 2.2.14 header and library")
endif()
set(_safe_obj "${PROJECT_BINARY_DIR}/generated/cambricon-safe-softmax.o")
infiniops_compile_bang_object("${_safe_obj}" "${_safe_cncc}"
  FLAGS -c "${_safe_arch}" -O3 -fPIC -Wall -Werror -std=c++17
        "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/repair.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/repair.mlu" "${CMAKE_CURRENT_LIST_DIR}/repair.h")
set_source_files_properties("${_safe_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_safe_repair STATIC "${_safe_obj}")
set_target_properties(infiniops_cambricon_safe_repair PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(NAME cambricon_cnnl_safe_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/safe_softmax
  PRIVATE_HEADERS repair.h repair.mlu ../softmax/submission.h ../common/runtime.h
                  ../common/Runtime.cmake ../../bang/common/Toolchain.cmake
  SOURCES safe_softmax.cc LANGUAGES CXX INCLUDE_DIRS "${_safe_include}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_safe_cnnl}" infiniops_cambricon_safe_repair)
