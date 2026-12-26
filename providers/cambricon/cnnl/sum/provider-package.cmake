include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_sum_cnnl_headers _sum_cnnl)

set(_sum_strided_flags)
option(INFINIOPS_CAMBRICON_STRIDED_REDUCE "Build the qualified explicit CNNL strided Sum variant" OFF)
if(INFINIOPS_CAMBRICON_STRIDED_REDUCE)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_sum_cnnl_headers}/cnnl.h" "${_sum_cnnl}")
  file(SHA256 "${_sum_cnnl_headers}/cnnl.h" _sum_header_hash)
  file(SHA256 "${_sum_cnnl}" _sum_library_hash)
  if(NOT _sum_header_hash STREQUAL "b5113158e8cea0fc455b12c70d6ab5426536d41b8983fa7074f0583d4913eb20" OR
     NOT _sum_library_hash STREQUAL "cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b")
    message(FATAL_ERROR "Unqualified CNNL header or library for strided Sum")
  endif()
  set(_sum_strided_flags -DINFINIOPS_CAMBRICON_STRIDED_REDUCE=1)
endif()

# Keep standalone CNNL builds usable without the BANG compiler.
set(_sum_kernel)
if(EXISTS "$ENV{NEUWARE_HOME}/bin/cncc" AND
   (NOT DEFINED INFINIOPS_CAMBRICON_BANG_ARCH OR INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592"))
  include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
  infiniops_cambricon_bang_toolchain(_sum_cncc _sum_arch)
  set(_sum_obj "${PROJECT_BINARY_DIR}/generated/cambricon-small-axis-sum.o")
  infiniops_compile_bang_object("${_sum_obj}" "${_sum_cncc}"
    FLAGS -c "${_sum_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/small_axis.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/small_axis.mlu" "${CMAKE_CURRENT_LIST_DIR}/small_axis.h")
  set(_column_obj "${PROJECT_BINARY_DIR}/generated/cambricon-column-sum.o")
  infiniops_compile_bang_object("${_column_obj}" "${_sum_cncc}"
    FLAGS -c "${_sum_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/columns.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/columns.mlu" "${CMAKE_CURRENT_LIST_DIR}/columns.h")
  set(_transpose_obj "${PROJECT_BINARY_DIR}/generated/cambricon-transposed-sum.o")
  infiniops_compile_bang_object("${_transpose_obj}" "${_sum_cncc}"
    FLAGS -c "${_sum_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          ${_sum_strided_flags} "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/transpose.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/transpose.mlu" "${CMAKE_CURRENT_LIST_DIR}/columns.h")
  set_source_files_properties("${_sum_obj}" "${_column_obj}" "${_transpose_obj}"
    PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  set(_sum_kernel infiniops_cambricon_small_axis_sum)
  add_library(${_sum_kernel} STATIC "${_sum_obj}" "${_column_obj}" "${_transpose_obj}")
  set_target_properties(${_sum_kernel} PROPERTIES LINKER_LANGUAGE CXX)
endif()
infiniops_add_provider_package(NAME cambricon_cnnl_sum ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/sum
  PRIVATE_HEADERS small_axis.h small_axis.mlu columns.h columns.mlu transpose.mlu
  SOURCES sum.cc LANGUAGES CXX INCLUDE_DIRS "${_sum_cnnl_headers}"
  LINK_LIBRARIES ${_sum_kernel} InfiniRT::BackendRuntime "${_sum_cnnl}")
if(_sum_kernel)
  target_compile_definitions(infiniops_package_cambricon_cnnl_sum PRIVATE
    INFINIOPS_CAMBRICON_SMALL_AXIS_SUM=1)
endif()
if(INFINIOPS_CAMBRICON_STRIDED_REDUCE)
  target_compile_definitions(infiniops_package_cambricon_cnnl_sum PRIVATE
    INFINIOPS_CAMBRICON_STRIDED_REDUCE=1)
endif()

# Require the qualified CNNL to define the entry points at final ELF link.
if(INFINIOPS_CAMBRICON_STRIDED_REDUCE)
  set_property(TARGET infiniops_package_cambricon_cnnl_sum APPEND PROPERTY
    INFINIOPS_LOCKED_LINK_INPUTS
      "cc7c1a878a936c167e612c09162926b37e17ffc592b38cb8c60ce1aea4abf93b  cnnlReduce_v2  ${_sum_cnnl}")
endif()

option(INFINIOPS_CAMBRICON_ONLINE_TILED_SUM "Allow online selection of verified BF16 tiled Sum" OFF)
if(INFINIOPS_CAMBRICON_ONLINE_TILED_SUM)
  if(NOT INFINIOPS_CAMBRICON_STRIDED_REDUCE OR NOT _sum_kernel)
    message(FATAL_ERROR "Online tiled Sum requires INFINIOPS_CAMBRICON_STRIDED_REDUCE and mtp_592 cncc")
  endif()
  target_compile_definitions(infiniops_package_cambricon_cnnl_sum PRIVATE
    INFINIOPS_CAMBRICON_ONLINE_TILED_SUM=1)
endif()
