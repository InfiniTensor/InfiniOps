include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_sum_cnnl_headers _sum_cnnl)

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
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/transpose.mlu"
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
