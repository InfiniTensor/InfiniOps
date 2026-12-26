include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
infiniops_cambricon_bang_toolchain(_cncc _arch)
set(_embedding_flags)
if(INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592")
  list(APPEND _embedding_flags -DINFINIOPS_CAMBRICON_COMPACT_EMBEDDING=1)
endif()
set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-embedding-indices.o")
infiniops_compile_bang_object("${_obj}" "${_cncc}"
  FLAGS -c "${_arch}" ${_embedding_flags} -O3 -fPIC -Wall -Werror -std=c++17
        "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/indices.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/indices.mlu" "${CMAKE_CURRENT_LIST_DIR}/indices.h")
set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_embedding_indices_kernel STATIC "${_obj}")
set_target_properties(infiniops_cambricon_embedding_indices_kernel PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(
  NAME cambricon_cnnl_embedding_dense_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS indexing/embedding_dense_backward
  SOURCES provider.cc LANGUAGES CXX INCLUDE_DIRS "${_headers}"
  LINK_LIBRARIES infiniops_cambricon_embedding_indices_kernel InfiniRT::BackendRuntime "${_cnnl}")
get_filename_component(_common "${CMAKE_CURRENT_LIST_DIR}/../common" ABSOLUTE)
set_property(TARGET infiniops_package_cambricon_cnnl_embedding_dense_backward APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${_common}/runtime.h" "${_common}/workspace.h"
  "${CMAKE_CURRENT_LIST_DIR}/indices.h" "${CMAKE_CURRENT_LIST_DIR}/indices.mlu")
if(_embedding_flags)
  target_compile_definitions(infiniops_package_cambricon_cnnl_embedding_dense_backward PRIVATE
    INFINIOPS_CAMBRICON_COMPACT_EMBEDDING=1)
endif()
