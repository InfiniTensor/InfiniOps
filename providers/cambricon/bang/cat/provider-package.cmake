include("${CMAKE_CURRENT_LIST_DIR}/../common/Toolchain.cmake")
infiniops_cambricon_bang_toolchain(_cncc _arch)
option(INFINIOPS_CAMBRICON_CAT_HEADS "Enable the paired BF16 head copy on mtp_592" OFF)
set(_rows8)
if(INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592")
  set(_rows8 -DINFINIOPS_CAMBRICON_CAT_ROWS8)
  if(INFINIOPS_CAMBRICON_CAT_HEADS)
    list(APPEND _rows8 -DINFINIOPS_CAMBRICON_CAT_HEADS)
  endif()
endif()
set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-cat-copy.o")
infiniops_compile_bang_object("${_obj}" "${_cncc}"
  FLAGS ${_rows8} -c "${_arch}" -O3 -fPIC -std=c++17
            "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/rows.h")
set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_cat_kernel STATIC "${_obj}")
set_target_properties(infiniops_cambricon_cat_kernel PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(
    NAME cambricon_bang_cat ROOT "${CMAKE_CURRENT_LIST_DIR}"
    REQUIRES_CONTRACTS movement/cat SOURCES cat.cc LANGUAGES CXX
    PRIVATE_HEADERS rows.h ../../../common/copy/contiguous_cat.h ../../../common/copy/transfer.h
    LINK_LIBRARIES infiniops_cambricon_cat_kernel InfiniRT::BackendRuntime)
set_property(TARGET infiniops_package_cambricon_bang_cat APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu")
if(_rows8)
  target_compile_definitions(infiniops_package_cambricon_bang_cat PRIVATE ${_rows8})
endif()
