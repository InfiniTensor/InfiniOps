include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_copy_cnnl_headers _copy_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_copy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/copy
  PRIVATE_HEADERS ../../../common/copy/direct_copy.h ../../../common/copy/transfer.h
    submission.h ../common/runtime.h ../common/workspace.h
  SOURCES copy.cc LANGUAGES CXX INCLUDE_DIRS "${_copy_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_copy_cnnl}")

# Keep the standalone CNNL package usable with a runtime-only SDK.
if(EXISTS "$ENV{NEUWARE_HOME}/bin/cncc")
  include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
  infiniops_cambricon_bang_toolchain(_cncc _arch)
  set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-copy-tiles.o")
  infiniops_compile_bang_object("${_obj}" "${_cncc}"
    FLAGS -c "${_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/tiles.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/tiles.mlu" "${CMAKE_CURRENT_LIST_DIR}/tiles.h")
  set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_library(infiniops_cambricon_copy_tiles STATIC "${_obj}")
  set_target_properties(infiniops_cambricon_copy_tiles PROPERTIES LINKER_LANGUAGE CXX)
  target_link_libraries(infiniops_package_cambricon_cnnl_copy PRIVATE infiniops_cambricon_copy_tiles)
  target_compile_definitions(infiniops_package_cambricon_cnnl_copy PRIVATE INFINIOPS_COPY_TILES)
  set_property(TARGET infiniops_package_cambricon_cnnl_copy APPEND PROPERTY
    INFINIOPS_PROVIDER_SOURCES "${CMAKE_CURRENT_LIST_DIR}/tiles.h" "${CMAKE_CURRENT_LIST_DIR}/tiles.mlu")
endif()
