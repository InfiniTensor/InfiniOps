include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_masked_fill_scalar_cnnl_headers _masked_fill_scalar_cnnl)
infiniops_add_provider_package(NAME cambricon_cnnl_masked_fill_scalar ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/masked_fill_scalar
  SOURCES masked_fill_scalar.cc LANGUAGES CXX INCLUDE_DIRS "${_masked_fill_scalar_cnnl_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_masked_fill_scalar_cnnl}")
get_filename_component(_cnnl_common "${CMAKE_CURRENT_LIST_DIR}/../common" ABSOLUTE)
set_property(TARGET infiniops_package_cambricon_cnnl_masked_fill_scalar APPEND PROPERTY INFINIOPS_PROVIDER_SOURCES
  "${_cnnl_common}/runtime.h" "${_cnnl_common}/workspace.h")

# Keep the standalone CNNL package usable with a runtime-only SDK.
if(EXISTS "$ENV{NEUWARE_HOME}/bin/cncc")
  include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
  infiniops_cambricon_bang_toolchain(_cncc _arch)
  set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-masked-zero-rows.o")
  infiniops_compile_bang_object("${_obj}" "${_cncc}"
    FLAGS -c "${_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/zero_rows.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/zero_rows.mlu" "${CMAKE_CURRENT_LIST_DIR}/zero_rows.h")
  set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_library(infiniops_cambricon_masked_zero_rows STATIC "${_obj}")
  set_target_properties(infiniops_cambricon_masked_zero_rows PROPERTIES LINKER_LANGUAGE CXX)
  target_link_libraries(infiniops_package_cambricon_cnnl_masked_fill_scalar PRIVATE infiniops_cambricon_masked_zero_rows)
  target_compile_definitions(infiniops_package_cambricon_cnnl_masked_fill_scalar PRIVATE INFINIOPS_MASKED_ZERO_ROWS)
  set_property(TARGET infiniops_package_cambricon_cnnl_masked_fill_scalar APPEND PROPERTY
    INFINIOPS_PROVIDER_SOURCES "${CMAKE_CURRENT_LIST_DIR}/zero_rows.h" "${CMAKE_CURRENT_LIST_DIR}/zero_rows.mlu")
endif()
