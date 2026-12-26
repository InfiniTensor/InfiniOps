include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_div_tensor_cnnl_headers _div_tensor_cnnl)

# Keep standalone CNNL builds usable without the BANG compiler.
set(_div_kernel)
if(EXISTS "$ENV{NEUWARE_HOME}/bin/cncc" AND
   (NOT DEFINED INFINIOPS_CAMBRICON_BANG_ARCH OR INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592"))
  include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
  infiniops_cambricon_bang_toolchain(_div_cncc _div_arch)
  set(_div_obj "${PROJECT_BINARY_DIR}/generated/cambricon-inplace-div.o")
  infiniops_compile_bang_object("${_div_obj}" "${_div_cncc}"
    FLAGS -c "${_div_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/inplace.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/inplace.mlu" "${CMAKE_CURRENT_LIST_DIR}/inplace.h")
  set_source_files_properties("${_div_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  set(_div_kernel infiniops_cambricon_inplace_div)
  add_library(${_div_kernel} STATIC "${_div_obj}")
  set_target_properties(${_div_kernel} PROPERTIES LINKER_LANGUAGE CXX)
endif()
infiniops_add_provider_package(NAME cambricon_cnnl_div_tensor ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/div_tensor
  PRIVATE_HEADERS inplace.h inplace.mlu
  SOURCES div_tensor.cc LANGUAGES CXX INCLUDE_DIRS "${_div_tensor_cnnl_headers}"
  LINK_LIBRARIES ${_div_kernel} InfiniRT::BackendRuntime "${_div_tensor_cnnl}")
get_filename_component(_cnnl_common "${CMAKE_CURRENT_LIST_DIR}/../common" ABSOLUTE)
set_property(TARGET infiniops_package_cambricon_cnnl_div_tensor APPEND PROPERTY INFINIOPS_PROVIDER_SOURCES
  "${_cnnl_common}/runtime.h" "${_cnnl_common}/workspace.h")
if(_div_kernel)
  target_compile_definitions(infiniops_package_cambricon_cnnl_div_tensor PRIVATE
    INFINIOPS_CAMBRICON_INPLACE_DIV=1)
endif()
