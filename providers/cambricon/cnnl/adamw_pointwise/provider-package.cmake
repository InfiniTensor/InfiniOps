include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)

# Keep CNNL-only SDKs and unqualified compiler targets on the original path.
set(_addcdiv_kernel "")
set(_addcdiv_sources "")
if(INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592" AND EXISTS "$ENV{NEUWARE_HOME}/bin/cncc")
  infiniops_cambricon_bang_toolchain(_cncc _arch)
  set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-addcdiv.o")
  infiniops_compile_bang_object("${_obj}" "${_cncc}"
    FLAGS -c "${_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/addcdiv.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/addcdiv.mlu" "${CMAKE_CURRENT_LIST_DIR}/addcdiv.h")
  set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  set(_addcdiv_kernel infiniops_cambricon_addcdiv_kernel)
  set(_addcdiv_sources addcdiv.mlu)
  add_library(${_addcdiv_kernel} STATIC "${_obj}")
  set_target_properties(${_addcdiv_kernel} PROPERTIES LINKER_LANGUAGE CXX)
endif()

infiniops_add_provider_package(NAME cambricon_cnnl_adamw_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/sqrt arithmetic/addcmul_scalar arithmetic/addcdiv_scalar
  SOURCES adamw_pointwise.cc LANGUAGES CXX INCLUDE_DIRS "${_headers}"
  PRIVATE_HEADERS ${_addcdiv_sources} addcdiv.h ../../bang/common/Toolchain.cmake
  LINK_LIBRARIES ${_addcdiv_kernel} InfiniRT::BackendRuntime "${_cnnl}")
if(_addcdiv_kernel)
  target_compile_definitions(infiniops_package_cambricon_cnnl_adamw_pointwise
    PRIVATE INFINIOPS_CAMBRICON_DIRECT_ADDCDIV)
endif()
