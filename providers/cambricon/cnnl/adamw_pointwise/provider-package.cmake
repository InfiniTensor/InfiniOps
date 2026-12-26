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

# Keep standalone CNNL builds usable without the BANG compiler.
set(_sqrt_kernel)
if(EXISTS "$ENV{NEUWARE_HOME}/bin/cncc" AND
   (NOT DEFINED INFINIOPS_CAMBRICON_BANG_ARCH OR INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592"))
  include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
  infiniops_cambricon_bang_toolchain(_sqrt_cncc _sqrt_arch)
  set(_sqrt_obj "${PROJECT_BINARY_DIR}/generated/cambricon-long-sqrt.o")
  infiniops_compile_bang_object("${_sqrt_obj}" "${_sqrt_cncc}"
    FLAGS -c "${_sqrt_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/long_sqrt.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/long_sqrt.mlu" "${CMAKE_CURRENT_LIST_DIR}/long_sqrt.h"
            "${CMAKE_CURRENT_LIST_DIR}/../../bang/common/long_sqrt.mlu.h")
  set_source_files_properties("${_sqrt_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  set(_sqrt_kernel infiniops_cambricon_long_sqrt)
  add_library(${_sqrt_kernel} STATIC "${_sqrt_obj}")
  set_target_properties(${_sqrt_kernel} PROPERTIES LINKER_LANGUAGE CXX)
endif()
infiniops_add_provider_package(NAME cambricon_cnnl_adamw_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/sqrt arithmetic/addcmul_scalar arithmetic/addcdiv_scalar
  SOURCES adamw_pointwise.cc LANGUAGES CXX INCLUDE_DIRS "${_headers}"
  PRIVATE_HEADERS long_sqrt.h long_sqrt.mlu ../../bang/common/long_sqrt.mlu.h
    ${_addcdiv_sources} addcdiv.h ../../bang/common/Toolchain.cmake
  LINK_LIBRARIES ${_sqrt_kernel} ${_addcdiv_kernel} InfiniRT::BackendRuntime "${_cnnl}")
if(_addcdiv_kernel)
  target_compile_definitions(infiniops_package_cambricon_cnnl_adamw_pointwise
    PRIVATE INFINIOPS_CAMBRICON_DIRECT_ADDCDIV)
endif()
if(_sqrt_kernel)
  target_compile_definitions(infiniops_package_cambricon_cnnl_adamw_pointwise PRIVATE
    INFINIOPS_CAMBRICON_LONG_SQRT=1)
endif()
