include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)

# Keep CNNL-only builds available, but do not select the faulty DIRECT
# algorithm for a known affected request when the repair is unavailable.
set(_rgb_dw_kernel)
if(EXISTS "$ENV{NEUWARE_HOME}/bin/cncc" AND
   (NOT DEFINED INFINIOPS_CAMBRICON_BANG_ARCH OR INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592"))
  include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
  infiniops_cambricon_bang_toolchain(_rgb_dw_cncc _rgb_dw_arch)
  set(_rgb_dw_obj "${PROJECT_BINARY_DIR}/generated/cambricon-rgb-dw.o")
  infiniops_compile_bang_object("${_rgb_dw_obj}" "${_rgb_dw_cncc}"
    FLAGS -c "${_rgb_dw_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/rgb_dw.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/rgb_dw.mlu" "${CMAKE_CURRENT_LIST_DIR}/rgb_dw.h")
  set_source_files_properties("${_rgb_dw_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  set(_rgb_dw_kernel infiniops_cambricon_rgb_dw)
  add_library(${_rgb_dw_kernel} STATIC "${_rgb_dw_obj}")
  set_target_properties(${_rgb_dw_kernel} PROPERTIES LINKER_LANGUAGE CXX)
endif()

infiniops_add_provider_package(NAME cambricon_cnnl_convolution_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/convolution_backward SOURCES convolution_backward.cc LANGUAGES CXX
  PRIVATE_HEADERS rgb_dw.h rgb_dw.mlu ../common/workspace.h ../gemm/submission.h ../copy/submission.h
  INCLUDE_DIRS "${_headers}" LINK_LIBRARIES ${_rgb_dw_kernel} InfiniRT::BackendRuntime "${_cnnl}")
if(_rgb_dw_kernel)
  target_compile_definitions(infiniops_package_cambricon_cnnl_convolution_backward PRIVATE
    INFINIOPS_CAMBRICON_RGB_DW=1)
endif()
