if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX convolution requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX convolution requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_CONVOLUTION_PINNED_OPS)
  set(INFINIOPS_METAX_CONVOLUTION_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for MACA convolution")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_convolution_native "${PROJECT_BINARY_DIR}/generated/metax-convolution-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_CONVOLUTION_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_convolution_native}" "convolution")

infiniops_add_provider_package(NAME metax_maca_convolution ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 submission.h ../common/primary_handle.h ../stream_context.h
    ../../../common/cuda_style/convolution/metadata.h
  REQUIRES_CONTRACTS spatial/convolution SOURCES convolution.cc
  LANGUAGES CXX CUDA_RUNTIME maca INCLUDE_DIRS "${_metax_convolution_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_convolution PRIVATE -x maca -std=c++17)
set_property(TARGET infiniops_package_metax_maca_convolution PROPERTY
  INFINIOPS_METAX_PINNED_INCLUDE_DIR "${_metax_convolution_native}")
