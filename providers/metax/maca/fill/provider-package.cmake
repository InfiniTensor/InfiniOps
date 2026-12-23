if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX Fill requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Fill requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_FILL_PINNED_OPS)
  set(INFINIOPS_METAX_FILL_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for MetaX Fill")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_fill_native "${PROJECT_BINARY_DIR}/generated/metax-fill-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_FILL_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_fill_native}" "Fill")

infiniops_add_provider_package(NAME metax_maca_fill ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../../../common/cuda_style/pointwise_layout.h native-source.sha256
    ../../../common/cuda_style/metadata.h ../../../common/cuda_style/fill/submission.h ../../../common/cuda_style/fill/domain.h
  REQUIRES_CONTRACTS creation/fill
  SOURCES fill.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_fill_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_fill PRIVATE -x maca -std=c++17)
set_property(TARGET infiniops_package_metax_maca_fill PROPERTY
  INFINIOPS_METAX_PINNED_INCLUDE_DIR "${_metax_fill_native}")
