if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX activations require the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX activations require an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_ACTIVATIONS_PINNED_OPS)
  set(INFINIOPS_METAX_ACTIVATIONS_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for MACA activation kernels")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_activations_native "${PROJECT_BINARY_DIR}/generated/metax-activations-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_ACTIVATIONS_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_activations_native}" "activations")

infiniops_add_provider_package(NAME metax_maca_activations ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 ../../../common/cuda_style/pointwise_layout.h
    ../../../common/cuda_style/unary/submission.h ../../../common/cuda_style/gelu/submission.h
  REQUIRES_CONTRACTS activation/gelu activation/relu activation/sigmoid SOURCES activations.cc
  LANGUAGES CXX CUDA_RUNTIME maca INCLUDE_DIRS "${_metax_activations_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_activations PRIVATE -x maca -std=c++17)
set_property(TARGET infiniops_package_metax_maca_activations PROPERTY
  INFINIOPS_METAX_PINNED_INCLUDE_DIR "${_metax_activations_native}")
