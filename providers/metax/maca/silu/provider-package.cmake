if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX SiLU requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX SiLU requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_SILU_UNARY_PINNED_OPS)
  set(INFINIOPS_METAX_SILU_UNARY_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for the MACA SiLU kernel")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_silu_native "${PROJECT_BINARY_DIR}/generated/metax-silu-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_SILU_UNARY_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_silu_native}" "SiLU")

infiniops_add_provider_package(NAME metax_maca_silu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS activation/silu SOURCES silu.cc
  LANGUAGES CXX CUDA_RUNTIME maca INCLUDE_DIRS "${_metax_silu_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_silu PRIVATE -x maca -std=c++17)
set_property(TARGET infiniops_package_metax_maca_silu PROPERTY
  INFINIOPS_METAX_PINNED_INCLUDE_DIR "${_metax_silu_native}")
