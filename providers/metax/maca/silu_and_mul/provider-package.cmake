if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX packed SiLU requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX packed SiLU requires an explicitly selected mxcc CXX toolchain")
endif()
if(NOT DEFINED INFINIOPS_METAX_SILU_PINNED_OPS)
  set(INFINIOPS_METAX_SILU_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the MetaX SiLU kernel")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/silu_and_mul/PinnedInputs.cmake")
set(_metax_silu_native "${PROJECT_BINARY_DIR}/generated/metax-silu-fixed")
infiniops_stage_cuda_style_silu_inputs("${INFINIOPS_METAX_SILU_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_silu_native}")

infiniops_add_provider_package(NAME metax_maca_silu_and_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS activation/silu_and_mul
  SOURCES silu_and_mul.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_silu_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_silu_and_mul PRIVATE -x maca -std=c++17)
set_property(TARGET infiniops_package_metax_maca_silu_and_mul PROPERTY
  INFINIOPS_METAX_PINNED_INCLUDE_DIR "${_metax_silu_native}")
