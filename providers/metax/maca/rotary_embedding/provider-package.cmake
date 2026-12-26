if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX RoPE requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX RoPE requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_ROPE_PINNED_OPS)
  set(INFINIOPS_METAX_ROPE_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for the MACA RoPE kernel")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_rope_native "${PROJECT_BINARY_DIR}/generated/metax-rotary-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_ROPE_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_rope_native}" "RoPE")

infiniops_add_provider_package(NAME metax_maca_rotary_embedding ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 submission.h ../common/primary_handle.h ../stream_context.h
    ../../../common/cuda_style/rotary_embedding/domain.h ../../../common/cuda_style/rotary_embedding/geometry.h
    ../../../common/cuda_style/rotary_embedding/packed_geometry.h
  REQUIRES_CONTRACTS position/rotary_embedding SOURCES rotary_embedding.cc
  LANGUAGES CXX CUDA_RUNTIME maca INCLUDE_DIRS "${_metax_rope_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_rotary_embedding PRIVATE -x maca -std=c++17)
