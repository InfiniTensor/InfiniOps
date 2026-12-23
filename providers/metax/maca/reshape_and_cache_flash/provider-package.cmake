if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX KV write requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX KV write requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_KV_WRITE_PINNED_OPS)
  set(INFINIOPS_METAX_KV_WRITE_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for MACA KV write")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_kv_write_native "${PROJECT_BINARY_DIR}/generated/metax-kv-write-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_KV_WRITE_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_kv_write_native}" "KV write")

infiniops_add_provider_package(NAME metax_maca_reshape_and_cache_flash ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS attention/reshape_and_cache_flash SOURCES reshape_and_cache_flash.cc
  LANGUAGES CXX CUDA_RUNTIME maca INCLUDE_DIRS "${_metax_kv_write_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_reshape_and_cache_flash PRIVATE -x maca -std=c++17)
