if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX FlashAttention requires the MACA InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")
if(METAX_LINKED_SDK_ROOT)
  set(_mcflash_root "${METAX_LINKED_SDK_ROOT}")
elseif(InfiniRT_METAX_ROOT)
  set(_mcflash_root "${InfiniRT_METAX_ROOT}")
else()
  set(_mcflash_root "/opt/maca")
endif()
infiniops_verify_maca_sdk("${_mcflash_root}")
if(NOT EXISTS "${_mcflash_root}/lib/libmcFlashAttn.so" OR
   NOT EXISTS "${_mcflash_root}/include/flash_attn/flash_attn.h")
  message(FATAL_ERROR "MetaX FlashAttention SDK is missing")
endif()
option(INFINIOPS_METAX_MCFLASH_D72_SAVED_FORWARD
  "Register explicit-only BF16 single-sequence D72 forward with saved FP32 LSE" OFF)
option(INFINIOPS_METAX_MCFLASH_D72_PAIRED
  "Enable native paired BF16 D72 training at length 4096 and register the explicit saved forward" OFF)
option(INFINIOPS_METAX_MCFLASH_ORDERED_DQ
  "Recompute packed BF16 dQ in fixed key order at widths 64 and 128" OFF)
option(INFINIOPS_METAX_MCFLASH_PAIRED_KEYS
  "Pair adjacent packed attention keys in the ordered dQ path" OFF)
option(INFINIOPS_METAX_MCFLASH_FOLDED_DQ
  "Register folded ordered dQ and prefer it for long dense non-causal width-64 MHA when ordered dQ is requested" OFF)
set(_mcflash_saved_headers)
if(INFINIOPS_METAX_MCFLASH_FOLDED_DQ)
  if(NOT INFINIOPS_METAX_MCFLASH_PAIRED_KEYS)
    message(FATAL_ERROR "Folded dQ requires INFINIOPS_METAX_MCFLASH_PAIRED_KEYS")
  endif()
  list(APPEND _mcflash_saved_headers folded_dq.cuh)
endif()
if(INFINIOPS_METAX_MCFLASH_PAIRED_KEYS)
  if(NOT INFINIOPS_METAX_MCFLASH_ORDERED_DQ)
    message(FATAL_ERROR "Paired keys require INFINIOPS_METAX_MCFLASH_ORDERED_DQ")
  endif()
  list(APPEND _mcflash_saved_headers paired_dq.cuh)
endif()
if(INFINIOPS_METAX_MCFLASH_ORDERED_DQ)
  list(APPEND _mcflash_saved_headers ordered_dq.cuh provider-package.cmake)
endif()
if(INFINIOPS_METAX_MCFLASH_D72_PAIRED)
  list(APPEND _mcflash_saved_headers d72_backward.cuh)
endif()
if(INFINIOPS_METAX_MCFLASH_D72_SAVED_FORWARD OR INFINIOPS_METAX_MCFLASH_D72_PAIRED)
  list(APPEND _mcflash_saved_headers d72_lse.cuh provider-package.cmake)
endif()
list(REMOVE_DUPLICATES _mcflash_saved_headers)
infiniops_add_provider_package(NAME metax_maca_mcflash_attention ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/flash_attn_varlen_func attention/flash_attn_varlen_backward attention/attention_with_kv_cache
  SOURCES attention.cc PRIVATE_HEADERS ../stream_context.h ${_mcflash_saved_headers}
  LANGUAGES CXX CUDA_RUNTIME maca INCLUDE_DIRS "${_mcflash_root}/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_mcflash_root}/lib/libmcFlashAttn.so")
target_compile_options(infiniops_package_metax_maca_mcflash_attention PRIVATE -x maca -std=c++17)
if(INFINIOPS_METAX_MCFLASH_D72_SAVED_FORWARD OR INFINIOPS_METAX_MCFLASH_D72_PAIRED)
  target_compile_definitions(infiniops_package_metax_maca_mcflash_attention
    PRIVATE INFINIOPS_METAX_MCFLASH_D72_SAVED_FORWARD=1)
endif()
if(INFINIOPS_METAX_MCFLASH_D72_PAIRED)
  target_compile_definitions(infiniops_package_metax_maca_mcflash_attention
    PRIVATE INFINIOPS_METAX_MCFLASH_D72_PAIRED=1)
endif()
if(INFINIOPS_METAX_MCFLASH_D72_PAIRED OR INFINIOPS_METAX_MCFLASH_FOLDED_DQ)
  # Preserve explicit FMA operations and separate rounding in ordered reductions.
  target_compile_options(infiniops_package_metax_maca_mcflash_attention PRIVATE -ffp-contract=off)
endif()
if(INFINIOPS_METAX_MCFLASH_ORDERED_DQ)
  target_compile_definitions(infiniops_package_metax_maca_mcflash_attention
    PRIVATE INFINIOPS_METAX_MCFLASH_ORDERED_DQ=1)
endif()
if(INFINIOPS_METAX_MCFLASH_PAIRED_KEYS)
  target_compile_definitions(infiniops_package_metax_maca_mcflash_attention
    PRIVATE INFINIOPS_METAX_MCFLASH_PAIRED_KEYS=1)
endif()
if(INFINIOPS_METAX_MCFLASH_FOLDED_DQ)
  target_compile_definitions(infiniops_package_metax_maca_mcflash_attention
    PRIVATE INFINIOPS_METAX_MCFLASH_FOLDED_DQ=1)
endif()
