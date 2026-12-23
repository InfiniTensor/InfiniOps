set(_clover
  sequence/clover_block_conv1d
  sequence/clover_coreset
  sequence/clover_live_mask
  sequence/clover_local_memory
  sequence/clover_mask_routes
  sequence/clover_merge_moe)
set(_normalization
  normalization/fused_qk_norm
  normalization/fused_qk_rms_norm)
set(_extended
  linear_algebra/matmul
  normalization/grouped_rms_norm
  activation/hc_block_gate
  activation/hc_combine_weighted
  activation/hc_combine_weighted_rms_norm
  activation/hc_up_gate
  moe/moe_append_shared_route
  moe/moe_decode_dense
  sequence/ple_embedding_lookup
  sequence/ple_gate
  sequence/ple_history_update
  sequence/ple_paged_depthwise_conv1d
  sequence/ple_paged_ngram_ids
  normalization/rms_norm_gate_mul
  moe/topk_softmax_shared_route)

list(APPEND _profile_public_contracts ${_normalization} ${_clover} ${_extended})
option(INFINIOPS_LM_EXTENDED_PROVIDERS "Include extended inference implementations" OFF)
if(INFINIOPS_LM_EXTENDED_PROVIDERS AND INFINIOPS_ENABLE_BUILTIN_CPU)
  list(APPEND _profile_platform_packages cpu/native/matmul cpu/native/fused_add_rms_norm)
  list(APPEND _profile_provider_sources
    "${PROJECT_SOURCE_DIR}/legacy/providers/cpu/fused_add_rms_norm.cc")
endif()
if(INFINIOPS_ENABLE_NVIDIA)
  set(_prefix nvidia/cuda)
  set(_implementations ${_normalization} ${_clover})
  if(INFINIOPS_LM_EXTENDED_PROVIDERS)
    list(APPEND _implementations ${_extended})
  endif()
elseif(InfiniRT_WITH_HYGON)
  set(_prefix hygon/dtk)
  set(_implementations ${_clover})
else()
  set(_implementations)
endif()
foreach(_path IN LISTS _implementations)
  get_filename_component(_operator "${_path}" NAME)
  list(APPEND _profile_platform_packages "${_prefix}/${_operator}")
endforeach()
