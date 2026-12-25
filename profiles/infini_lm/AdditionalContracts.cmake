set(_block_ops
  sequence/block_depthwise_conv1d_silu
  sampling/block_topk_top_p_mask
  sequence/update_id_mask
  sequence/block_history_attention
  movement/masked_fill_rows
  sequence/masked_update_rows)
set(_normalization
  normalization/fused_qk_norm
  normalization/fused_qk_rms_norm)
set(_extended
  linear_algebra/matmul
  normalization/grouped_rms_norm
  activation/grouped_sigmoid_mix
  activation/grouped_weighted_add
  activation/grouped_weighted_add_rms_norm
  activation/projected_sigmoid_mix
  moe/moe_append_shared_route
  moe/moe_decode_dense
  indexing/sharded_embedding
  normalization/grouped_dot_rms_gate
  sequence/update_sliding_window
  sequence/paged_depthwise_conv1d
  sequence/paged_ngram_hash
  normalization/rms_norm_gate_mul
  moe/topk_softmax_shared_route)

list(APPEND _profile_public_contracts ${_normalization} ${_block_ops} ${_extended})
option(INFINIOPS_LM_EXTENDED_PROVIDERS "Include extended inference implementations" OFF)
if(INFINIOPS_LM_EXTENDED_PROVIDERS AND INFINIOPS_ENABLE_BUILTIN_CPU)
  list(APPEND _profile_platform_packages cpu/native/matmul cpu/native/fused_add_rms_norm)
  list(APPEND _profile_provider_sources
    "${PROJECT_SOURCE_DIR}/legacy/providers/cpu/fused_add_rms_norm.cc")
endif()
if(INFINIOPS_ENABLE_NVIDIA)
  set(_prefix nvidia/cuda)
  set(_implementations ${_normalization} ${_block_ops})
  if(INFINIOPS_LM_EXTENDED_PROVIDERS)
    list(APPEND _implementations ${_extended})
  endif()
elseif(InfiniRT_WITH_HYGON)
  set(_prefix hygon/dtk)
  set(_implementations ${_block_ops})
else()
  set(_implementations)
endif()
foreach(_path IN LISTS _implementations)
  get_filename_component(_operator "${_path}" NAME)
  list(APPEND _profile_platform_packages "${_prefix}/${_operator}")
endforeach()
