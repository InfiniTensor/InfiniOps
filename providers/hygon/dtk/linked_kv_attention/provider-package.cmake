include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
infiniops_hygon_linked_torch_provider(hygon_dtk_linked_kv_attention
  kv_cache.cc attention/attention_with_kv_cache mha_fwd_kvcache)
