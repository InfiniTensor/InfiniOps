include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/AttentionProvider.cmake")
infiniops_metax_linked_attention_provider(metax_maca_linked_varlen_attention
  varlen.cc attention/flash_attn_varlen_func)
