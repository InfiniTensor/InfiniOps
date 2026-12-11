include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
infiniops_hygon_linked_torch_provider(hygon_dtk_linked_varlen_attention
  varlen.cc attention/flash_attn_varlen_func mha_varlen_fwd)
