include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/AttentionProvider.cmake")
infiniops_metax_linked_attention_provider(metax_maca_linked_kv_attention
  kv_cache.cc attention/attention_with_kv_cache)
set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/kv_cache.cc"
  APPEND PROPERTY COMPILE_OPTIONS "$<$<CONFIG:Release>:-O2>")
