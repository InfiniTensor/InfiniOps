# Qualified CNRT TaskTopo decode cases only. Eager dispatch does not use this
# profile. Add a new profile only with changed-input replay evidence for its
# projections, norm variants, embedding, RoPE, page writes and paged decode.
set(_device "MLU590-M9D")
set(_cnrt "7, 7, 2")
set(_cnnl "2, 2, 14")
set(_max_batch 4)
set(_head_width 128)
set(_query_heads 40)
set(_kv_heads 8)
set(_activation_width 17408)
set(_vocabulary 151936)
set(_page_size 16)
set(_capacities "1024, 16384")
