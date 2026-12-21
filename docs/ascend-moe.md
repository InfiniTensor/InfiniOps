# Ascend MoE inference contracts

The public C++ entry point is `<infini/ops.h>`. Use the PascalCase type
corresponding to each snake_case name below, e.g. `NpuMoeInitRoutingV2`.
Slot 0 runs native Ascend code on the supplied Handle stream. The Python
frameworks supply reference APIs and validation inputs only.

## Upstream APIs

The first nine signatures come from the public functions exported as
`torch_npu.<name>` in [Ascend PyTorch 2.10.0.post7](https://github.com/Ascend/pytorch/tree/3363ea59d49f3e08cfd8d4a1f532b756ccda0682).
Check exports on the installed wheel with `getattr(torch_npu, name)`,
the public wrapper documentation in `torch_npu/_op_plugin_docs.py`
and the matching typed schema in `getattr(torch.ops.npu, name)._schemas[""]`.
The compiled version includes some additional optional dtype arguments
compared with the prose documentation.

```text
npu::npu_moe_token_permute(Tensor tokens, Tensor indices, int? num_out_tokens=None, bool padded_mode=False) -> (Tensor, Tensor)
npu::npu_moe_token_unpermute(Tensor permuted_tokens, Tensor sorted_indices, Tensor? probs=None, bool padded_mode=False, int[]? restore_shape=None) -> Tensor
npu::npu_moe_gating_top_k(Tensor x, int k, *, Tensor? bias=None, Tensor? input_ids=None, Tensor? tid2eid=None, int k_group=1, int group_count=1, int group_select_mode=0, int renorm=0, int norm_type=0, bool out_flag=False, float routed_scaling_factor=1., float eps=9.9999999999999995e-21) -> (Tensor, Tensor, Tensor)
npu::npu_moe_distribute_dispatch_v2(Tensor x, Tensor expert_ids, str group_ep, int ep_world_size, int ep_rank_id, int moe_expert_num, *, Tensor? scales=None, Tensor? x_active_mask=None, Tensor? expert_scales=None, Tensor? elastic_info=None, Tensor? performance_info=None, str group_tp="", int tp_world_size=0, int tp_rank_id=0, int expert_shard_type=0, int shared_expert_num=1, int shared_expert_rank_num=0, int quant_mode=0, int global_bs=0, int expert_token_nums_type=1, str comm_alg="", int zero_expert_num=0, int copy_expert_num=0, int const_expert_num=0, int? y_dtype=None, int? x_dtype=None, int? scales_dtype=None) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)
npu::npu_moe_distribute_combine_v2(Tensor expand_x, Tensor expert_ids, Tensor assist_info_for_combine, Tensor ep_send_counts, Tensor expert_scales, str group_ep, int ep_world_size, int ep_rank_id, int moe_expert_num, *, Tensor? tp_send_counts=None, Tensor? x_active_mask=None, Tensor? expand_scales=None, Tensor? shared_expert_x=None, Tensor? elastic_info=None, Tensor? ori_x=None, Tensor? const_expert_alpha_1=None, Tensor? const_expert_alpha_2=None, Tensor? const_expert_v=None, Tensor? performance_info=None, str group_tp="", int tp_world_size=0, int tp_rank_id=0, int expert_shard_type=0, int shared_expert_num=1, int shared_expert_rank_num=0, int global_bs=0, int comm_quant_mode=0, str comm_alg="", int zero_expert_num=0, int copy_expert_num=0, int const_expert_num=0) -> Tensor
npu::npu_moe_init_routing_v2(Tensor x, Tensor expert_idx, *, Tensor? scale=None, Tensor? offset=None, int active_num=-1, int expert_capacity=-1, int expert_num=-1, int drop_pad_mode=0, int expert_tokens_num_type=0, bool expert_tokens_num_flag=False, int quant_mode=-1, int[2] active_expert_range=[], int row_idx_type=0, int? x_dtype=None) -> (Tensor, Tensor, Tensor, Tensor)
npu::npu_moe_finalize_routing(Tensor expanded_permuted_rows, Tensor? skip1, Tensor? skip2, Tensor? bias, Tensor? scales, Tensor expanded_src_to_dst_row, Tensor? export_for_source_row, int? drop_pad_mode=0, int? k=1) -> Tensor
npu::npu_grouped_matmul(Tensor[] x, Tensor[] weight, *, Tensor[]? bias=None, Tensor[]? scale=None, Tensor[]? offset=None, Tensor[]? antiquant_scale=None, Tensor[]? antiquant_offset=None, Tensor[]? per_token_scale=None, Tensor? group_list=None, Tensor[]? activation_input=None, Tensor[]? activation_quant_scale=None, Tensor[]? activation_quant_offset=None, int? split_item=0, int? group_type=None, int? group_list_type=0, int? act_type=0, int[]? tuning_config=None, int? output_dtype=None, int? x_dtype=None, int? weight_dtype=None, int? scale_dtype=None, int? per_token_scale_dtype=None) -> Tensor[]
npu::npu_incre_flash_attention(Tensor query, Tensor key, Tensor value, *, Tensor? padding_mask=None, Tensor? atten_mask=None, Tensor? pse_shift=None, SymInt[]? actual_seq_lengths=None, Tensor? antiquant_scale=None, Tensor? antiquant_offset=None, Tensor? block_table=None, Tensor? dequant_scale1=None, Tensor? quant_scale1=None, Tensor? dequant_scale2=None, Tensor? quant_scale2=None, Tensor? quant_offset2=None, Tensor? kv_padding_size=None, int num_heads=1, float scale_value=1., str input_layout="BSH", int num_key_value_heads=0, int block_size=0, int inner_precise=1) -> Tensor
```

The last API follows the public Python function in
[vLLM Ascend 0.30.0.post2](https://github.com/vllm-project/vllm-ascend/blob/ac653d274ba5da1a05d2b3989177e7ae3cf96865/vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope.py#L264-L344).

```python
def split_qkv_rmsnorm_rope_impl(
    input: torch.Tensor, cos_sin_cache: torch.Tensor, positions: torch.Tensor,
    q_weight: torch.Tensor, k_weight: torch.Tensor, q_hidden_size: int,
    kv_hidden_size: int, head_dim: int, eps: float,
    q_bias: torch.Tensor | None = None, k_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
```

## Native representation and restrictions

All inputs are read-only. Each result has a separate caller-owned trailing
buffer in upstream order. C++ passes keyword arguments positionally, including
defaults, uses int64 for concrete integers and double for Python floats, and
represents missing tensors by empty optionals. Extra overloads for the
inference engine carry packed views and fixed provider settings. Unsupported
quantization, padding and auxiliary modes are rejected.

| Operation | Results and supported subset |
| --- | --- |
| Token permute | Expanded tokens and inverse mapping. Full expansion, unpadded. |
| Token unpermute | Restored tokens with optional probability weighting. No padding or restore shape. |
| Gating top K | Weights, int32 expert IDs and FP32 auxiliary buffer. One softmax group, optional renormalization, no bias. Auxiliary values are unspecified with out_flag false. |
| Distribute dispatch V2 | Expanded rows, dynamic scales, combine metadata, local counts, EP counts, TP counts and expanded scales. Unquantized HCCL EP with an active mask and TP world size one. |
| Distribute combine V2 | Weighted combined rows. Same group and mask. No shared experts. |
| Init routing V2 | Expanded rows, inverse map, expert counts and scale. V3 ACLNN backend, explicit expert interval, row index type zero. Unquantized scale contents unspecified. The short overload uses stream scratch for them. |
| Finalize routing | Combined rows with FP32 scales. ACLNN V2 mode 3 skips nonlocal assignments. This is an Ascend extension beyond the documented mode 0. |
| Grouped matmul | One output tensor for split_item 2, group_type 0, group_list_type 1. Optional tensor lists use empty vectors for None. The single-output list is unwrapped. Packed weights use a transposed last pair of axes in the short overload. |
| Incremental attention | Decode result, BNSD with one query token, single KV head for the full overload, fixed context with boolean mask, int32 block table, 128-token pages. Packed overload accepts BSND views. |
| Split QKV RMSNorm RoPE | Flat Q, K, V in projection order. BF16, 1–16 rows, widths 1024/128/128, NeoX full head dimension 128, no biases. Positions must index the supplied table. An invalid position traps on device before a table read. |

## Build and run the checks

Use a fresh prefix containing the matching InfiniRT and set the CANN and ATB
environments. Use an unoccupied device for the first check and two available
devices for the second. The HCCL process group supplies the communicator to
the native dispatch and combine pair.

```sh
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DWITH_CPU=ON -DWITH_ASCEND=ON \
  -DINFINI_RT_ROOT="$INFINI_ROOT" -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
  -DINFINI_OPS_OPS="$PWD/scripts/configs/ops_ascend_qwen3_moe_bf16.json" \
  -DINFINI_ASCEND_BUILD_QK_DECODE=ON -DSOC_VERSION=Ascend910_9382
cmake --build "$BUILD" --parallel 8 && cmake --install "$BUILD"
cd tests/ascend
g++ -std=c++17 -O2 -shared -fPIC $(python3 -m pybind11 --includes) \
  -I"$ASCEND_HOME_PATH/include" -I"$INFINI_ROOT/include" moe_probe.cc \
  -L"$INFINI_ROOT/lib" -linfiniops -linfinirt -o "$BUILD/moe_probe.so"
export PYTHONPATH="$BUILD:$PYTHONPATH" LD_LIBRARY_PATH="$INFINI_ROOT/lib:$LD_LIBRARY_PATH"
python3 check_moe.py
torchrun --standalone --nproc-per-node=2 check_dispatch.py
```

## Optional INT8 expert packing

The existing C++ compatibility operator `TransMatmulWeightNz` also accepts
contiguous signed INT8 expert weights in logical [expert, K, N] order.
Query `PackedInt8ExpertShape` after checking both the packing and grouped
matmul providers. An empty result means the consumer should keep ND.
The input is read-only. Pass a separate output allocation on the same
device with the returned shape. The Ascend implementation uses a strided
copy on the handle stream to populate [expert, N/32, K/16, 16, 32].
The caller chooses whether to pack during weight finalization.
The existing two-dimensional floating-point interface is unchanged.

With the W8A8 profile and the public test bridge, run
`python3 tests/ascend/check_w8a8.py`. The test compares every packed byte
against a tensor permutation, rejects malformed shapes and checks grouped
matmul with changed inputs on graph replay for explicit and default slots.

## BF16 expert banks and masked replay

Use `PackedBf16ExpertShape(device, experts, out, in)` for contiguous
BF16 expert weights in logical order `[experts, out, in]`. Unlike the INT8
source, the BF16 bank already stores the input channel last. A supported
bank has 16-aligned channel dimensions. The C++ packer converts it to
`[experts, in / 16, out / 16, 16, 16]`. The four-tensor
`NpuGroupedMatmul` overload interprets this storage as a transposed NZ
operand. The list overload retains its original rank-three contract.
Use the ND path for an empty shape or missing providers.

For large masked BF16 decode batches with eight query heads and one KV
head of width 128, the provider tries fused infer attention V5 when
available. An unsupported workspace query falls back to incremental
attention V4 before enqueue. Both use the current boolean mask and page
table. Run `tests/ascend/check_moe.py` with the public bridge to compare
packed banks, changing group counts, mixed sequence lengths and remapped
pages against independent references during graph replay.
