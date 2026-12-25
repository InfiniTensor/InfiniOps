# Migrating calls from R10

Rebuild consumers against the new SDK. Replace the operator name in the
contract ID and use the corresponding generated header and typed entry point.
The version and overload suffix are unchanged. The registry has no aliases
for superseded IDs. Recreate cached plans and tuning entries after migration.
The source catalog uses the migration manifest only to audit changes.

| Previous name | Operator |
| --- | --- |
| `clover_block_conv1d` | `block_depthwise_conv1d_silu` |
| `clover_coreset` | `block_topk_top_p_mask` |
| `clover_live_mask` | `update_id_mask` |
| `clover_local_memory` | `block_history_attention` |
| `clover_mask_routes` | `masked_fill_rows` |
| `clover_merge_moe` | `masked_update_rows` |
| `deepseek_moe` | `routed_swiglu_moe` |
| `mamba_selective_scan` | `selective_scan` |
| `ple_embedding_lookup` | `sharded_embedding` |
| `ple_gate` | `grouped_dot_rms_gate` |
| `ple_history_update` | `update_sliding_window` |
| `ple_paged_depthwise_conv1d` | `paged_depthwise_conv1d` |
| `ple_paged_ngram_ids` | `paged_ngram_hash` |
| `hc_block_gate` | `grouped_sigmoid_mix` |
| `hc_up_gate` | `projected_sigmoid_mix` |
| `hc_combine_weighted` | `grouped_weighted_add` |
| `hc_combine_weighted_rms_norm` | `grouped_weighted_add_rms_norm` |
| `onnx_gather` | `gather_axis` |

## Argument changes

- For row operations and ID masks, rename `live` to `mask`. In
  `masked_fill_rows`, supply the desired signed `fill_value` in place of
  `num_experts`. Nonzero mask entries keep their input rows.
- For `block_history_attention`, rename `history_c` to `history_scale`.
  The history logit includes
  `history_scale * log(valid_count / reference_count)`. The default
  reference count is 1. Set it to 32 to reproduce the former normalization.
  The reference count and the block size must both be positive.
- For grouped and projected mixing, rename `hc_count` to `groups`.
  The weighted add variants take `residual` in place of `hyper_input`.
- The two convolution widths in `block_depthwise_conv1d_silu` come from
  the weight tensors. Allocate history for the left width minus one.
  In `block_topk_top_p_mask`, top-k can range from one to the column count.
  Equal masses prefer the lower column index.
- In `routed_swiglu_moe`, provide the routing IDs and weights and the three
  expert matrix lists. The list lengths determine the expert count. Routing
  decisions stay with the caller. For `gather_axis`, the index dimensions
  replace the selected dimension.

## Type and stream checks

A contract's dtype list covers all argument roles. For example, floating
activations, FP32 route weights and integer IDs have different constraints.
Run the shared suite with `--dtype-coverage` to exercise generated variants
alongside named positive cases and mandatory rejections. Check provider
support before selecting a device implementation.

The optional [ATen package](ATEN-OPERATORS.md) borrows a native stream from
the context for both direct and prepared calls. Keep tensors, workspace and
the stream alive through device completion. A null stream uses the current
ATen stream. CPU contexts require a null stream.
