#ifndef INFINI_OPS_BASE_KV_COMPRESS_INFINILM_H_
#define INFINI_OPS_BASE_KV_COMPRESS_INFINILM_H_

#include <cassert>
#include <optional>

#include "operator.h"

namespace infini::ops {
// Gated pooling of FP32 projections. APE keeps the checkpoint
// layout [ratio, (ratio == 4 ? 2 : 1) * dim]. States are updated in place;
// start_pos=0 resets them. Only completed groups produce output rows; FP32
// output retains the pooling precision for fused norm/RoPE FP8 cache paths.
// Optional output positions are the starting positions of completed groups.
class KvCompressInfinilm : public Operator<KvCompressInfinilm> {
 public:
  KvCompressInfinilm(const Tensor kv, const Tensor scores, const Tensor ape,
                     std::optional<Tensor> valid_tokens,
                     const int64_t start_pos, Tensor kv_state,
                     Tensor score_state, Tensor out,
                     std::optional<Tensor> output_positions = std::nullopt) {
    assert(kv.ndim() == 2 && scores.shape() == kv.shape());
    assert(ape.ndim() == 2 && ape.size(1) == kv.size(1));
    assert(start_pos >= 0 && (ape.size(0) == 4 || ape.size(0) == 128));
    assert(kv_state.shape() == score_state.shape());
    assert(
        (kv_state.shape() ==
         Tensor::Shape{ape.size(0) * (ape.size(0) == 4 ? 2 : 1), kv.size(1)}));
    assert((out.shape() ==
            Tensor::Shape{(start_pos + kv.size(0)) / ape.size(0) -
                              start_pos / ape.size(0),
                          kv.size(1) / (ape.size(0) == 4 ? 2 : 1)}));
    if (output_positions) {
      assert(output_positions->shape() == Tensor::Shape{out.size(0)});
      assert(output_positions->dtype() == DataType::kInt64 &&
             output_positions->IsContiguous() &&
             output_positions->device() == kv.device());
    }
    if (valid_tokens) {
      assert(valid_tokens->numel() == 1 &&
             valid_tokens->dtype() == DataType::kInt64);
      assert(valid_tokens->device() == kv.device());
    }
  }
  // Independent requests share APE, output dimension and output dtype.
  KvCompressInfinilm(const std::vector<Tensor> kv_rows,
                     const std::vector<Tensor> score_rows, const Tensor ape,
                     const std::vector<int64_t> starts,
                     std::vector<Tensor> kv_states,
                     std::vector<Tensor> score_states,
                     std::vector<Tensor> outputs,
                     std::vector<Tensor> position_rows) {
    const auto count = kv_rows.size();
    assert(score_rows.size() == count && starts.size() == count);
    assert(kv_states.size() == count && score_states.size() == count &&
           outputs.size() == count);
    assert(position_rows.empty() || position_rows.size() == count);
    assert(ape.ndim() == 2 && (ape.size(0) == 4 || ape.size(0) == 128));
    assert(ape.dtype() == DataType::kFloat32 && ape.IsContiguous());
    const auto halves = ape.size(0) == 4 ? 2 : 1;
    for (size_t i = 0; i < count; ++i) {
      assert(kv_rows[i].ndim() == 2 &&
             score_rows[i].shape() == kv_rows[i].shape());
      assert(kv_rows[i].size(1) == ape.size(1) && starts[i] >= 0);
      assert((kv_states[i].shape() ==
              Tensor::Shape{ape.size(0) * halves, ape.size(1)}));
      assert(score_states[i].shape() == kv_states[i].shape());
      assert((outputs[i].shape() ==
              Tensor::Shape{(starts[i] + kv_rows[i].size(0)) / ape.size(0) -
                                starts[i] / ape.size(0),
                            ape.size(1) / halves}));
      if (!position_rows.empty()) {
        assert(position_rows[i].shape() == Tensor::Shape{outputs[i].size(0)});
        assert(position_rows[i].dtype() == DataType::kInt64 &&
               position_rows[i].IsContiguous() &&
               position_rows[i].device() == ape.device());
      }
      assert(outputs[i].size(1) == 128 || outputs[i].size(1) == 512);
      assert(outputs[i].dtype() == outputs.front().dtype() &&
             (outputs[i].dtype() == DataType::kBFloat16 ||
              outputs[i].dtype() == DataType::kFloat32));
      assert(outputs[i].IsContiguous() && outputs[i].device() == ape.device());
      for (const auto t : {kv_rows[i], score_rows[i]})
        assert(t.dtype() == DataType::kFloat32 && t.stride(1) == 1 &&
               t.stride(0) >= t.size(1) && t.device() == ape.device());
      for (const auto t : {kv_states[i], score_states[i]})
        assert(t.dtype() == DataType::kFloat32 && t.IsContiguous() &&
               t.device() == ape.device());
    }
  }
  // Batched fixed-capacity pooling. Device slots select independent state rows.
  // Outputs have ceil(tokens / ratio) rows per request; unused rows are zero,
  // with position 0 and cache slot -1. Counts contain completed groups.
  // A negative input slot denotes an inactive request and leaves state
  // untouched.
  KvCompressInfinilm(const Tensor kv, const Tensor scores, const Tensor ape,
                     const Tensor starts, const Tensor slots,
                     int64_t cache_capacity, Tensor kv_state,
                     Tensor score_state, Tensor out, Tensor positions,
                     Tensor cache_slots, Tensor counts) {
    assert(kv.ndim() == 3 && scores.shape() == kv.shape());
    assert(ape.ndim() == 2 && (ape.size(0) == 4 || ape.size(0) == 128));
    const auto ratio = ape.size(0);
    const size_t halves = ratio == 4 ? 2 : 1;
    assert(ape.size(1) == kv.size(2) && cache_capacity > 0);
    assert(kv_state.ndim() == 3 && score_state.shape() == kv_state.shape());
    assert(kv_state.size(1) == ratio * halves &&
           kv_state.size(2) == kv.size(2));
    assert((out.shape() == Tensor::Shape{kv.size(0),
                                         (kv.size(1) + ratio - 1) / ratio,
                                         kv.size(2) / halves}));
    assert(out.dtype() == DataType::kFloat32 ||
           out.dtype() == DataType::kBFloat16);
    for (auto t : {kv, scores, kv_state, score_state}) {
      assert(t.dtype() == DataType::kFloat32 && t.stride(2) == 1);
      assert(t.device() == ape.device());
    }
    assert(kv_state.stride(1) == kv.size(2) &&
           score_state.stride(1) == kv.size(2));
    assert(ape.dtype() == DataType::kFloat32 && ape.IsContiguous());
    for (auto t : {starts, slots, counts}) {
      assert(t.shape() == Tensor::Shape{kv.size(0)});
      assert(t.dtype() == DataType::kInt32 && t.IsContiguous() &&
             t.device() == ape.device());
    }
    for (auto t : {positions, cache_slots}) {
      assert((t.shape() == Tensor::Shape{out.size(0), out.size(1)}));
      assert(t.dtype() == DataType::kInt64 && t.IsContiguous() &&
             t.device() == ape.device());
    }
    assert(out.IsContiguous() && out.device() == ape.device());
  }
  virtual void operator()(
      const Tensor kv, const Tensor scores, const Tensor ape,
      std::optional<Tensor> valid_tokens, const int64_t start_pos,
      Tensor kv_state, Tensor score_state, Tensor out,
      std::optional<Tensor> output_positions = std::nullopt) const = 0;
  virtual void operator()(const std::vector<Tensor> kv_rows,
                          const std::vector<Tensor> score_rows,
                          const Tensor ape, const std::vector<int64_t> starts,
                          std::vector<Tensor> kv_states,
                          std::vector<Tensor> score_states,
                          std::vector<Tensor> outputs,
                          std::vector<Tensor> position_rows) const = 0;
  virtual void operator()(const Tensor kv, const Tensor scores,
                          const Tensor ape, const Tensor starts,
                          const Tensor slots, int64_t cache_capacity,
                          Tensor kv_state, Tensor score_state, Tensor out,
                          Tensor positions, Tensor cache_slots,
                          Tensor counts) const = 0;
};
}  // namespace infini::ops
#endif
